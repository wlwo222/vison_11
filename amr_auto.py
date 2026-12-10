# -*- coding: utf-8 -*-
"""
amr_auto.py — 창 3: PLC(M2500~M2502) ↔ 아두이노(UNO R4 WiFi) ↔ Omron AMR / 컨베이어 흐름

  1. PLC M2500 ON (AMR 호출)
  2. PC → 아두이노 "GOTO robot2" → 아두이노가 ARCL로 Omron 이동 명령
  3. 도착 → PC가 M2501 ON (AMR 도착)
  4~7. PLC/ABB: ArUco 보정 후 AMR 위 컨베이어에 완성차 적재 → PLC M2502 ON
  8. PC → 아두이노 "CONV" → D10 정회전
  9. D8 포토센서 ON → 아두이노가 D10 OFF → "CONV DONE"
  끝. PLC가 M2500 OFF → PC가 M2501 OFF → 대기

PLC 통신은 plc_auto.McClient 를 쓴다.
  - "탭 1 공유"(기본): 탭 1 [PLC 자동 검사 시작]으로 열린 연결을 같이 씀 (PLC 설정 변경 없음)
  - "별도 연결": 다른 포트로 따로 연결 (GX Works2 오픈 설정에 MC 프로토콜 TCP 포트 추가 필요)
tkinter 를 쓰지 않으므로 GUI 없이도 import/테스트 가능.
"""
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, asdict, fields
from datetime import datetime

from plc_auto import McClient, McError

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "amr_settings.json")      # 창 3 단독 실행 때만 사용 (GUI 안에서는 gap_gui_settings.json)
LOG_DIR = os.path.join(HERE, "amr_log")


# ───────────────────────── 설정 ─────────────────────────
@dataclass
class AmrSettings:
    plc_link: str = "shared"        # shared = 탭 1 연결 공유 / own = 별도 연결
    plc_ip: str = "192.168.3.40"    # 별도 연결일 때만
    plc_port: int = 6000
    plc_mode: str = "auto"          # auto / bin / ascii
    plc_series: str = "Q"           # Q (Q/L/iQ-F) / R (iQ-R)
    serial_port: str = ""           # 예: COM5
    baud: int = 115200
    goal: str = "robot2"
    bit_call: str = "M2500"         # PLC → PC : AMR 호출
    bit_arrived: str = "M2501"      # PC → PLC : AMR 도착
    bit_loaded: str = "M2502"       # PLC → PC : 적재 완료
    bit_conv_done: str = ""         # PC → PLC : 컨베이어 완료 (선택, 빈칸이면 안 씀)
    bit_error: str = ""             # PC → PLC : 에러 (선택)
    conv_timeout_ms: int = 15000
    poll_ms: int = 200
    ack_timeout_s: float = 3.0      # 아두이노 응답 대기

    @classmethod
    def from_dict(cls, data):
        s = cls()
        if isinstance(data, dict):
            for f in fields(cls):
                if f.name in data:
                    try:
                        setattr(s, f.name, type(getattr(s, f.name))(data[f.name]))
                    except (TypeError, ValueError):
                        pass
        return s

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path=SETTINGS_FILE):
        try:
            with open(path, encoding="utf-8") as f:
                return cls.from_dict(json.load(f))
        except (OSError, ValueError):
            return cls()

    def save(self, path=SETTINGS_FILE):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


# ───────────────────────── PLC ─────────────────────────
def parse_addr(addr):
    """'M2500' -> 2500. plc_auto.McClient 비트 읽기/쓰기가 M 만 지원하므로 M 만 받는다."""
    m = re.fullmatch(r"\s*[Mm]\s*(\d+)\s*", addr or "")
    if not m:
        raise ValueError(f"비트 주소 형식 오류: {addr!r} (M 디바이스만, 예: M2500)")
    return int(m.group(1))


class PlcLink:
    """탭 1 연결 공유 또는 별도 연결. read_bit / write_bit 만."""

    def __init__(self, get_shared=None):
        self.get_shared = get_shared      # () -> McClient 또는 None (탭 1 PLC 자동 검사가 꺼져 있으면 None)
        self.own = None
        self.shared = True

    def client(self):
        if self.shared:
            return self.get_shared() if self.get_shared else None
        return self.own

    @property
    def connected(self):
        c = self.client()
        return c is not None and c.sock is not None

    def _cli(self):
        c = self.client()
        if c is None or c.sock is None:
            raise McError("탭 1 PLC 자동 검사가 연결되지 않음" if self.shared else "PLC 미연결")
        return c

    def read_bit(self, addr):
        return self._cli().read_bits(parse_addr(addr), 1)[0]

    def write_bit(self, addr, value):
        self._cli().write_bits(parse_addr(addr), [1 if value else 0])

    def connect_own(self, ip, port, series, mode):
        self.close_own()
        self.own = McClient(ip, port, series, mode=mode)
        self.own.connect()
        return "ASCII" if self.own.mode_used == "ascii" else "바이너리"

    def close_own(self):
        if self.own is not None:
            self.own.close()


# ───────────────────────── 아두이노 (USB 시리얼) ─────────────────────────
def list_serial_ports():
    try:
        from serial.tools import list_ports
        return [(p.device, p.description) for p in list_ports.comports()]
    except ImportError:
        return []


class ArduinoLink:
    """한 줄 단위 텍스트. 받은 줄은 lines 큐로."""

    def __init__(self):
        self.ser = None
        self.lines = queue.Queue()
        self._stop = threading.Event()
        self._th = None
        self.wlock = threading.Lock()

    @property
    def connected(self):
        return self.ser is not None and self.ser.is_open

    def open(self, port, baud=115200):
        try:
            import serial
        except ImportError:
            raise RuntimeError("pyserial 없음: python -m pip install pyserial")
        self.close()
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self._stop.clear()
        self._th = threading.Thread(target=self._reader, daemon=True)
        self._th.start()

    def attach(self, ser):
        """시험용: serial.Serial 과 같은 read/write를 가진 객체를 붙임."""
        self.close()
        self.ser = ser
        self._stop.clear()
        self._th = threading.Thread(target=self._reader, daemon=True)
        self._th.start()

    def close(self):
        self._stop.set()
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None

    def send(self, line):
        if not self.connected:
            raise RuntimeError("아두이노 미연결")
        with self.wlock:
            self.ser.write((line.strip() + "\n").encode("utf-8"))

    def _reader(self):
        buf = b""
        ser = self.ser
        while not self._stop.is_set():
            try:
                chunk = ser.read(256)
            except Exception as e:
                self.lines.put(f"#LINK_ERROR {e}")
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                text = raw.decode("utf-8", "replace").strip()
                if text:
                    self.lines.put(text)


# ───────────────────────── 흐름 ─────────────────────────
STATES = {
    "STOP": "자동 정지",
    "IDLE": "대기 (M2500 기다림)",
    "MOVING": "AMR 이동 중",
    "WAIT_LOAD": "적재 대기 (ArUco 보정 → ABB 적재)",
    "CONVEYING": "컨베이어 정회전",
    "DONE": "완료 (M2500 OFF 기다림)",
    "ERROR": "에러",
}
# GUI 진행 표시용: 상태 → 지금 진행 중인 단계 번호(1~9)
STATE_STEP = {"IDLE": 1, "MOVING": 2, "WAIT_LOAD": 4, "CONVEYING": 8, "DONE": 10}


class AmrFlow:
    def __init__(self, settings: AmrSettings, get_shared_plc=None, on_log=None):
        """get_shared_plc: () -> 탭 1 의 plc_auto.McClient (없으면 None).  on_log: 로그 한 줄을 받을 함수 (선택)."""
        self.s = settings
        self.plc = PlcLink(get_shared_plc)
        self.plc.shared = settings.plc_link != "own"
        self.on_log = on_log
        self.ard = ArduinoLink()
        self.logq = queue.Queue()
        self.state = "STOP"
        self.err = ""
        self.bits = {}
        self.amr = "-"
        self.conv = "-"
        self.sensor = None
        self.wifi = "-"
        self.arcl = "-"
        self._wait = None                    # (기다리는 응답 접두어, 마감 시각, 실패 문구)
        self._conv_deadline = 0
        self._run = threading.Event()
        self._quit = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    # ── 로그 ──
    def log(self, msg):
        line = f"{datetime.now():%H:%M:%S} {msg}"
        self.logq.put(line)
        if self.on_log:
            try:
                self.on_log(msg)
            except Exception:  # noqa: BLE001
                pass
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(os.path.join(LOG_DIR, f"{datetime.now():%Y-%m-%d}.txt"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    # ── 연결 ──
    def connect_plc(self):
        """설정(plc_link)에 맞춰 PLC 연결 방식을 적용. 별도 연결이면 지금 연결한다."""
        self.plc.shared = self.s.plc_link != "own"
        if self.plc.shared:
            self.plc.close_own()
            self.log("PLC: 탭 1 연결 공유" + ("" if self.plc.connected else " (탭 1에서 [PLC 자동 검사 시작]을 누르면 연결됨)"))
            return
        mode = self.plc.connect_own(self.s.plc_ip, self.s.plc_port, self.s.plc_series, self.s.plc_mode)
        self.log(f"PLC 별도 연결 {self.s.plc_ip}:{self.s.plc_port} ({mode})")

    def disconnect_plc(self):
        if not self.plc.shared:
            self.plc.close_own()
            self.log("PLC 별도 연결 해제")

    def connect_arduino(self):
        self.ard.open(self.s.serial_port, self.s.baud)
        self.log(f"아두이노 연결 {self.s.serial_port}")
        time.sleep(0.3)
        self.ard.send("STATUS")

    def disconnect_arduino(self):
        self.ard.close()
        self.log("아두이노 연결 해제")

    @property
    def plc_ok(self):
        return self.plc.connected

    # ── 자동 ──
    def start(self):
        for name in ("bit_call", "bit_arrived", "bit_loaded"):
            parse_addr(getattr(self.s, name))
        for name in ("bit_conv_done", "bit_error"):
            if getattr(self.s, name).strip():
                parse_addr(getattr(self.s, name))
        if not self.plc_ok:
            raise RuntimeError("PLC 미연결 — 탭 1에서 [PLC 자동 검사 시작]을 먼저 누르세요" if self.plc.shared
                               else "PLC 미연결 — [PLC 연결]을 누르세요")
        if not self.ard.connected:
            raise RuntimeError("아두이노 미연결")
        self.err = ""
        self.bits[self.s.bit_arrived.upper()] = None          # 자동 루프 첫 회에 도착 비트 OFF
        self._set_state("IDLE")
        self._run.set()
        self.log("자동 시작")

    def stop(self):
        self._run.clear()
        self._wait = None
        self._set_state("STOP")
        self.log("자동 정지 (AMR·컨베이어 상태는 그대로, 필요하면 수동 정지)")

    def reset(self):
        """에러 해제 + 내가 켠 비트 OFF + 대기로."""
        self._wait = None
        self._safe_write(self.s.bit_arrived, False)
        self._safe_write(self.s.bit_conv_done, False)
        self._safe_write(self.s.bit_error, False)
        self.err = ""
        self._set_state("IDLE" if self._run.is_set() else "STOP")
        self.log("리셋")

    def close(self):
        self._quit.set()
        self._run.clear()
        self.ard.close()
        self.disconnect_plc()

    # ── 수동 ──
    def manual(self, cmd):
        self.ard.send(cmd)
        self.log(f"수동 → 아두이노: {cmd}")

    def snapshot(self):
        return dict(state=self.state, state_text=STATES.get(self.state, self.state), err=self.err,
                    step=STATE_STEP.get(self.state, 0), bits=dict(self.bits), amr=self.amr,
                    conv=self.conv, sensor=self.sensor, wifi=self.wifi, arcl=self.arcl,
                    plc=self.plc_ok, ard=self.ard.connected, running=self._run.is_set())

    # ── 내부 ──
    def _set_state(self, st):
        if st != self.state:
            self.state = st
            self.log(f"[상태] {STATES.get(st, st)}")

    def _safe_write(self, addr, v):
        """실패해도 예외를 내지 않음. 성공하면 self.bits 에 기록 (자동 루프가 이것을 보고 다시 씀)."""
        if not addr or not addr.strip():
            return True
        try:
            self.plc.write_bit(addr, v)
            self.bits[addr.upper()] = bool(v)
            return True
        except Exception as e:  # noqa: BLE001
            self.bits[addr.upper()] = None
            self.log(f"PLC 쓰기 실패 {addr}: {e}")
            return False

    def _error(self, why):
        self.err = why
        self._wait = None
        self.log(f"[에러] {why}")
        self._safe_write(self.s.bit_error, True)
        self._set_state("ERROR")

    def _send(self, cmd, expect, fail_text):
        try:
            self.ard.send(cmd)
            self.log(f"→ 아두이노: {cmd}")
            self._wait = (expect, time.time() + self.s.ack_timeout_s, fail_text)
        except Exception as e:
            self._error(f"아두이노 전송 실패: {e}")

    def _handle_line(self, line):
        if line.startswith("ARCL> "):
            self.log(line)                    # Omron 원문
            return
        self.log(f"← 아두이노: {line}")
        if self._wait and line.startswith(self._wait[0]):
            self._wait = None
        w = line.split()
        head = w[0] if w else ""
        if head == "WIFI":
            self.wifi = "OK" if w[1:2] == ["OK"] else "끊김"
        elif head == "ARCL":
            self.arcl = "OK" if w[1:2] == ["OK"] else "끊김"
        elif head == "STATUS":
            kv = dict(p.split("=", 1) for p in w[1:] if "=" in p)
            self.wifi = "OK" if kv.get("wifi") == "1" else "끊김"
            self.arcl = "OK" if kv.get("arcl") == "1" else "끊김"
            self.amr = kv.get("amr", self.amr)
            self.conv = "정회전" if kv.get("conv") == "1" else "정지"
            if "sensor" in kv:
                self.sensor = kv["sensor"] == "1"
        elif head == "SENSOR":
            self.sensor = w[1:2] == ["1"]
        elif head == "AMR":
            ev = w[1] if len(w) > 1 else ""
            self.amr = {"GOING": "이동 중", "WAIT_ARCL": "ARCL 연결 대기", "ARRIVED": "도착",
                        "FAIL": "실패", "STOP": "정지"}.get(ev, ev)
            if self.state == "MOVING":
                if ev == "ARRIVED":
                    self._safe_write(self.s.bit_arrived, True)
                    self.log(f"AMR {self.s.goal} 도착 → {self.s.bit_arrived} ON")
                    self._set_state("WAIT_LOAD")
                elif ev in ("FAIL", "STOP"):
                    self._error("AMR 이동 실패: " + " ".join(w[2:]))
        elif head == "CONV":
            ev = w[1] if len(w) > 1 else ""
            self.conv = {"RUN": "정회전", "DONE": "완료(센서 ON)", "TIMEOUT": "시간 초과",
                         "STOP": "정지"}.get(ev, ev)
            if self.state == "CONVEYING":
                if ev == "DONE":
                    self._safe_write(self.s.bit_conv_done, True)
                    self.log("포토센서 ON → 컨베이어 정지, 완료")
                    self._set_state("DONE")
                elif ev in ("TIMEOUT", "STOP"):
                    self._error(f"컨베이어 {self.conv} (포토센서 D8 안 들어옴)" if ev == "TIMEOUT"
                                else "컨베이어 수동 정지됨")
        elif head == "#LINK_ERROR":
            self.ard.close()
            self.wifi = self.arcl = "-"
            if self._run.is_set():
                self._error("아두이노 USB 끊김")

    def _read_bits(self):
        for addr in (self.s.bit_call, self.s.bit_loaded):
            self.bits[addr.upper()] = self.plc.read_bit(addr)
        return self.bits[self.s.bit_call.upper()], self.bits[self.s.bit_loaded.upper()]

    def _loop(self):
        last_plc_err = 0
        while not self._quit.is_set():
            # 아두이노 메시지 처리 (자동이 아니어도 표시는 갱신)
            try:
                while True:
                    self._handle_line(self.ard.lines.get_nowait())
            except queue.Empty:
                pass

            if not self._run.is_set():
                if self.plc_ok and self.s.bit_call:       # 화면 표시용으로만 읽기
                    try:
                        self._read_bits()
                        self.bits[self.s.bit_arrived.upper()] = self.plc.read_bit(self.s.bit_arrived)
                    except Exception:
                        pass
                time.sleep(self.s.poll_ms / 1000)
                continue

            try:
                call, loaded = self._read_bits()
            except Exception as e:
                if time.time() - last_plc_err > 5:
                    last_plc_err = time.time()
                    self.log(f"PLC 읽기 실패: {e}")
                    if not self.plc.shared and self.plc.own is not None:     # 별도 연결이면 재연결 시도
                        try:
                            self.plc.own.connect()
                            self.log("PLC 별도 연결 재연결")
                        except Exception:  # noqa: BLE001
                            pass
                time.sleep(self.s.poll_ms / 1000)
                continue

            if self._wait and time.time() > self._wait[1]:
                self._error(self._wait[2])

            st = self.state
            if st == "IDLE":
                if self.bits.get(self.s.bit_arrived.upper()) is None:     # 시작 직후 / OFF 쓰기 실패 → 끔
                    self._safe_write(self.s.bit_arrived, False)
                if call:
                    self.log(f"{self.s.bit_call} ON → AMR {self.s.goal} 이동 명령")
                    self._set_state("MOVING")
                    self._send(f"GOTO {self.s.goal}", "AMR", "아두이노 응답 없음 (GOTO)")
            elif st == "MOVING":
                if not call:
                    self.log(f"{self.s.bit_call} OFF → 이동 취소")
                    self._send("AMRSTOP", "AMR", "아두이노 응답 없음 (AMRSTOP)")
                    self._set_state("IDLE")
            elif st == "WAIT_LOAD":
                if call and self.bits.get(self.s.bit_arrived.upper()) is not True:
                    self._safe_write(self.s.bit_arrived, True)       # 도착 비트 쓰기가 실패했으면 다시
                if loaded:
                    self.log(f"{self.s.bit_loaded} ON → 컨베이어 정회전")
                    self._set_state("CONVEYING")
                    self._conv_deadline = time.time() + self.s.conv_timeout_ms / 1000 + 3
                    self._send(f"CONV {self.s.conv_timeout_ms}", "CONV", "아두이노 응답 없음 (CONV)")
                elif not call:
                    self.log(f"{self.s.bit_call} OFF → {self.s.bit_arrived} OFF")
                    self._safe_write(self.s.bit_arrived, False)
                    self._set_state("IDLE")
            elif st == "CONVEYING":
                if time.time() > self._conv_deadline:
                    try:
                        self.ard.send("CONVSTOP")
                    except Exception:
                        pass
                    self._error("컨베이어 완료 응답 없음")
            elif st == "DONE":
                if call and self.s.bit_conv_done and self.bits.get(self.s.bit_conv_done.upper()) is not True:
                    self._safe_write(self.s.bit_conv_done, True)
                if not call:
                    self._safe_write(self.s.bit_arrived, False)
                    self._safe_write(self.s.bit_conv_done, False)
                    self.log(f"{self.s.bit_call} OFF → {self.s.bit_arrived} OFF, 다음 사이클 대기")
                    self._set_state("IDLE")
            elif st == "ERROR":
                if not call:                  # PLC가 호출을 내리면 자동 해제
                    self.reset()

            time.sleep(self.s.poll_ms / 1000)
