"""
PLC 연동 자동 검사 (미쓰비시 MC 프로토콜 3E 프레임, 바이너리/ASCII 자동, TCP)

PC가 PLC의 D50 값을 주기적으로 읽다가(폴링) 값에 따라 단계를 진행한다.
  D50 = K30 : 1차 검사. M1100(1차 검사 중) ON -> 카메라1 = 상(up), 카메라2 = 좌(left) 실시간 검사
              -> D50 이 바뀐 시점부터 INSPECT_S(10초) 동안 검사하고, 10초가 끝나면 판정 확정
                 -> M1101(1차 검사 완료) ON, M1100 OFF
  D50 = K40 + M405(실린더 180도 센서) ON : 2차 검사. D50 이 K40 이어도 M405 가 ON 이 될 때까지 기다린다.
              M405 ON 이 확인된 시점부터 M1102(2차 검사 중) ON -> 카메라1 = 하(down), 카메라2 = 우(right) 실시간 검사
              -> 마찬가지로 10초 동안 검사 후 M1103(2차 검사 완료) ON, M1102 OFF
              -> 양품 M1104 ON / 불량 M1105 ON
  실시간 검사 화면은 검사가 시작된 뒤 D50 이 그 단계 값(K30/K40)을 벗어날 때까지 계속 켜져 있다 (판정은 10초 시점에 한 번만 확정).
  에러(어느 단계든)  : M1110 ON (+ 원인 비트 M1111~M1114)
  PC 는 D50 을 읽기만 한다 (쓰지 않음). D50 변경은 모두 PLC 가 맡는다:
    K30 -> K40 (회전 후), M1104 -> K50 (양품), M1105 -> K60 (불량), M1110 -> K70 (에러)
  D50 이 K50 / K60 / K70 이 되면 프로그램은 초기 단계(대기)로 돌아가 다음 K30 을 기다린다.
  양품은 4면(상,좌,하,우)이 모두 OK 일 때만. 1차가 NG 여도 2차까지 진행하고 최종 불량(K60)으로 처리한다.

M 비트 (10진)
  M1100 1차 검사 중 / M1101 1차 검사 완료 / M1102 2차 검사 중 / M1103 2차 검사 완료 / M1104 양품 / M1105 불량
  M1110 에러 / M1111 차 없음 / M1112 ROI 미설정 / M1113 검사 시간 초과 / M1114 그 밖의 오류 (원인, M1110 과 함께 ON)

M405 (PC 가 읽기만 함): 실린더 180도 센서. 2차 검사 동안 ON 이어야 하는 "레벨" 신호 (한 스캔짜리 펄스면 폴링에서 놓칠 수 있음).
M1100 / M1102 는 검사 중에만 ON (끝나면 바로 OFF).
M1101 / M1103 / M1104 / M1105 / M1110~M1114 는 HOLD_S(2.2초) 동안 ON 을 유지한 뒤 OFF (PLC 쪽 2초 타이머 기준).
tkinter 를 쓰지 않으므로 GUI 없이도 import/테스트 가능.
"""
import socket
import struct
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import gap_caliper as gap

ADDR = dict(run1=1100, done1=1101, run2=1102, done2=1103, ok=1104, ng=1105,
            err=1110, err_nocar=1111, err_noref=1112, err_timeout=1113, err_other=1114)
ERR_KEYS = ("err_cam", "err_nocar", "err_noref", "err_timeout", "err_other")
ERR_TEXT = {"err_cam": "카메라 끊김", "err_nocar": "차 없음", "err_noref": "ROI 미설정",
            "err_timeout": "검사 시간 초과", "err_other": "기타 오류"}
ERR_CAUSE_BIT = {"err_cam": None, "err_nocar": "err_nocar", "err_noref": "err_noref",       # 카메라 끊김은 M1110 만
                 "err_timeout": "err_timeout", "err_other": "err_other"}
VIEW_NAME = {"up": "프론트", "down": "백", "left": "좌측", "right": "우측"}   # 12/8: 로그·상태 표시용 이름 (내부 키는 그대로)
STEPS = {1: {"run": "run1", "done": "done1", "k": 30, "views": {1: "up", 2: "left"}},
         2: {"run": "run2", "done": "done2", "k": 40, "views": {1: "down", 2: "right"}}}

D_ADDR = 50                                   # 단계 신호 D50
K_STEP1, K_STEP2 = 30, 40                     # PLC -> PC : 1차 / 2차 검사 시작
M_CYL180 = 405                                # 실린더 180도 센서 (M405). PC 는 읽기만 한다
NEEDS_CYL180 = {1: False, 2: True}            # 이 단계는 D50 값 + M405 ON 이 모두 맞아야 검사 시작
K_OK, K_NG, K_ERR = 50, 60, 70                # PLC 가 쓰는 값: 양품 / 불량 / 에러 (PC 가 읽으면 초기 단계로)
INSPECT_S = 10.0                              # D50 이 바뀐 시점부터 검사하는 시간(초). 끝까지 검사한 뒤 판정 확정
HOLD_S = 2.2                                  # 출력 비트 ON 유지 시간(초)
VOTE_N = 5                                    # 실시간 검사 판정에 쓰는 최근 프레임 수 (GUI LiveWorker 와 동일)
LOG_DIR = Path(__file__).resolve().parent / "plc_log"          # 검사할 때마다 overlay/원본 이미지 저장


class McError(Exception):
    pass


class McClient:
    """MC 프로토콜 3E 프레임 비트(M)/워드(D) 읽기/쓰기. series: 'Q' (Q/L/iQ-F) 또는 'R' (iQ-R)."""

    def __init__(self, host, port, series="Q", timeout=2.0, mode="auto"):
        self.host, self.port, self.series, self.timeout = host, int(port), series, timeout
        self.mode = mode                  # 'bin'(바이너리) / 'ascii' / 'auto'(바이너리 먼저 시도, 응답 없으면 ASCII)
        self.sock = None

    def _open(self):
        self.close()
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout)
        self.sock = s

    def connect(self):
        """TCP 연결 + 통신 확인(D50 1점 읽기). auto 이면 바이너리 -> ASCII 순서로 응답하는 쪽을 찾는다."""
        candidates = ["bin", "ascii"] if self.mode == "auto" else [self.mode]
        last = None
        for m in candidates:
            self._open()
            self.mode_used = m
            try:
                self.read_words(D_ADDR, 1)
                return
            except McError as e:
                last = e
        self.close()
        raise McError(f"{last}  (PLC 이더넷 설정의 통신 데이터 코드/오픈 설정을 확인하세요)")

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None

    def _recv(self, n):
        buf = b""
        while len(buf) < n:
            c = self.sock.recv(n - len(buf))
            if not c:
                raise McError("연결이 끊어졌습니다")
            buf += c
        return buf

    def _request_ascii(self, cmd, sub, data):
        if self.sock is None:
            raise McError("PLC 미연결")
        body = "0010" + f"{cmd:04X}{sub:04X}" + data
        frame = ("5000" + "00" + "FF" + "03FF" + "00" + f"{len(body):04X}" + body).encode()
        try:
            self.sock.sendall(frame)
            head = self._recv(18)
            payload = self._recv(int(head[14:18], 16)).decode()
        except socket.timeout:
            self.close()
            raise McError("PLC 응답 없음(시간 초과)")
        except (OSError, ValueError) as e:
            self.close()
            raise McError(f"통신 오류: {e}")
        except McError:
            self.close()
            raise
        end = int(payload[:4], 16)
        if end != 0:
            raise McError(f"PLC 오류 응답 0x{end:04X}")
        return payload[4:]

    def _request(self, cmd, sub, data):
        if self.sock is None:
            raise McError("PLC 미연결")
        body = struct.pack("<HHH", 0x0010, cmd, sub) + data
        frame = b"\x50\x00\x00\xff\xff\x03\x00" + struct.pack("<H", len(body)) + body
        try:
            self.sock.sendall(frame)
            head = self._recv(9)
            payload = self._recv(struct.unpack("<H", head[7:9])[0])
        except socket.timeout:
            self.close()
            raise McError("PLC 응답 없음(시간 초과)")
        except OSError as e:
            self.close()
            raise McError(f"통신 오류: {e}")
        except McError:
            self.close()
            raise
        if len(payload) < 2:
            self.close()
            raise McError("응답 형식 오류")
        end = struct.unpack("<H", payload[:2])[0]
        if end != 0:
            raise McError(f"PLC 오류 응답 0x{end:04X}")
        return payload[2:]

    # 디바이스 코드: M = 0x90, D = 0xA8
    def _dev(self, addr, dev="M"):
        code = 0x90 if dev == "M" else 0xA8
        if self.series == "R":                                  # iQ-R: 주소 4바이트 + 디바이스 코드 2바이트
            return struct.pack("<IH", addr, code)
        return struct.pack("<I", addr)[:3] + bytes([code])      # Q/L/iQ-F: 주소 3바이트 + 코드 1바이트

    def _sub(self, word=False):
        if word:
            return 0x0002 if self.series == "R" else 0x0000     # 워드 단위
        return 0x0003 if self.series == "R" else 0x0001         # 비트 단위

    def _dev_ascii(self, addr, dev="M"):
        return (f"{dev}***" + f"{addr:08d}") if self.series == "R" else (f"{dev}*" + f"{addr:06d}")

    def read_bits(self, addr, n):
        if getattr(self, "mode_used", "bin") == "ascii":
            r = self._request_ascii(0x0401, self._sub(), self._dev_ascii(addr) + f"{n:04X}")
            if len(r) < n:
                raise McError("응답 길이 오류")
            return [c == "1" for c in r[:n]]
        r = self._request(0x0401, self._sub(), self._dev(addr) + struct.pack("<H", n))
        if len(r) < (n + 1) // 2:
            raise McError("응답 길이 오류")
        return [bool((r[i // 2] >> 4) & 1) if i % 2 == 0 else bool(r[i // 2] & 1) for i in range(n)]

    def write_bits(self, addr, vals):
        if getattr(self, "mode_used", "bin") == "ascii":
            self._request_ascii(0x1401, self._sub(), self._dev_ascii(addr) + f"{len(vals):04X}"
                                + "".join("1" if v else "0" for v in vals))
            return
        packed = bytearray()
        for i in range(0, len(vals), 2):
            hi = 1 if vals[i] else 0
            lo = 1 if (i + 1 < len(vals) and vals[i + 1]) else 0
            packed.append((hi << 4) | lo)
        self._request(0x1401, self._sub(), self._dev(addr) + struct.pack("<H", len(vals)) + bytes(packed))

    def read_words(self, addr, n, dev="D"):
        """D 레지스터 n 워드 읽기 (부호 없는 16비트 값 리스트). PC 는 D50 을 읽기만 하므로 워드 쓰기는 없음."""
        if getattr(self, "mode_used", "bin") == "ascii":
            r = self._request_ascii(0x0401, self._sub(True), self._dev_ascii(addr, dev) + f"{n:04X}")
            if len(r) < 4 * n:
                raise McError("응답 길이 오류")
            return [int(r[4 * i:4 * i + 4], 16) for i in range(n)]
        r = self._request(0x0401, self._sub(True), self._dev(addr, dev) + struct.pack("<H", n))
        if len(r) < 2 * n:
            raise McError("응답 길이 오류")
        return list(struct.unpack("<" + "H" * n, r[:2 * n]))


class PlcAuto:
    """백그라운드 스레드. app 에서 필요한 것: app.snap(params), app.slots{1,2}(connected/seq/get()),
    app.get_reference(view) (ROI 없으면 None), app.live_res{1,2} (실시간 검사 스레드가 채움).
    검사 중에는 self.live_step(1/2/None)을 세팅하면 UI 가 그 값을 보고 카메라별 실시간 검사 면/ON을 맞춘다.
    self.status["d50"] = 마지막으로 읽은 D50 값 (UI 램프용)."""

    def __init__(self, app, host, port, series="Q", settle_s=0.3, inspect_s=INSPECT_S, poll_s=0.05, mode="auto"):
        self.app, self.settle_s, self.inspect_s, self.poll_s = app, float(settle_s), float(inspect_s), float(poll_s)
        self.cli = McClient(host, port, series, mode=mode)
        self.stop_evt = threading.Event()
        self.thread = None
        self.events = deque(maxlen=200)              # UI 가 꺼내서 로그창에 표시
        self.status = {"conn": "연결 안 됨", "last": "-", "busy": "", "d50": None,
                       "cyl180": None,            # 마지막으로 읽은 M405 (2차 대기 중일 때만 갱신)
                       "waiting_cyl": False,      # D50=K40 인데 M405 가 아직 OFF
                       "window_end": None}        # 지금 검사 중이면 검사가 끝나는 시각 (UI 남은 시간 표시용)
        self.live_step = None                        # 지금 실시간 검사 중인 단계 (1/2/None)
        self.step1 = None                            # 이번 사이클 1차 결과: 'ok' / 'ng' / None
        self.pending = []                            # [(끌 시각, [비트 주소...])]  출력 비트 HOLD_S 후 OFF

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        self.stop_evt.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        self.live_step = None
        self.status.update(waiting_cyl=False, window_end=None, busy="")
        try:                                         # 검사 중 표시 비트(M1100/M1102)는 꺼 둔다 (연결돼 있을 때만)
            if self.cli.sock is not None:
                self.cli.write_bits(ADDR["run1"], [0])
                self.cli.write_bits(ADDR["run2"], [0])
        except (McError, OSError):
            pass
        self.cli.close()
        self.status["conn"] = "중지됨"
        self.status["d50"] = None

    def _log(self, msg):
        self.events.append(f"[PLC] {msg}")

    def _reset_cycle(self):
        """초기 단계로: 이번 사이클의 1차 결과를 지운다."""
        self.step1 = None
        self.live_step = None

    # ---------- 메인 루프 ----------
    def _run(self):
        done_k = {K_STEP1: False, K_STEP2: False}   # 이번 D50 값에 대해 이미 처리했는지 (같은 값이 유지되는 동안 재검사 방지)
        last_d50 = None
        connected = False
        waiting = False                              # D50=K40 인데 M405 대기 중 (로그를 한 번만 남기려고)
        while not self.stop_evt.is_set():
            try:
                if not connected:
                    self.cli.connect()
                    self._log(f"통신 형식: {'ASCII' if self.cli.mode_used == 'ascii' else '바이너리'}")
                    self._clear_outputs()           # 이전 실행에서 남은 출력 비트 정리
                    self.pending = []
                    done_k = {K_STEP1: False, K_STEP2: False}
                    last_d50 = None
                    self._reset_cycle()
                    connected = True
                    self.status["conn"] = f"연결됨 ({self.cli.host}:{self.cli.port})"
                    self._log(f"PLC 연결됨 {self.cli.host}:{self.cli.port}")
                d50 = self.cli.read_words(D_ADDR, 1)[0]
                self.status["d50"] = d50
                if d50 != last_d50:
                    self._log(f"D50 = K{d50}")
                    last_d50 = d50
                self._expire_outputs()
                if d50 in (K_OK, K_NG, K_ERR):       # 결과 확정 -> 초기 단계
                    if self.step1 is not None:
                        self._log("초기 단계로 복귀 (다음 K30 대기)")
                    self._reset_cycle()
                    done_k = {K_STEP1: False, K_STEP2: False}
                for k, kv in ((1, K_STEP1), (2, K_STEP2)):
                    if d50 == kv:
                        if done_k[kv]:
                            continue
                        if NEEDS_CYL180[k]:          # 2차: 실린더가 180도 돌아간 것(M405 ON)을 확인한 뒤 검사 시작
                            cyl = self.cli.read_bits(M_CYL180, 1)[0]
                            self.status["cyl180"] = cyl
                            if not cyl:
                                if not waiting:
                                    self._log(f"D50=K{kv} 확인 -> 실린더 180도 센서(M{M_CYL180}) ON 대기")
                                    waiting = True
                                self.status["waiting_cyl"] = True
                                self.status["busy"] = f"{k}차: 실린더 180도 센서(M{M_CYL180}) ON 대기"
                                continue
                            if waiting:
                                self._log(f"실린더 180도 센서(M{M_CYL180}) ON 확인")
                            waiting = False
                            self.status["waiting_cyl"] = False
                        done_k[kv] = True
                        self._do_step(k)
                    else:
                        done_k[kv] = False           # D50 이 바뀌면 다음에 같은 값이 와도 다시 검사
                        if self.live_step == k:      # D50 이 단계 값을 벗어나면 그 단계의 실시간 화면을 끈다
                            self.live_step = None
                        if NEEDS_CYL180[k] and waiting:
                            waiting = False          # M405 를 기다리던 중 D50 이 바뀜 -> 대기 취소
                            self.status["waiting_cyl"], self.status["busy"] = False, ""
                            self._log(f"D50=K{d50} 으로 바뀌어 {k}차 M{M_CYL180} 대기 취소")
            except (McError, OSError) as e:
                if connected:
                    self._log(f"PLC 통신 끊김: {e}")
                connected = False
                waiting = False
                self.live_step = None
                self.status.update(d50=None, cyl180=None, waiting_cyl=False, window_end=None)
                self.cli.close()
                self.status["conn"] = f"연결 안 됨 ({e})"
                self.stop_evt.wait(2.0)
                continue
            self.stop_evt.wait(self.poll_s)

    # ---------- 출력 비트 ----------
    def _clear_outputs(self):
        self.cli.write_bits(ADDR["run1"], [0, 0, 0, 0, 0, 0])               # M1100 ~ M1105
        self.cli.write_bits(ADDR["err"], [0] * 5)                           # M1110 ~ M1114

    def _set(self, key, on):
        self.cli.write_bits(ADDR[key], [1 if on else 0])

    def _hold(self, keys):
        """keys 의 비트를 ON 하고 HOLD_S 후에 OFF 하도록 예약. 완료 비트는 keys 의 마지막에 두어 결과 비트 뒤에 켠다."""
        addrs = []
        for key in keys:
            self._set(key, True)
            addrs.append(ADDR[key])
        self.pending = [(t, [a for a in al if a not in addrs]) for t, al in self.pending]   # 같은 비트의 이전 예약은 취소
        self.pending.append((time.time() + HOLD_S, addrs))

    def _expire_outputs(self):
        now, keep = time.time(), []
        for t, addrs in self.pending:
            if now >= t:
                for a in addrs:
                    self.cli.write_bits(a, [0])
            else:
                keep.append((t, addrs))
        self.pending = keep

    def _report_error(self, kind):
        """에러: M1110 (+ 원인 비트) ON. D50 = K70 은 PLC 가 바꾼다 (PC 는 D50 을 쓰지 않음)."""
        keys = ["err"]
        cause = ERR_CAUSE_BIT.get(kind)
        if cause:
            keys.append(cause)
        self._hold(keys)

    # ---------- 한 단계(1차/2차) 처리 ----------
    def _do_step(self, step):
        s = STEPS[step]
        t0 = time.time()                              # D50 이 바뀐 것을 확인한 시각: 여기서부터 INSPECT_S 동안 검사
        self.status["busy"] = f"{step}차 검사 중"
        cond = f"D50=K{s['k']}" + (f" & M{M_CYL180} ON" if NEEDS_CYL180[step] else "")
        self._log(f"{cond} -> {step}차 검사 시작 ({', '.join(VIEW_NAME.get(v, v) for v in s['views'].values())}) {self.inspect_s:g}초 동안 검사")
        if step == 1:
            self.step1 = None                         # 새 사이클 시작
        self._set(s["run"], True)                     # M1100 / M1102: 검사 중
        try:
            kind, text = self._live_inspect(step, t0)
        finally:
            try:
                self._set(s["run"], False)
            except (McError, OSError):
                pass
        if self.stop_evt.is_set():                    # 사용자가 중지함: 결과를 내보내지 않는다
            self.status["busy"] = ""
            return
        force = getattr(self.app, "force_mode", None)  # 12/11 시운전용: 'ok'/'ng' 면 실제 판정(오류 포함)과 상관없이 그 결과를 보냄
        if force in ("ok", "ng"):
            self._log(f"[시운전 강제 {'양품' if force == 'ok' else '불량'}] 실제 판정 {kind} ({text}) -> {force} 로 보냄")
            text = f"[강제 {force.upper()}, 실제 {kind}] {text}"
            kind = force
        else:
            force = None
        if kind in ERR_KEYS:
            self._report_error(kind)
            label = f"오류: {ERR_TEXT[kind]}"
        elif step == 1:
            self.step1 = kind                         # 'ok' / 'ng'
            self._hold([s["done"]])                   # M1101: 1차 완료 (PLC 가 회전 후 D50=K40 으로 변경)
            label = kind.upper()
        else:
            final = "ok" if (self.step1 == "ok" and kind == "ok") else "ng"   # 4면 모두 OK 일 때만 양품
            if force:
                final = force                         # 시운전 강제 모드: 1차 결과와 상관없이 강제 값
            elif self.step1 is None:
                self._log("경고: 이번 사이클의 1차 검사 결과가 없어 불량으로 처리")
            self._hold(["ok" if final == "ok" else "ng", s["done"]])           # 양품/불량 -> M1103 순서 (D50 은 PLC 가 변경)
            label = f"최종 {'양품(OK)' if final == 'ok' else '불량(NG)'}  (1차 {self.step1} / 2차 {kind})"
        self.status["last"] = f"{step}차 {label}  {datetime.now():%H:%M:%S}  {text}"
        self.status["busy"] = ""
        self._log(f"{step}차 검사 완료 -> {label}  {text}")

    # ---------- 실시간 검사 결과 대기 ----------
    def _live_inspect(self, step, t0):
        """(kind, 설명). kind = 'ok' | 'ng' | ERR_KEYS 중 하나.
        면별 ROI 점검 -> 안정화 대기 -> t0 부터 inspect_s(10초) 동안 실시간 검사 -> 끝나는 시점의 판정으로 확정."""
        app, views = self.app, STEPS[step]["views"]
        snap = app.snap
        if snap.get("params") is None:
            return "err_other", "판정 기준값이 숫자가 아닙니다"
        for n in views:
            if not app.slots[n].connected:
                return "err_cam", f"카메라 {n} 연결 안 됨"
        for v in views.values():
            if app.get_reference(v) is None:
                return "err_noref", f"{VIEW_NAME.get(v, v)} ROI 미설정"
        self.stop_evt.wait(self.settle_s)                            # 로터리 정지 후 흔들림 안정화
        t_on = time.time()
        t_end = t0 + self.inspect_s
        self.live_step = step                                        # UI 가 보고 카메라별 실시간 검사 시작 (D50 이 바뀔 때까지 유지)
        self.status["window_end"] = t_end
        try:
            while not self.stop_evt.is_set() and time.time() < t_end:    # 10초 동안 계속 검사 (일찍 끝내지 않음)
                time.sleep(0.05)
            if self.stop_evt.is_set():
                return "err_other", "중지됨"
            # 검사 시간이 끝난 시점의 카메라별 최신 판정으로 확정
            rs = {}
            for n, v in views.items():
                r = app.live_res.get(n)
                if r is not None and r.get("view") == v and r["t"] >= t_on:
                    rs[n] = r
            for n, v in views.items():                               # 검사 불가 상태로 끝났으면 그 원인을 오류로
                r = rs.get(n)
                if r is not None and r["state"] == "msg":
                    return {"nocar": "err_nocar", "noref": "err_noref"}.get(r.get("kind"), "err_other"), f"{VIEW_NAME.get(v, v)}: {r['msg']}"
            if any(n not in rs or rs[n].get("n", 0) < VOTE_N or rs[n].get("stable") is None for n in views):
                why = self._describe_live(views, t_on)
                self._log(f"시간 초과 원인: {why}")
                return "err_timeout", f"{self.inspect_s:g}초 동안 판정이 안정되지 않음 ({why})"
            frames = {n: app.slots[n].get() for n in views}
        finally:
            self.status["window_end"] = None                         # (화면은 D50 이 단계 값을 벗어날 때까지 계속 실시간 검사)
        verdicts = [(views[n], rs[n]["stable"]) for n in views]
        verdict = "OK" if all(x == "OK" for _, x in verdicts) else "NG"
        self._save(step, {views[n]: (frames[n], rs[n]["overlay"]) for n in views if frames[n] is not None}, verdict)
        detail = []
        for n in views:                                               # NG 면은 무엇이 허용치를 넘었는지 같이 남긴다
            why = gap.short_reasons(rs[n]["res"]) if rs[n]["stable"] == "NG" else []
            detail.append(f"{VIEW_NAME.get(views[n], views[n])}:{rs[n]['stable']}" + (f"[{', '.join(why)}]" if why else ""))
        return verdict.lower(), " / ".join(detail)

    def _describe_live(self, views, t_on):
        """시간 초과 때 카메라별로 무엇이 모자랐는지 한 줄로 (로그/상태 표시용)."""
        app, parts = self.app, []
        for n, v in views.items():
            on = app.snap["live"][n]["on"]
            r = app.live_res.get(n)
            if r is None:
                what = "검사 결과 없음"
            elif r.get("view") != v:
                what = f"다른 면({r.get('view')}) 결과만 있음"
            elif r["t"] < t_on:
                what = "검사 시작 후 새 결과 없음 (프레임 안 들어옴/검사 스레드 지연)"
            elif r["state"] == "msg":
                what = f"검사 불가: {r['msg']}"
            else:
                what = f"{r.get('n', 0)}/{VOTE_N}프레임 {r.get('fps', 0):.1f}회/초"
            parts.append(f"카메라{n}({v}) 실시간검사{'ON' if on else 'OFF'}: {what}")
        return " | ".join(parts)

    def _save(self, step, out, verdict):
        try:
            d = LOG_DIR / datetime.now().strftime("%Y%m%d")
            d.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%H%M%S")
            for v, (raw, ov) in out.items():
                gap.write_image(d / f"{stamp}_s{step}_{v}_{verdict}_raw.jpg", raw)
                gap.write_image(d / f"{stamp}_s{step}_{v}_{verdict}_overlay.png", ov)
        except Exception as e:  # noqa: BLE001  (저장 실패가 검사/통신을 막지 않게)
            self._log(f"이미지 저장 실패: {e}")