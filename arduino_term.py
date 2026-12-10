# -*- coding: utf-8 -*-
"""
아두이노(UNO R4 WiFi, amr_plc_macro.ino) 원격 로그 보기 - PuTTY Raw 접속과 같은 기능 (2026-12-09)

  검사 GUI 탭 4. PuTTY 설정 "Host 192.168.3.33 / Port 23 / Connection type Raw / UTF-8" 과 같은 동작.
  - 접속하면 Enter(CR LF)를 한 번 보낸다. 아두이노 WiFiServer 는 PC 가 무언가 보내야 접속을 알아채기 때문
    (PuTTY 에서 접속 후 Enter 를 한 번 누르던 것과 같음) -> '[LOG] PuTTY 접속됨' + 상태 출력
  - [상태 ?] = '?' + Enter (상태 다시 보기). 입력 칸에 아무 문자열이나 쳐서 보낼 수도 있음 (시험 스케치 명령 등)
  - 끊기면 3초마다 자동 재접속 (선택). 받은 로그는 arduino_log/날짜.txt 에 계속 저장
  - 아두이노는 보통 한 번에 접속 하나만 받는다. PuTTY 와 이 탭을 동시에 켜지 말 것

  ArduinoLink   : 통신 스레드 (tkinter 없음, 단독 시험 가능)
  ArduinoTermTab: 탭 화면 (ttk.Frame)
"""
import codecs
import collections
import os
import socket
import threading
import time
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except ImportError:                       # 통신 부분만 시험할 때
    tk = ttk = messagebox = None

BASE = Path(__file__).resolve().parent
LOG_DIR = BASE / "arduino_log"
DEFAULTS = {"host": "192.168.3.33", "port": 23, "auto_reconnect": True, "timestamp": True, "autoscroll": True}
RECONNECT_S = 3.0          # 자동 재접속 간격
CONNECT_TIMEOUT_S = 3.0
PARTIAL_FLUSH_S = 0.3      # 줄바꿈 없이 끝난 글자(프롬프트 등)는 이 시간 뒤에 한 줄로 보여 줌
MAX_LINES = 5000           # 화면에 남길 줄 수 (넘으면 오래된 것부터 지움. 파일에는 전부 남음)
ALERT_WORDS = ("ERR", "FAULT", "LOST", "FAIL", "TIMEOUT", "실패", "오류", "에러", "끊김")


def _keepalive(sock):
    """끊긴 Wi-Fi 연결을 빨리 알아채도록 TCP keepalive (Windows: 5초 뒤 1초 간격)."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if hasattr(socket, "SIO_KEEPALIVE_VALS"):
            sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 5000, 1000))
        else:
            for name, val in (("TCP_KEEPIDLE", 5), ("TCP_KEEPINTVL", 1), ("TCP_KEEPCNT", 5)):
                if hasattr(socket, name):
                    sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), val)
    except OSError:
        pass


class ArduinoLink(threading.Thread):
    """Raw TCP 클라이언트. 받은 줄은 self.lines(deque) 에 (시각, 종류, 글) 로 쌓는다.
    종류: 'rx' 아두이노 로그 / 'tx' PC 가 보낸 것 / 'sys' 연결 상태 안내."""

    def __init__(self, log_dir=LOG_DIR):
        super().__init__(daemon=True)
        self.lines = collections.deque(maxlen=20000)
        self.sendq = collections.deque()
        self.log_dir = Path(log_dir)
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.want = False                  # 사용자가 [연결]을 누른 상태
        self.host, self.port, self.auto = DEFAULTS["host"], DEFAULTS["port"], True
        self.state = "끊김"                # 끊김 / 접속 중 / 연결됨 / 재접속 대기
        self.rx_bytes = 0
        self.t_rx = None                   # 마지막으로 받은 시각
        self._gen = 0                      # [해제]/[연결]을 다시 누르면 지금 연결을 끊게 하는 번호

    # ---- UI 스레드에서 부르는 것
    def open(self, host, port, auto):
        with self.lock:
            self.host, self.port, self.auto = str(host).strip(), int(port), bool(auto)
            self.want = True
            self._gen += 1

    def close_link(self):
        with self.lock:
            self.want = False
            self._gen += 1

    def send(self, text):
        """한 줄 보내기 (CR LF 를 붙임). 연결 안 돼 있으면 False."""
        if self.state != "연결됨":
            return False
        self.sendq.append(text)
        return True

    def stop(self):
        self.close_link()
        self.stop_evt.set()

    # ---- 기록
    def _emit(self, kind, text):
        now = time.time()
        self.lines.append((now, kind, text))
        try:
            self.log_dir.mkdir(exist_ok=True)
            mark = {"rx": "", "tx": ">> ", "sys": "## "}[kind]
            with open(self.log_dir / time.strftime("%Y%m%d.txt", time.localtime(now)), "a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now * 1000) % 1000:03d}  {mark}{text}\n")
        except OSError:
            pass                           # 로그 파일 저장 실패가 통신을 멈추면 안 됨

    # ---- 스레드
    def run(self):
        while not self.stop_evt.is_set():
            with self.lock:
                want, host, port, gen = self.want, self.host, self.port, self._gen
            if not want:
                self.state = "끊김"
                self.stop_evt.wait(0.1)
                continue
            self.state = "접속 중"
            try:
                sock = socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_S)
            except OSError as e:
                self._emit("sys", f"접속 실패 {host}:{port} ({e})")
                if not self._wait_retry(gen):
                    continue
                continue
            self._session(sock, host, port, gen)
            if not self._wait_retry(gen):
                continue

    def _wait_retry(self, gen):
        """자동 재접속이면 RECONNECT_S 기다림. 꺼져 있으면 연결 요청을 내린다."""
        with self.lock:
            same = gen == self._gen and self.want
            auto = self.auto
            if same and not auto:
                self.want = False
        if not same or not auto:
            return False
        self.state = "재접속 대기"
        end = time.time() + RECONNECT_S
        while time.time() < end and not self.stop_evt.is_set():
            with self.lock:
                if gen != self._gen:
                    return False
            time.sleep(0.1)
        return True

    def _session(self, sock, host, port, gen):
        _keepalive(sock)
        sock.settimeout(0.1)
        self.sendq.clear()
        self.state = "연결됨"
        self._emit("sys", f"연결됨 {host}:{port} (Enter 보내서 아두이노 깨움)")
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf, t_part = "", None
        why = "아두이노가 연결을 끊음"
        try:
            sock.sendall(b"\r\n")
            while not self.stop_evt.is_set():
                with self.lock:
                    if gen != self._gen:
                        why = "사용자가 해제"
                        break
                while self.sendq:
                    txt = self.sendq.popleft()
                    sock.settimeout(2.0)
                    sock.sendall((txt + "\r\n").encode("utf-8"))
                    sock.settimeout(0.1)
                    self._emit("tx", txt if txt else "(Enter)")
                try:
                    data = sock.recv(4096)
                except socket.timeout:
                    data = None
                if data == b"":
                    break
                if data:
                    self.rx_bytes += len(data)
                    self.t_rx = time.time()
                    buf += dec.decode(data)
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        self._emit("rx", line.rstrip("\r"))
                    t_part = time.time() if buf else None
                elif buf and t_part and time.time() - t_part >= PARTIAL_FLUSH_S:
                    self._emit("rx", buf.rstrip("\r"))     # 줄바꿈 없이 멈춘 글자 (프롬프트 등)
                    buf, t_part = "", None
        except OSError as e:
            why = f"통신 끊김 ({e})"
        finally:
            if buf.strip():
                self._emit("rx", buf.rstrip("\r"))
            try:
                sock.close()
            except OSError:
                pass
            self.state = "끊김"
            self._emit("sys", f"연결 끊김: {why}")


# ─────────────────────────── 탭 화면 ───────────────────────────
class ArduinoTermTab(ttk.Frame if ttk else object):
    """cfg: 저장된 설정 dict (gap_gui_settings.json 의 "arduino"). on_log: 메인 로그창에 보낼 함수 (UI 스레드에서 불림)."""

    def __init__(self, master, cfg=None, on_log=None):
        super().__init__(master)
        c = dict(DEFAULTS)
        if isinstance(cfg, dict):
            c.update({k: cfg[k] for k in DEFAULTS if k in cfg})
        self.on_log = on_log
        self.link = ArduinoLink()
        self.link.start()
        self.v_host = tk.StringVar(value=str(c["host"]))
        self.v_port = tk.StringVar(value=str(c["port"]))
        self.v_auto = tk.BooleanVar(value=bool(c["auto_reconnect"]))
        self.v_ts = tk.BooleanVar(value=bool(c["timestamp"]))
        self.v_scroll = tk.BooleanVar(value=bool(c["autoscroll"]))
        self.v_send = tk.StringVar()
        self.hist, self.hist_i = [], 0
        self.n_lines = 0
        self._closed = False
        self._last_state = None
        self._build()
        self.after(50, self._poll)

    # ---- 화면
    def _build(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(top, text="Host").pack(side="left")
        ttk.Entry(top, width=15, textvariable=self.v_host).pack(side="left", padx=(3, 8))
        ttk.Label(top, text="Port").pack(side="left")
        ttk.Entry(top, width=6, textvariable=self.v_port).pack(side="left", padx=(3, 8))
        ttk.Label(top, text="(Raw, UTF-8)", foreground="#777").pack(side="left", padx=(0, 8))
        self.b_conn = ttk.Button(top, text="연결", command=self.on_connect)
        self.b_conn.pack(side="left", padx=2)
        ttk.Checkbutton(top, text="자동 재접속", variable=self.v_auto).pack(side="left", padx=(10, 2))
        self.lb_state = tk.Label(top, text="끊김", font=("Arial", 11, "bold"), bg="#888", fg="white", width=12)
        self.lb_state.pack(side="left", padx=10)
        self.lb_info = ttk.Label(top, text="", foreground="#555")
        self.lb_info.pack(side="left", padx=4)

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=2)
        ttk.Button(bar, text="상태 ?", command=lambda: self._send("?")).pack(side="left", padx=2)
        ttk.Button(bar, text="Enter", command=lambda: self._send("")).pack(side="left", padx=2)
        ttk.Checkbutton(bar, text="시각 표시", variable=self.v_ts).pack(side="left", padx=(12, 2))
        ttk.Checkbutton(bar, text="자동 스크롤", variable=self.v_scroll).pack(side="left", padx=2)
        ttk.Button(bar, text="화면 지우기", command=self.clear).pack(side="left", padx=(12, 2))
        ttk.Button(bar, text="로그 폴더 열기", command=self.open_log_dir).pack(side="left", padx=2)
        ttk.Label(bar, text="PuTTY 와 동시에 접속하지 마세요 (아두이노는 접속 1개)", foreground="#a60").pack(side="left", padx=12)

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, padx=6, pady=2)
        self.txt = tk.Text(mid, height=28, width=120, bg="#111", fg="#ddd", insertbackground="#ddd",
                           font=("Consolas", 10), wrap="char", state="disabled")
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        self.txt.tag_configure("ts", foreground="#777")
        self.txt.tag_configure("tx", foreground="#6cf")
        self.txt.tag_configure("sys", foreground="#fc6")
        self.txt.tag_configure("alert", foreground="#f66")
        self.txt.tag_configure("arcl", foreground="#9e9")

        bot = ttk.Frame(self)
        bot.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Label(bot, text="보내기").pack(side="left")
        ent = ttk.Entry(bot, textvariable=self.v_send)
        ent.pack(side="left", fill="x", expand=True, padx=4)
        ent.bind("<Return>", lambda e: self._send_entry())
        ent.bind("<Up>", lambda e: self._hist_move(-1))
        ent.bind("<Down>", lambda e: self._hist_move(1))
        ttk.Button(bot, text="보내기 (Enter)", command=self._send_entry).pack(side="left")

    # ---- 동작
    def on_connect(self):
        if self.link.want:
            self.link.close_link()
            return
        try:
            port = int(self.v_port.get())
            if not 0 < port < 65536:
                raise ValueError
        except ValueError:
            messagebox.showerror("아두이노", "포트는 1~65535 숫자로 입력하세요.", parent=self)
            return
        host = self.v_host.get().strip()
        if not host:
            messagebox.showerror("아두이노", "Host(IP)를 입력하세요.", parent=self)
            return
        self.link.open(host, port, self.v_auto.get())

    def _send(self, text):
        if not self.link.send(text):
            self._append(time.time(), "sys", "연결돼 있지 않아 보내지 못함")

    def _send_entry(self):
        t = self.v_send.get()
        self._send(t)
        if t and (not self.hist or self.hist[-1] != t):
            self.hist.append(t)
        self.hist_i = len(self.hist)
        self.v_send.set("")

    def _hist_move(self, d):
        if not self.hist:
            return "break"
        self.hist_i = max(0, min(len(self.hist), self.hist_i + d))
        self.v_send.set(self.hist[self.hist_i] if self.hist_i < len(self.hist) else "")
        return "break"

    def clear(self):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")
        self.n_lines = 0

    def open_log_dir(self):
        LOG_DIR.mkdir(exist_ok=True)
        try:
            os.startfile(str(LOG_DIR))          # Windows
        except (AttributeError, OSError):
            messagebox.showinfo("로그 폴더", str(LOG_DIR), parent=self)

    def _append(self, t, kind, text):
        self.txt.configure(state="normal")
        if self.v_ts.get():
            self.txt.insert("end", time.strftime("%H:%M:%S ", time.localtime(t)), "ts")
        if kind == "tx":
            tag, text = "tx", ">> " + text
        elif kind == "sys":
            tag, text = "sys", "## " + text
        elif any(w in text.upper() for w in ALERT_WORDS):
            tag = "alert"
        elif "ARCL" in text:
            tag = "arcl"
        else:
            tag = ()
        self.txt.insert("end", text + "\n", tag)
        self.n_lines += 1
        if self.n_lines > MAX_LINES:
            cut = self.n_lines - MAX_LINES + 500
            self.txt.delete("1.0", f"{cut + 1}.0")
            self.n_lines -= cut
        self.txt.configure(state="disabled")

    def _poll(self):
        if self._closed:
            return
        try:
            n = 0
            q = self.link.lines
            while q and n < 500:                    # 한 번에 너무 많이 그리면 UI 가 멈춤
                t, kind, text = q.popleft()
                self._append(t, kind, text)
                if self.on_log and (kind == "sys" or (kind == "rx" and any(w in text.upper() for w in ALERT_WORDS))):
                    try:
                        self.on_log(text)
                    except Exception:  # noqa: BLE001
                        pass
                n += 1
            if n and self.v_scroll.get():
                self.txt.see("end")
            st = self.link.state
            if st != self._last_state:
                self._last_state = st
                self.lb_state.configure(text=st, bg={"연결됨": "#2e9e4f", "접속 중": "#c80", "재접속 대기": "#c80"}.get(st, "#888"))
            self.b_conn.configure(text="해제" if self.link.want else "연결")
            tr = self.link.t_rx
            self.lb_info.configure(text=(f"받은 {self.link.rx_bytes:,} B, 마지막 수신 {time.time() - tr:.0f}초 전"
                                         if tr else ""))
        except Exception:  # noqa: BLE001  (화면 갱신 오류가 루프를 멈추지 않게)
            pass
        self.after(50, self._poll)

    # ---- 설정 / 종료
    def get_settings(self):
        try:
            port = int(self.v_port.get())
        except ValueError:
            port = DEFAULTS["port"]
        return {"host": self.v_host.get().strip(), "port": port, "auto_reconnect": bool(self.v_auto.get()),
                "timestamp": bool(self.v_ts.get()), "autoscroll": bool(self.v_scroll.get())}

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.link.stop()
        self.link.join(timeout=1.5)


def run_gui():
    """단독 실행: 탭 4 화면만 띄움."""
    root = tk.Tk()
    root.title("아두이노 원격 로그 (Raw TCP)")
    tab = ArduinoTermTab(root)
    tab.pack(fill="both", expand=True)

    def on_close():
        tab.close()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
