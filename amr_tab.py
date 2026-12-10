# -*- coding: utf-8 -*-
"""
amr_tab.py — car_inspect_gap_gui.py 의 탭 3 "AMR · 컨베이어" 화면 (흐름은 amr_auto.py)

GUI 안에서: App.build_ui 가 AmrTab(부모, 설정, get_shared_plc=..., on_log=..., save_cb=...) 로 만든다.
단독 실행(시험용): python amr_tab.py   (PLC 는 '별도 연결'로만, 설정은 amr_settings.json)
"""
import tkinter as tk
from tkinter import ttk, messagebox

from amr_auto import AmrFlow, AmrSettings, list_serial_ports

GREEN, YELLOW, RED, GRAY, OFF = "#2e9d4f", "#f0b400", "#d9363e", "#9a9a9a", "#d6d6d6"

STEPS = [
    "PLC: AMR 호출 비트 ON ({call})",
    "아두이노 → Omron: {goal} 이동 명령",
    "Omron 이동 완료 → 도착 비트 ON ({arrived})",
    "PLC → ABB 1200: 완성차 적재 명령",
    "ArUco 마커 기준 위치 오차 계산",
    "보정 후 AMR 위 컨베이어에 적재",
    "PLC: 적재 완료 비트 ON ({loaded})",
    "아두이노: 컨베이어 정회전 (D10)",
    "포토센서 D8 ON → 컨베이어 정지",
]
# 흐름 상태 → 진행 중인 단계 묶음
GROUPS = {"IDLE": (1,), "MOVING": (2, 3), "WAIT_LOAD": (4, 5, 6, 7), "CONVEYING": (8, 9)}
ORDER = ["IDLE", "MOVING", "WAIT_LOAD", "CONVEYING", "DONE"]


class AmrTab(ttk.Frame):
    def __init__(self, master, settings: AmrSettings = None, get_shared_plc=None, on_log=None, save_cb=None):
        super().__init__(master, padding=6)
        self.s = settings or AmrSettings.load()
        self.save_cb = save_cb                  # None 이면 amr_settings.json 에 저장 (단독 실행)
        self.can_share = get_shared_plc is not None
        if not self.can_share:
            self.s.plc_link = "own"
        self.flow = AmrFlow(self.s, get_shared_plc=get_shared_plc, on_log=on_log)
        self._last_active = "IDLE"
        self._build()
        self._refresh_ports()
        self.after(200, self._tick)

    # ───────────── 화면 ─────────────
    def _build(self):
        left = ttk.Frame(self)
        left.pack(side="left", fill="y", padx=(0, 8))
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)

        # 연결
        f = ttk.LabelFrame(left, text="연결", padding=6)
        f.pack(fill="x")
        self.v_link = tk.StringVar(value="탭 1 연결 공유" if self.s.plc_link != "own" else "별도 연결")
        self.v_ip = tk.StringVar(value=self.s.plc_ip)
        self.v_port = tk.StringVar(value=str(self.s.plc_port))
        self.v_mode = tk.StringVar(value={"bin": "바이너리", "ascii": "ASCII"}.get(self.s.plc_mode, "자동"))
        self.v_series = tk.StringVar(value="iQ-R" if self.s.plc_series == "R" else "Q/L/iQ-F")
        ttk.Label(f, text="PLC").grid(row=0, column=0, sticky="w")
        cb_link = ttk.Combobox(f, textvariable=self.v_link, width=13, state="readonly",
                               values=["탭 1 연결 공유", "별도 연결"] if self.can_share else ["별도 연결"])
        cb_link.grid(row=0, column=1, sticky="w")
        cb_link.bind("<<ComboboxSelected>>", lambda e: self._link_changed())
        self.lamp_plc = self._lamp(f, "PLC")
        self.lamp_plc.grid(row=0, column=2, columnspan=2, sticky="w", padx=(6, 0))
        self.own_frame = ttk.Frame(f)
        self.own_frame.grid(row=1, column=0, columnspan=4, sticky="w")
        o = self.own_frame
        ttk.Label(o, text="IP").grid(row=0, column=0, sticky="w")
        ttk.Entry(o, textvariable=self.v_ip, width=14).grid(row=0, column=1, sticky="w")
        ttk.Label(o, text="포트").grid(row=0, column=2, sticky="w", padx=(6, 0))
        ttk.Entry(o, textvariable=self.v_port, width=6).grid(row=0, column=3, sticky="w")
        ttk.Combobox(o, textvariable=self.v_series, values=["Q/L/iQ-F", "iQ-R"], width=9,
                     state="readonly").grid(row=1, column=1, sticky="w")
        ttk.Combobox(o, textvariable=self.v_mode, values=["자동", "바이너리", "ASCII"], width=7,
                     state="readonly").grid(row=1, column=2, columnspan=2, sticky="w", padx=(6, 0))
        bo = ttk.Frame(o)
        bo.grid(row=2, column=0, columnspan=4, sticky="w", pady=(2, 0))
        ttk.Button(bo, text="PLC 연결", command=self._plc_connect).pack(side="left")
        ttk.Button(bo, text="해제", command=self._plc_disconnect).pack(side="left", padx=4)
        self.share_note = ttk.Label(f, text="탭 1 [PLC 자동 검사 시작]의 연결을 같이 씀", foreground="#666")
        self.share_note.grid(row=2, column=0, columnspan=4, sticky="w", pady=(0, 6))
        self._link_changed(log=False)

        self.v_com = tk.StringVar(value=self.s.serial_port)
        ttk.Label(f, text="아두이노 COM").grid(row=3, column=0, sticky="w")
        self.cb_com = ttk.Combobox(f, textvariable=self.v_com, width=13)
        self.cb_com.grid(row=3, column=1, sticky="w")
        ttk.Button(f, text="↻", width=3, command=self._refresh_ports).grid(row=3, column=2, sticky="w", padx=(6, 0))
        self.lamp_ard = self._lamp(f, "USB")
        self.lamp_ard.grid(row=3, column=3, sticky="w")
        bf2 = ttk.Frame(f)
        bf2.grid(row=4, column=0, columnspan=4, sticky="w", pady=(2, 2))
        ttk.Button(bf2, text="아두이노 연결", command=self._ard_connect).pack(side="left")
        ttk.Button(bf2, text="해제", command=self._ard_disconnect).pack(side="left", padx=4)
        lf = ttk.Frame(f)
        lf.grid(row=5, column=0, columnspan=4, sticky="w")
        self.lamp_wifi = self._lamp(lf, "Wi-Fi")
        self.lamp_wifi.pack(side="left")
        self.lamp_arcl = self._lamp(lf, "Omron ARCL")
        self.lamp_arcl.pack(side="left", padx=6)

        # 설정
        g = ttk.LabelFrame(left, text="설정", padding=6)
        g.pack(fill="x", pady=6)
        self.v = {}
        rows = [("goal", "Omron 목적지 (Goal)"), ("bit_call", "AMR 호출 (PLC→PC)"),
                ("bit_arrived", "AMR 도착 (PC→PLC)"), ("bit_loaded", "적재 완료 (PLC→PC)"),
                ("bit_conv_done", "컨베이어 완료 (선택)"), ("bit_error", "에러 (선택)"),
                ("conv_timeout_ms", "컨베이어 시간 초과 (ms)")]
        for r, (k, label) in enumerate(rows):
            self.v[k] = tk.StringVar(value=str(getattr(self.s, k)))
            ttk.Label(g, text=label).grid(row=r, column=0, sticky="w")
            ttk.Entry(g, textvariable=self.v[k], width=12).grid(row=r, column=1, sticky="w", padx=4)
        ttk.Button(g, text="설정 저장", command=self._save).grid(row=len(rows), column=0, columnspan=2, pady=(4, 0), sticky="w")

        # 자동
        a = ttk.LabelFrame(left, text="자동", padding=6)
        a.pack(fill="x")
        ttk.Button(a, text="▶ 자동 시작", command=self._start).pack(side="left")
        ttk.Button(a, text="■ 정지", command=self._stop).pack(side="left", padx=4)
        ttk.Button(a, text="리셋", command=self._reset).pack(side="left")

        # 수동
        m = ttk.LabelFrame(left, text="수동 (아두이노)", padding=6)
        m.pack(fill="x", pady=6)
        ttk.Button(m, text="AMR 이동", command=lambda: self._manual("GOTO " + self.v["goal"].get().strip())
                   ).grid(row=0, column=0, sticky="ew")
        ttk.Button(m, text="AMR 정지", command=lambda: self._manual("AMRSTOP")).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(m, text="컨베이어 정회전", command=lambda: self._manual(f"CONV {self._int('conv_timeout_ms', 15000)}")
                   ).grid(row=1, column=0, sticky="ew", pady=4)
        ttk.Button(m, text="컨베이어 정지", command=lambda: self._manual("CONVSTOP")).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Button(m, text="상태 요청", command=lambda: self._manual("STATUS")).grid(row=2, column=0, sticky="ew")
        ttk.Label(m, text="자동 중에는 정지만 됨", foreground="#666").grid(row=2, column=1)

        # 오른쪽: 상태
        top = ttk.Frame(right)
        top.pack(fill="x")
        self.lb_state = tk.Label(top, text="자동 정지", font=("맑은 고딕", 16, "bold"), anchor="w",
                                 bg=OFF, padx=10, pady=6)
        self.lb_state.pack(fill="x")
        self.lb_err = ttk.Label(top, text="", foreground=RED)
        self.lb_err.pack(fill="x")

        io = ttk.LabelFrame(right, text="신호", padding=6)
        io.pack(fill="x", pady=4)
        self.io_lamps = {}
        for key in ("bit_call", "bit_arrived", "bit_loaded", "bit_conv_done", "bit_error"):
            lb = self._lamp(io, "")
            lb.pack(side="left", padx=(0, 6))
            self.io_lamps[key] = lb
        self.lamp_d10 = self._lamp(io, "D10 컨베이어")
        self.lamp_d10.pack(side="left", padx=(12, 6))
        self.lamp_d8 = self._lamp(io, "D8 포토센서")
        self.lamp_d8.pack(side="left")
        self.lb_amr = ttk.Label(io, text="AMR: -")
        self.lb_amr.pack(side="left", padx=12)

        st = ttk.LabelFrame(right, text="진행 단계", padding=6)
        st.pack(fill="x")
        self.step_lbl = []
        for i in range(9):
            row = ttk.Frame(st)
            row.pack(fill="x", pady=1)
            num = tk.Label(row, text=str(i + 1), width=3, bg=OFF, font=("맑은 고딕", 10, "bold"))
            num.pack(side="left")
            txt = ttk.Label(row, text="")
            txt.pack(side="left", padx=6)
            self.step_lbl.append((num, txt))
        ttk.Label(st, text="4~7 단계는 PLC·ABB·ArUco 프로그램이 처리 (이 화면은 M2501 ON ~ M2502 ON 사이로 표시)",
                  foreground="#666").pack(anchor="w", pady=(4, 0))

        lg = ttk.LabelFrame(right, text="로그", padding=4)
        lg.pack(fill="both", expand=True, pady=(4, 0))
        self.txt = tk.Text(lg, height=12, font=("Consolas", 9), wrap="none")
        sb = ttk.Scrollbar(lg, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        self._update_step_texts()

    @staticmethod
    def _lamp(parent, text):
        return tk.Label(parent, text=text, bg=OFF, padx=6, pady=2, relief="groove")

    @staticmethod
    def _set_lamp(lb, on, color=GREEN):
        lb.configure(bg=color if on else OFF, fg="white" if on else "black")

    def _update_step_texts(self):
        d = dict(call=self.v["bit_call"].get(), arrived=self.v["bit_arrived"].get(),
                 loaded=self.v["bit_loaded"].get(), goal=self.v["goal"].get())
        for (num, txt), t in zip(self.step_lbl, STEPS):
            txt.configure(text=t.format(**d))

    # ───────────── 동작 ─────────────
    def _int(self, k, default):
        try:
            return int(self.v[k].get())
        except ValueError:
            return default

    def _apply(self):
        s = self.s
        s.plc_link = "own" if self.v_link.get() == "별도 연결" else "shared"
        s.plc_ip = self.v_ip.get().strip()
        s.plc_port = int(self.v_port.get())
        s.plc_mode = {"바이너리": "bin", "ASCII": "ascii"}.get(self.v_mode.get(), "auto")
        s.plc_series = "R" if self.v_series.get() == "iQ-R" else "Q"
        s.serial_port = self.v_com.get().split(" ")[0].strip()
        for k in ("goal", "bit_call", "bit_arrived", "bit_loaded", "bit_conv_done", "bit_error"):
            setattr(s, k, self.v[k].get().strip().upper() if k != "goal" else self.v[k].get().strip())
        s.conv_timeout_ms = int(self.v["conv_timeout_ms"].get())
        self._update_step_texts()

    def _guard(self, fn):
        try:
            self._apply()
            fn()
        except Exception as e:
            self.flow.log(f"오류: {e}")
            messagebox.showerror("AMR", str(e), parent=self)

    def _save(self):
        def do():
            if self.flow.snapshot()["running"]:
                raise RuntimeError("자동 정지 후 저장하세요")
            if self.save_cb:
                self.save_cb()
                self.flow.log("창 3 설정 저장 (gap_gui_settings.json)")
            else:
                self.s.save()
                self.flow.log("설정 저장 (amr_settings.json)")
        self._guard(do)

    def _link_changed(self, log=True):
        if log and self.flow.snapshot()["running"]:
            self.v_link.set("별도 연결" if self.s.plc_link == "own" else "탭 1 연결 공유")
            messagebox.showinfo("AMR", "자동 정지 후 PLC 연결 방식을 바꾸세요.", parent=self)
            return
        own = self.v_link.get() == "별도 연결"
        if own:
            self.own_frame.grid()
            self.share_note.grid_remove()
        else:
            self.own_frame.grid_remove()
            self.share_note.grid()
        if log:
            self._guard(self.flow.connect_plc)

    def _plc_connect(self):
        self._guard(self.flow.connect_plc)

    def _plc_disconnect(self):
        self.flow.disconnect_plc()

    def _ard_connect(self):
        self._guard(self.flow.connect_arduino)

    def _ard_disconnect(self):
        self.flow.disconnect_arduino()

    def _refresh_ports(self):
        ports = list_serial_ports()
        self.cb_com["values"] = [f"{dev} ({desc})" for dev, desc in ports]
        if not self.v_com.get() and ports:
            self.v_com.set(ports[0][0])

    def _start(self):
        self._guard(self.flow.start)

    def _stop(self):
        self.flow.stop()

    def _reset(self):
        self.flow.reset()

    def _manual(self, cmd):
        if self.flow.snapshot()["running"] and cmd not in ("AMRSTOP", "CONVSTOP", "STATUS"):
            messagebox.showinfo("AMR", "자동 중에는 수동 이동/정회전을 쓸 수 없습니다. 먼저 정지하세요.", parent=self)
            return
        try:
            self.flow.manual(cmd)
        except Exception as e:
            messagebox.showerror("AMR", str(e), parent=self)

    def apply_quiet(self):
        """프로그램 종료 저장용: 입력값을 설정에 반영 (잘못된 숫자는 무시)."""
        try:
            self._apply()
        except (ValueError, tk.TclError):
            pass

    def close(self):
        self.flow.close()

    # ───────────── 주기 갱신 ─────────────
    def _tick(self):
        try:
            while True:
                line = self.flow.logq.get_nowait()
                self.txt.insert("end", line + "\n")
                if int(self.txt.index("end-1c").split(".")[0]) > 1000:
                    self.txt.delete("1.0", "200.0")
                self.txt.see("end")
        except Exception:
            pass

        sn = self.flow.snapshot()
        self._set_lamp(self.lamp_plc, sn["plc"])
        self._set_lamp(self.lamp_ard, sn["ard"])
        self._set_lamp(self.lamp_wifi, sn["wifi"] == "OK")
        self._set_lamp(self.lamp_arcl, sn["arcl"] == "OK")
        self._set_lamp(self.lamp_d8, bool(sn["sensor"]), YELLOW)
        self._set_lamp(self.lamp_d10, sn["conv"] == "정회전", YELLOW)
        self.lb_amr.configure(text=f"AMR: {sn['amr']}   컨베이어: {sn['conv']}")
        for key, lb in self.io_lamps.items():
            addr = getattr(self.s, key)
            if not addr:
                lb.configure(text="", bg=OFF)
                lb.pack_forget() if lb.winfo_ismapped() else None
                continue
            if not lb.winfo_ismapped():
                lb.pack(side="left", padx=(0, 6), before=self.lamp_d10)
            lb.configure(text=addr)
            self._set_lamp(lb, sn["bits"].get(addr.upper(), False), RED if key == "bit_error" else GREEN)

        state = sn["state"]
        color = {"STOP": OFF, "ERROR": RED, "DONE": GREEN}.get(state, YELLOW)
        self.lb_state.configure(text=sn["state_text"], bg=color, fg="black" if color in (OFF, YELLOW) else "white")
        self.lb_err.configure(text=sn["err"])

        if state in GROUPS or state == "DONE":
            self._last_active = state
        cur = self._last_active if state in ("ERROR", "STOP") else state
        idx = ORDER.index(cur) if cur in ORDER else 0
        for g_state, nums in GROUPS.items():
            gi = ORDER.index(g_state)
            if state == "STOP":
                c = OFF
            elif gi < idx or cur == "DONE":
                c = GREEN
            elif gi == idx:
                c = RED if state == "ERROR" else YELLOW
            else:
                c = OFF
            for n in nums:
                self.step_lbl[n - 1][0].configure(bg=c, fg="white" if c in (GREEN, RED) else "black")

        self.after(200, self._tick)


def main():
    root = tk.Tk()
    root.title("AMR · 컨베이어 (창 3 단독 실행)")
    root.geometry("1100x700")
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)
    tab = AmrTab(nb)        # 단독 실행: PLC 는 별도 연결만
    nb.add(tab, text="3. AMR · 컨베이어")

    def on_close():
        tab.close()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
