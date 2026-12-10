# -*- coding: utf-8 -*-
"""NG 원인 분석 (12/8 추가).

실시간 검사 프레임 기록(여러 장) 또는 한 장의 검사 결과에서
'무엇이 허용치를 넘어서 NG 가 났는지'를 대주제 -> 소주제 -> 상세 3단계로 정리하고,
그것을 보여 주는 창(AnalysisWindow: 뒤로 / X 닫기)을 제공한다.

검사 판정 로직은 건드리지 않는다. 판정 결과(res["checks"])를 읽어서 정리만 한다.
"""
import time
import tkinter as tk
from tkinter import ttk

VIEW_NAME = {"up": "프론트", "down": "백", "left": "좌측", "right": "우측"}

CAT_GAP = "상하부 조립 이격"
CAT_LIFT = "상판 들뜸 · 기울기"
CAT_MEAS = "측정 불가 · 차 없음"
CAT_ORDER = [CAT_GAP, CAT_LIFT, "보닛 조립", "트렁크 조립", "차문 조립", CAT_MEAS, "기타"]
PART_NAMES = ("보닛", "트렁크", "차문")


def category(name):
    if name in ("기준 초과 측정선", "최대 이격"):
        return CAT_GAP
    if name in ("상판 들뜸", "상판 기울기", "지그 기준 기울기"):
        return CAT_LIFT
    for p in PART_NAMES:
        if name.startswith(p):
            return f"{p} 조립"
    return "기타"


def _josa(word, pair):
    """받침 유무에 따라 조사 고르기. pair = ("이", "가") / ("을", "를") / ("은", "는")."""
    ch = word[-1] if word else ""
    has = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0
    return word + (pair[0] if has else pair[1])


def _part_of(name):
    for p in PART_NAMES:
        if name.startswith(p):
            return p
    return "부품"


def explain(name):
    """(무슨 뜻인지, 현장에서 확인할 곳)."""
    p = _part_of(name)
    if name == "최대 이격":
        return ("차체(상판)와 하판 사이에서 가장 넓게 벌어진 틈입니다. 허용치보다 크면 차체가 하판에 덜 눌려 조립됐다는 뜻입니다.",
                "차체를 하판 쪽으로 눌러 밀착되는지, 체결부(끼움)가 끝까지 들어갔는지, 사이에 이물질이 없는지 확인하세요.")
    if name == "기준 초과 측정선":
        return ("허용치를 넘는 틈이 나온 측정선의 개수입니다. NG 조건 개수 이상이면 틈이 한 점이 아니라 넓은 구간에 걸쳐 있다는 뜻입니다.",
                "overlay 의 빨간 선이 몰린 구간(앞쪽/뒤쪽/가운데)을 보고 그 위치의 체결 상태를 확인하세요.")
    if name == "상판 들뜸":
        return ("차체 전체가 하판에서 떠 있는 높이(양 끝으로 추정)입니다. 하판 색·두께에 따라 값이 흔들려 현재는 표시만 하고 판정은 기울기로 합니다.",
                "기울기 항목과 함께 보세요. 둘 다 크면 차체가 통째로 덜 눌린 것입니다.")
    if name == "상판 기울기":
        return ("차체 양 끝의 들뜬 높이 차이입니다. 크면 한쪽 끝만 들려 있다는 뜻입니다.",
                "들뜬 쪽(값이 큰 쪽) 끝의 체결부를 눌러 보세요.")
    if name == "지그 기준 기울기":
        return ("노란 지그 아랫선 대비 차체가 기울어진 정도입니다. 크면 차가 지그에 비뚤게 올라갔거나 한쪽이 들린 것입니다.",
                "차가 지그에 똑바로 앉았는지, 한쪽 아래에 걸린 것이 없는지 확인하세요.")
    if name.endswith("높이 차이"):
        return (f"{p} 높이가 정상품 기준과 다릅니다. {_josa(p, ('이', '가'))} 밀렸거나 들렸거나 다른 부품이 끼워진 경우입니다.",
                f"{_josa(p, ('이', '가'))} 끝까지 끼워졌는지, 앞끝이 들리지 않았는지 확인하세요.")
    if name.endswith("폭 차이"):
        return (f"{p} 폭이 정상품 기준과 다릅니다. 좌우로 틀어졌거나 다른 부품인 경우입니다.",
                f"{_josa(p, ('이', '가'))} 좌우 가운데에 맞게 끼워졌는지 확인하세요.")
    if name.endswith("길이 차이"):
        return (f"{p} 길이(앞끝~이음선)가 정상품 기준과 다릅니다. 앞뒤로 밀렸거나, 차가 지그 위에서 많이 돌아간 경우입니다.",
                f"{_josa(p, ('이', '가'))} 앞뒤로 밀리지 않았는지, 차가 지그에 똑바로 놓였는지 확인하세요.")
    if name.endswith("이음선 벌어짐"):
        return (f"{p} 앞끝 이음선이 넓고 어둡게 보입니다. {_josa(p, ('이', '가'))} 들려서 틈 사이로 속이 보이는 경우입니다.",
                f"{p} 앞끝을 눌러 들뜸이 없어지는지 확인하세요.")
    if name.endswith("모양(테두리 직선)"):
        return (f"{p} 테두리(이음선)가 곧은 선이 아닙니다. 모서리가 깨지거나 잘렸거나 변형된 부품입니다.",
                f"{p} 모서리(특히 빨간 점이 찍힌 쪽)를 눈으로 확인하세요.")
    if name.endswith("미검출"):
        return (f"화면에서 {_josa(p, ('을', '를'))} 찾지 못했습니다. 부품이 없거나 위치가 크게 벗어났거나, 차를 반대로 올린 경우입니다.",
                f"{_josa(p, ('이', '가'))} 있는지, 차 방향이 맞는지(1차/2차) 확인하세요.")
    if name.endswith("측정 불가"):
        return (f"{_josa(p, ('을', '를'))} 잴 기준선(지그 아랫선 등)을 찾지 못했습니다.",
                "지그가 화면(ROI) 안에 들어오는지, 손이나 물건이 가리지 않는지 확인하세요.")
    return ("허용치를 넘은 항목입니다.", "overlay 화면에서 빨간 표시가 있는 곳을 확인하세요.")


def _fmt(v):
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def _limit_text(c):
    if c.get("unit") == "개":                      # 기준 초과 측정선: limit = NG 조건 - 1
        return f"NG 조건 {int(c['limit']) + 1}개 이상"
    if c.get("limit") in (0, None) and not c.get("unit"):
        return ""
    return f"허용 {_fmt(c['limit'])}{c.get('unit', '')}"


def slim(res):
    """프레임 기록에 남길 최소 정보 (메모리 절약)."""
    return {"verdict": res.get("verdict"), "reason": res.get("reason", ""),
            "checks": [{k: c.get(k) for k in ("name", "value", "limit", "unit", "ok", "text")} for c in res.get("checks", [])],
            "n_over": res.get("n_over"), "n_valid": res.get("n_valid"), "min_cols": res.get("min_cols"),
            "gap_max_mm": res.get("gap_max_mm"), "limit_mm": res.get("limit_mm")}


def entry_from_live(cam, view, out):
    """LiveWorker 결과 1건 -> 기록 항목."""
    e = {"t": out.get("t", time.time()), "cam": cam, "view": view}
    if out.get("state") == "ok":
        e["res"] = slim(out["res"])
        e["stable"] = out.get("stable")
    else:
        e["msg"] = out.get("msg", "")
        e["kind"] = out.get("kind", "other")
    return e


def _check_stats(entries):
    """검사명 -> 통계."""
    st = {}
    for e in entries:
        res = e.get("res")
        if not res:
            continue
        for c in res["checks"]:
            s = st.setdefault(c["name"], {"name": c["name"], "n": 0, "fail": 0, "vals": [], "unit": c.get("unit", ""), "worst_v": None,
                                          "limit": c.get("limit"), "worst": None, "check": c})
            s["n"] += 1
            try:
                v = float(c["value"])
            except (TypeError, ValueError):
                v = None
            if v is not None:
                s["vals"].append(v)
            if not c["ok"]:
                s["fail"] += 1
                if s["worst"] is None or (v is not None and v > (s["worst_v"] or -1e9)):
                    s["worst"], s["worst_v"] = c, v
    return st


def _freq(fail, n):
    return f"{n}프레임 중 {fail}회({100.0 * fail / n:.0f}%) 허용치 초과" if n > 1 else ("허용치 초과" if fail else "허용치 이내")


def build_tree(entries_by_view, title, note=""):
    """entries_by_view: {view: [기록 항목...]} (순서 유지). 반환: 창에 넣을 트리.
    노드 = {"title", "summary", "color", "children": [...]} 또는 상세 노드 {"title", "lines": [...]}."""
    roots, head = [], []
    for view, entries in entries_by_view.items():
        vn = VIEW_NAME.get(view, view)
        judged = [e for e in entries if e.get("res")]
        msgs = [e for e in entries if not e.get("res")]
        n = len(judged)
        n_ng = sum(1 for e in judged if e["res"]["verdict"] == "NG")
        last_stable = next((e.get("stable") for e in reversed(judged) if e.get("stable")), None)
        verdict = last_stable or (judged[-1]["res"]["verdict"] if judged else ("측정 불가" if msgs else "-"))
        head.append(f"{vn}: {verdict}" + (f"  (검사 {n}프레임 중 NG {n_ng}회)" if n > 1 else "")
                    + (f", 측정 불가 {len(msgs)}회" if msgs else ""))
        stats = _check_stats(judged)
        cats = {}
        for s in stats.values():
            if s["fail"]:
                cats.setdefault(category(s["name"]), []).append(s)
        for cat in sorted(cats, key=lambda k: CAT_ORDER.index(k) if k in CAT_ORDER else 99):
            ss = sorted(cats[cat], key=lambda s: -s["fail"])
            top = ss[0]
            kids = []
            for s in ss + [x for x in stats.values() if category(x["name"]) == cat and not x["fail"]]:
                kids.append(_check_node(s))
            roots.append({"title": f"[{vn}] {cat}",
                          "summary": f"{top['name']} 최대 {_fmt(max(top['vals']) if top['vals'] else top['check']['value'])}"
                                     f"{top['unit']} ({_limit_text(top['check'])}) · {_freq(top['fail'], top['n'])}",
                          "color": "#c00000", "children": kids, "sev": top["fail"] / max(1, top["n"])})
        if msgs:
            groups = {}
            for e in msgs:
                key = {"nocar": "차 없음", "noref": "ROI/기준 미설정"}.get(e.get("kind"), "검사 불가")
                groups.setdefault(key, []).append(e)
            kids = []
            for key, es in groups.items():
                txt = es[-1].get("msg", "")
                kids.append({"title": f"{key} {len(es)}회", "summary": txt[:80], "color": "#b06000",
                             "lines": [f"{vn} 화면이 {len(es)}회 '{key}' 상태였습니다.", f"마지막 메시지: {txt}", "",
                                       "확인할 곳: " + {"차 없음": "차가 지그 위에 있는지, 카메라가 해당 면을 보고 있는지.",
                                                     "ROI/기준 미설정": "탭 2 에서 이 면의 ROI 가 지정됐는지."}.get(
                                           key, "지그/차가 화면(ROI) 안에 다 들어오는지, 손이나 물건이 가리지 않는지, 조명이 바뀌지 않았는지.")]})
            roots.append({"title": f"[{vn}] {CAT_MEAS}", "summary": " / ".join(f"{k} {len(v)}회" for k, v in groups.items()),
                          "color": "#b06000", "children": kids, "sev": 0.5 * len(msgs) / max(1, len(entries))})
    roots.sort(key=lambda r: -r["sev"])
    return {"title": title, "head": head, "note": note, "children": roots}


def _check_node(s):
    c = s["worst"] or s["check"]
    meaning, todo = explain(s["name"])
    vals = sorted(s["vals"])
    lines = [f"무슨 뜻: {meaning}", ""]
    if vals:
        mid = vals[len(vals) // 2]
        lines.append(f"측정값: 최대 {_fmt(vals[-1])}{s['unit']} / 중앙값 {_fmt(mid)}{s['unit']} / 최소 {_fmt(vals[0])}{s['unit']}"
                     + (f"  ({_limit_text(c)})" if _limit_text(c) else ""))
    lines.append(f"빈도: {_freq(s['fail'], s['n'])}")
    if s["worst"] is not None and s["worst"].get("text"):
        lines.append(f"가장 나빴던 프레임: {s['worst']['text']}")
    lines += ["", f"확인할 곳: {todo}"]
    return {"title": s["name"] + ("" if s["fail"] else "  (정상)"),
            "summary": (f"최대 {_fmt(vals[-1])}{s['unit']} · " if vals else "") + _freq(s["fail"], s["n"]),
            "color": "#c00000" if s["fail"] else "#2e7d32", "lines": lines}


class AnalysisWindow:
    """대주제 목록 -> 소주제 -> 상세. [◀ 뒤로] 한 칸씩, [✕] 창 닫기. 창은 하나만 띄우고 내용을 바꾼다."""

    def __init__(self, root):
        self.root = root
        self.top = None
        self.stack = []

    def show(self, tree, alarm=False):
        if self.top is None or not self.top.winfo_exists():
            self.top = tk.Toplevel(self.root)
            self.top.geometry("720x520")
            self.top.protocol("WM_DELETE_WINDOW", self.close)
            bar = tk.Frame(self.top, bg="#333")
            bar.pack(fill="x")
            self.back_btn = tk.Button(bar, text="◀ 뒤로", font=("Arial", 11, "bold"), command=self.back, relief="flat",
                                      bg="#555", fg="white", activebackground="#777")
            self.back_btn.pack(side="left", padx=6, pady=6)
            tk.Button(bar, text="✕", font=("Arial", 13, "bold"), command=self.close, relief="flat", bg="#c0392b", fg="white",
                      activebackground="#e74c3c", width=3).pack(side="right", padx=6, pady=6)      # 제목이 길어도 안 가려지게 먼저 배치
            self.title_lb = tk.Label(bar, text="", font=("Arial", 13, "bold"), bg="#333", fg="white", anchor="w")
            self.title_lb.pack(side="left", padx=8, fill="x", expand=True)
            self.crumb_lb = tk.Label(self.top, text="", font=("Arial", 10), bg="#e8e8e8", fg="#333", anchor="w",
                                     justify="left", wraplength=690)
            self.crumb_lb.pack(fill="x")
            self.body = tk.Frame(self.top, bg="white")
            self.body.pack(fill="both", expand=True)
        self.top.title(tree["title"])
        self.stack = [tree]
        self._render()
        if alarm:                                        # 알람: 맨 앞으로 잠깐 띄움
            self.top.deiconify()
            self.top.lift()
            self.top.attributes("-topmost", True)
            self.top.after(1500, lambda: self.top.winfo_exists() and self.top.attributes("-topmost", False))
            self.top.bell()

    def close(self):
        if self.top is not None and self.top.winfo_exists():
            self.top.destroy()
        self.top = None
        self.stack = []

    def back(self):
        if len(self.stack) > 1:
            self.stack.pop()
            self._render()

    def open(self, node):
        self.stack.append(node)
        self._render()

    def _render(self):
        for w in self.body.winfo_children():
            w.destroy()
        node = self.stack[-1]
        self.back_btn.configure(state="normal" if len(self.stack) > 1 else "disabled")
        self.title_lb.configure(text=self.stack[0]["title"])
        self.crumb_lb.configure(text="  위치: " + " > ".join(["원인 목록"] + [n["title"] for n in self.stack[1:]]))
        wrap = 680
        if len(self.stack) == 1:                         # 대주제 목록
            for h in node.get("head", []):
                tk.Label(self.body, text=h, font=("Arial", 11, "bold"), bg="white", anchor="w").pack(fill="x", padx=12, pady=(6, 0))
            if node.get("note"):
                tk.Label(self.body, text=node["note"], font=("Arial", 10), fg="#555", bg="white", anchor="w", justify="left",
                         wraplength=wrap).pack(fill="x", padx=12, pady=(2, 0))
            tk.Label(self.body, text="NG 원인 (누르면 자세히)" if node["children"] else "허용치를 넘은 항목이 없습니다 (NG 원인 없음).",
                     font=("Arial", 10), fg="#333", bg="white", anchor="w").pack(fill="x", padx=12, pady=(10, 2))
        if "lines" in node:                              # 상세
            for ln in node["lines"]:
                tk.Label(self.body, text=ln, font=("Arial", 11), bg="white", anchor="w", justify="left",
                         wraplength=wrap).pack(fill="x", padx=14, pady=1)
            return
        if len(self.stack) > 1:
            tk.Label(self.body, text=node.get("summary", ""), font=("Arial", 11, "bold"), bg="white", fg=node.get("color", "black"),
                     anchor="w", justify="left", wraplength=wrap).pack(fill="x", padx=12, pady=(8, 2))
            tk.Label(self.body, text="세부 항목 (누르면 무엇이 문제인지)", font=("Arial", 10), fg="#333", bg="white",
                     anchor="w").pack(fill="x", padx=12, pady=(6, 2))
        for ch in node.get("children", []):
            row = tk.Frame(self.body, bg="#f4f4f4", highlightbackground="#ccc", highlightthickness=1, cursor="hand2")
            row.pack(fill="x", padx=12, pady=3)
            t = tk.Label(row, text="▶ " + ch["title"], font=("Arial", 12, "bold"), fg=ch.get("color", "black"), bg="#f4f4f4",
                         anchor="w")
            t.pack(fill="x", padx=8, pady=(4, 0))
            s = tk.Label(row, text=ch.get("summary", ""), font=("Arial", 10), fg="#333", bg="#f4f4f4", anchor="w",
                         justify="left", wraplength=wrap - 30)
            s.pack(fill="x", padx=22, pady=(0, 4))
            for w in (row, t, s):
                w.bind("<Button-1>", lambda e, c=ch: self.open(c))
