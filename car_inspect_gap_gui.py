"""
완성차 상/하부 이격 검사 GUI (캘리퍼 방식)

필요 파일 (같은 폴더): car_inspect_gap_gui.py, gap_caliper.py, part_caliper.py, ng_analysis.py, plc_auto.py, aruco_align.py,
                      arduino_term.py
탭 4 (12/9): 아두이노(192.168.3.33:23, Raw) 원격 로그 - PuTTY 대신
카메라 (12/9): 1번 = 프론트/백, 2번 = 좌/우 (탭 1), 3번 = ArUco 위치 보정 (탭 3). 셋 다 1280x720

실행 (이 파일이 있는 폴더에서)
  python -m pip install opencv-python numpy     # 처음 한 번
  python car_inspect_gap_gui.py                  # GUI 실행 (안 되면: py car_inspect_gap_gui.py)
  python gap_caliper.py 사진.jpg --view side --roi 360 220 780 260   # 사진 한 장만 측정 (front: --roi 630 320 220 180)
"""
import json
import os
import re
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from types import SimpleNamespace

import cv2
import numpy as np

import gap_caliper as gap
import part_caliper as parts
import ng_analysis as na                      # 12/8: NG 원인 분석 창/알람
import plc_auto
import aruco_align as aru                     # 12/9: 탭 3 ArUco 위치 보정 (3번 카메라, 로봇 서버 포트 5000)
import arduino_term as ardt                   # 12/9: 탭 4 아두이노 원격 로그 (PuTTY Raw 접속과 같음)

APP_DIR = Path(__file__).resolve().parent      # 설정 파일·검사 로그(plc_auto.LOG_DIR)는 이 폴더에 저장
SETTINGS_FILE = APP_DIR / "gap_gui_settings.json"

VIEWS = gap.VIEWS
VIEW_KO = {"up": "프론트 (front)", "down": "백 (back)", "left": "좌 (left)", "right": "우 (right)"}   # 12/8: 상/하 -> 프론트/백 (내부 키 up/down 은 설정·PLC 호환 때문에 그대로)
VIEW_UI = {"up": "프론트", "down": "백", "left": "좌측", "right": "우측"}   # 검사 면 선택 상자에 보이는 이름
VIEW_FROM_UI = {t: k for k, t in VIEW_UI.items()}
VIEW_KIND = {"up": "front", "down": "front", "left": "side", "right": "side"}       # 앞·뒤면 / 측면
VIEW_CAM = {v: n for s in plc_auto.STEPS.values() for n, v in s["views"].items()}   # 면 -> 카메라 (plc_auto.STEPS 에서)
IMG_TYPES = [("이미지", "*.jpg *.jpeg *.png *.bmp"), ("모든 파일", "*.*")]
SAVE_TYPES = [("JPEG", "*.jpg"), ("PNG", "*.png"), ("BMP", "*.bmp")]
LW, LH = 480, 360       # 카메라 라이브 화면 크기
PW, PH = 560, 300       # 탭 2 이미지 크기
MAX_SCAN = 6            # 카메라 검색 범위 (인덱스 0 ~ 5)

# 2026-12-04 학원 장비 기준 기본값 (탭 2에서 바꾸면 gap_gui_settings.json 에 저장)
DEFAULT_GAP = {
    "tol_mm": 2.5,          # 이격 허용치: 이 값 이상 벌어진 측정선 = 기준 초과
    "min_cols": 3,          # 기준 초과 측정선이 이 개수 이상이면 NG
    "plate_mm": 5.0,        # 하판 두께
    "jig_color": "white",   # 12/14: 지그 색 "yellow" | "white" (12/14 오후 흰 지그로 교체 -> 기본 흰색)
    "views": {
        "up": {"roi": [630, 320, 220, 180], "ppm": 2.8},
        "down": {"roi": [630, 320, 220, 180], "ppm": 2.8},
        "left": {"roi": [360, 220, 780, 260], "ppm": 2.4},
        "right": {"roi": [360, 220, 780, 260], "ppm": 2.4},
    },
    # 부품(보닛·차문·트렁크) 캘리퍼 검사 (12/7 추가). 기준(refs[부품][면])은 탭 2 [부품 기준 저장]으로 정상품에서 저장.
    # 기준 없는 부품·면은 값만 보여 주고 판정 안 함. off 에 부품 이름(hood/door/trunk)을 넣으면 그 부품 검사 끔
    # tol_ver 2 (12/7 저녁): 민감도 완화 - 측면 1.5 -> 2.0mm, 앞뒷면 2.0 -> 2.5mm. 예전 버전으로 저장된 허용치는 새 값으로 바꿈
    # tol_ver 4 (12/10): 불량 샘플은 모양·이격이 크게 다르게 만들 예정 -> 부품 허용치 2.5 -> 6.0mm (정상품이 차 자세·카메라 처짐으로
    #                    최대 4.4mm 까지 나와 오검출). 예전 버전(2.5mm)으로 저장된 값은 자동으로 6.0mm 로 바뀐다.
    # tol_ver 5 (12/10 저녁): 사용자 요청 '1cm 차이 나면 불량' -> 부품 허용치 6.0 -> 10.0mm
    "parts": {"enabled": True, "tol_front_mm": 10.0, "tol_side_mm": 10.0, "min_lines": 3, "off": [], "refs": {},
              "tol_ver": 5},
}


# ---------------- 도우미 ----------------
def fit(img, w, h, bg=34):
    """비율 유지하며 w x h 캔버스에 맞춤 (letterbox)."""
    canvas = np.full((h, w, 3), bg, np.uint8)
    if img is None:
        cv2.putText(canvas, "NO IMAGE", (w // 2 - 60, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
        return canvas
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


def draw_roi(img, roi):
    if img is None or not roi:
        return img
    out = img.copy()
    x, y, w, h = roi
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), max(2, out.shape[1] // 300))
    return out


def to_photo(img):
    """BGR -> tk.PhotoImage (PPM 방식: PIL 불필요, 압축 비용 없음)."""
    h, w = img.shape[:2]
    header = f"P6 {w} {h} 255\n".encode()
    return tk.PhotoImage(width=w, height=h, data=header + cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes(), format="PPM")


def open_capture(index):
    return cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)


def load_settings():
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001  (파일 없음/깨짐 -> 기본값)
        return {}


def merge_cfg(saved):
    """저장된 설정을 기본값 위에 덮어쓴다 (형식이 맞는 값만)."""
    cfg = json.loads(json.dumps(DEFAULT_GAP))
    if isinstance(saved, dict):
        for k in ("tol_mm", "min_cols", "plate_mm"):
            if isinstance(saved.get(k), (int, float)):
                cfg[k] = saved[k]
        if saved.get("jig_color") in ("yellow", "white"):
            cfg["jig_color"] = saved["jig_color"]
        for v in VIEWS:
            sv = (saved.get("views") or {}).get(v)
            if isinstance(sv, dict):
                roi = sv.get("roi")
                if isinstance(roi, list) and len(roi) == 4 and all(isinstance(t, (int, float)) for t in roi):
                    cfg["views"][v]["roi"] = [int(t) for t in roi]
                elif roi is None and "roi" in sv:
                    cfg["views"][v]["roi"] = None
                if isinstance(sv.get("ppm"), (int, float)) and sv["ppm"] > 0:
                    cfg["views"][v]["ppm"] = float(sv["ppm"])
                if isinstance(sv.get("tilt_ref"), (int, float)):            # 정상품 지그 기준 상대 기울기 (12/7 추가)
                    cfg["views"][v]["tilt_ref"] = float(sv["tilt_ref"])
        sp = saved.get("parts")                                             # 부품 검사 설정/기준 (12/7 추가)
        sh = saved.get("hood")                                              # 12/7 오후 보닛 전용 버전에서 저장한 기준 -> 옮겨 받음
        if not isinstance(sp, dict):
            sp = {}
            if isinstance(sh, dict):
                sp = {k: sh[k] for k in ("enabled", "tol_front_mm", "tol_side_mm", "min_lines") if k in sh}
                if isinstance(sh.get("refs"), dict):
                    sp["refs"] = {"hood": sh["refs"]}
        if isinstance(sp.get("enabled"), bool):
            cfg["parts"]["enabled"] = sp["enabled"]
        if sp.get("tol_ver") == cfg["parts"]["tol_ver"]:                # 같은 버전으로 저장된 허용치만 그대로 씀
            for k in ("tol_front_mm", "tol_side_mm"):
                if isinstance(sp.get(k), (int, float)) and sp[k] > 0:
                    cfg["parts"][k] = float(sp[k])
        if isinstance(sp.get("min_lines"), int) and sp["min_lines"] >= 1:
            cfg["parts"]["min_lines"] = sp["min_lines"]
        if isinstance(sp.get("off"), list):
            cfg["parts"]["off"] = [t for t in sp["off"] if t in parts.PARTS]
        if isinstance(sp.get("refs"), dict):
            cfg["parts"]["refs"] = {pn: {v: r for v, r in pr.items()
                                         if v in VIEWS and isinstance(r, dict) and parts.ref_ok(pn, r)}
                                    for pn, pr in sp["refs"].items() if pn in parts.PARTS and isinstance(pr, dict)}
        if isinstance(sp.get("views"), dict):                              # 측정 위치 직접 조정 (없으면 part_caliper 기본값)
            cfg["parts"]["views"] = sp["views"]
        if isinstance(sp.get("auto_ref_ver"), str):                        # 자동 기준을 이미 넣은 버전 (12/8)
            cfg["parts"]["auto_ref_ver"] = sp["auto_ref_ver"]
    return cfg


AUTO_REF_FILE = APP_DIR / "part_refs_auto.json"   # 12/8: 저장된 양품 사진 여러 장으로 미리 만든 부품 기준


def apply_auto_refs(cfg):
    """part_refs_auto.json 의 기준을 버전마다 한 번만 설정에 넣는다.
    (사용자가 '기준 저장'을 누르지 않아도 되게. 넣은 뒤 사용자가 직접 저장하면 그것이 우선한다.)
    넣은 (부품, 면) 이름 목록을 돌려준다."""
    try:
        data = json.loads(AUTO_REF_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001  (파일 없음/깨짐 -> 아무것도 안 함)
        return []
    ver, refs = data.get("ver"), data.get("refs")
    if not isinstance(ver, str) or not isinstance(refs, dict) or cfg["parts"].get("auto_ref_ver") == ver:
        return []
    done = []
    dst = cfg["parts"].setdefault("refs", {})
    for pn, pr in refs.items():
        if pn not in parts.PARTS or not isinstance(pr, dict):
            continue
        for v, r in pr.items():
            if v in VIEWS and isinstance(r, dict) and parts.ref_ok(pn, r):
                dst.setdefault(pn, {})[v] = r
                done.append(f"{parts.PARTS[pn]['name']}-{VIEW_KO[v]}")
    cfg["parts"]["auto_ref_ver"] = ver
    return done


def part_settings(cfg):
    """part_caliper.measure_part 에 넘길 설정 (저장값 + 측정 위치 기본값)."""
    pc = cfg.get("parts") or {}
    return {"enabled": bool(pc.get("enabled", True)),
            "tol_front_mm": float(pc.get("tol_front_mm", parts.DEFAULT["tol_front_mm"])),
            "tol_side_mm": float(pc.get("tol_side_mm", parts.DEFAULT["tol_side_mm"])),
            "min_lines": int(pc.get("min_lines", parts.DEFAULT["min_lines"])),
            "off": list(pc.get("off") or []),
            "parts_views": pc.get("views") or {}}


def clip_roi(roi, shape):
    """ROI 를 이미지 안으로 자른다. 너무 작아지면 None."""
    h, w = shape[:2]
    x, y, rw, rh = roi
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(w, int(x + rw)), min(h, int(y + rh))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return [x0, y0, x1 - x0, y1 - y0]


# ---------------- 판정 ----------------
class GapError(RuntimeError):
    """측정 불가 (ROI/조명 문제 등). 실시간 화면에 '검사 불가'로 표시."""


# ---------------- 카메라 위치 보정 (12/8 추가) ----------------
# 카메라가 진동/자동 프레이밍 등으로 화면이 밀리면(12/8 카메라2 가 위아래로 -12 ~ +33px 밀림 확인)
# ROI·부품 측정창이 고정 좌표라 엉뚱한 곳을 본다. 매 프레임마다 면별 기준 사진(align_ref/<면>.png)과 비교해
# 밀린 양(dx, dy)을 구하고, 사진을 그만큼 되돌린 뒤 검사한다. (윤곽 세기 영상의 위상 상관 = 배경·지그·기계부 전체로 맞춤)
ALIGN_DIR = APP_DIR / "align_ref"
ALIGN_MAX_PX = 60.0      # 이보다 많이 밀리면 보정하지 않고 '카메라 위치 확인' (검사 불가)
ALIGN_MIN_PX = 1.5       # 이보다 작은 흔들림은 그대로 둠 (보간으로 값이 미세하게 바뀌지 않게)
ALIGN_MIN_NCC = 0.35     # 되돌린 화면과 기준 사진의 윤곽 상관이 이보다 낮으면(화면이 크게 달라짐) 보정 안 함
#  (cv2.phaseCorrelate 의 response 값은 OpenCV 버전마다 크기가 달라 판단에 쓰지 않고, 직접 정규화 상관을 계산한다)
_align_cache = {}


def _align_prep(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g.astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _phase_corr(a, b, win):
    """위상 상관으로 b 가 a 에 비해 (dx, dy) 만큼 밀린 양 (반 해상도 px).
    cv2.phaseCorrelate 대신 numpy FFT 로 직접 계산 (12/8: 노트북 OpenCV 에서 cv2 버전이 엉뚱한 값을 내서 교체)."""
    fa = np.fft.rfft2(a * win)
    fb = np.fft.rfft2(b * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    corr = np.fft.irfft2(r, s=a.shape)
    h, w = corr.shape
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)

    def sub(m, c0, p):
        den = m - 2.0 * c0 + p
        return 0.5 * (m - p) / den if den != 0 else 0.0
    dy = py + sub(corr[(py - 1) % h, px], corr[py, px], corr[(py + 1) % h, px])
    dx = px + sub(corr[py, (px - 1) % w], corr[py, px], corr[py, (px + 1) % w])
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dx), float(dy)


def _align_ncc(ref_e, fe, hx, hy):
    """기준 윤곽(ref_e)과, (hx, hy) 만큼 되돌린 현재 윤곽(fe)의 정규화 상관 (-1 ~ 1). 가장자리 20px 제외."""
    h, w = ref_e.shape
    back = cv2.warpAffine(fe, np.float32([[1, 0, -hx], [0, 1, -hy]]), (w, h))
    a = ref_e[20:h - 20, 20:w - 20].astype(np.float64).ravel()
    b = back[20:h - 20, 20:w - 20].astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def _align_ref(view):
    p = ALIGN_DIR / f"{view}.png"
    try:
        mt = p.stat().st_mtime
    except OSError:
        return None
    c = _align_cache.get(view)
    if c is None or c[0] != mt:
        g = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        e = _align_prep(g)
        win = np.outer(np.hanning(e.shape[0]), np.hanning(e.shape[1])).astype(np.float32)
        c = (mt, g.shape, e, win)
        _align_cache[view] = c
    return c


def align_frame(view, frame):
    """(보정된 frame, info). info: None(기준 없음) 또는 {dx, dy, resp, applied, too_far, text}."""
    c = _align_ref(view)
    if c is None or tuple(frame.shape[:2]) != tuple(c[1]):
        return frame, None
    fe = _align_prep(frame)
    hx, hy = _phase_corr(c[2], fe, c[3])
    dx, dy = 2.0 * hx, 2.0 * hy
    resp = _align_ncc(c[2], fe, hx, hy)
    info = {"dx": round(dx, 1), "dy": round(dy, 1), "resp": round(resp, 2), "applied": False, "too_far": False}
    if resp < ALIGN_MIN_NCC:
        info["text"] = f"카메라 위치 보정: 기준 사진과 너무 달라 보정 안 함 (상관 {resp:.2f} < {ALIGN_MIN_NCC:g})"
        return frame, info
    if max(abs(dx), abs(dy)) > ALIGN_MAX_PX:
        info["too_far"] = True
        info["text"] = f"카메라 위치 확인: 화면이 기준보다 가로 {dx:+.0f} / 세로 {dy:+.0f}px 밀림 (보정 한도 {ALIGN_MAX_PX:g}px)"
        return frame, info
    if max(abs(dx), abs(dy)) < ALIGN_MIN_PX:
        info["text"] = f"카메라 위치 정상 (가로 {dx:+.1f} / 세로 {dy:+.1f}px)"
        return frame, info
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    out = cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    info["applied"] = True
    info["text"] = f"카메라 위치 보정: 화면이 가로 {dx:+.1f} / 세로 {dy:+.1f}px 밀려 있어 되돌려서 검사"
    return out, info


def save_align_ref(view, frame):
    """현재 화면을 이 면의 위치 기준 사진으로 저장 (ROI 를 새로 잡을 때 같이 저장)."""
    ALIGN_DIR.mkdir(exist_ok=True)
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, buf = cv2.imencode(".png", g)
    if ok:
        buf.tofile(str(ALIGN_DIR / f"{view}.png"))
    _align_cache.pop(view, None)


def measure(ref, frame, tol_mm, min_cols):
    """판정 결과(dict, overlay). 차 없음/측정 불가도 dict 로 돌려준다 (탭 2 용)."""
    frame, ainfo = align_frame(ref.view, frame)
    if ainfo and ainfo["too_far"]:
        res = {"view": ref.view, "verdict": "ERR", "reason": ainfo["text"], "align": ainfo}
        return res, frame.copy()
    res, ov = _measure_aligned(ref, frame, tol_mm, min_cols)
    if ainfo:
        res["align"] = ainfo
    return res, ov


def _measure_aligned(ref, frame, tol_mm, min_cols):
    roi = clip_roi(ref.roi, frame.shape)
    if roi is None:
        res = {"view": ref.view, "verdict": "ERR", "reason": f"ROI {ref.roi} 가 화면({frame.shape[1]}x{frame.shape[0]}) 밖입니다"}
        return res, frame.copy()
    res, ov = gap.measure_gap(frame, roi, ref.kind, ref.plate_mm, tol_mm, ppm_hint=ref.ppm, min_cols=int(min_cols),
                              tilt_ref=getattr(ref, "tilt_ref", None))
    res["view"] = ref.view
    res["min_cols"] = int(min_cols)
    pcfg = getattr(ref, "part_cfg", None)
    if pcfg and res.get("verdict") in ("OK", "NG"):          # 부품(보닛·차문·트렁크) 캘리퍼 검사 (12/7 추가). 이격 판정이 된 면만
        prefs = getattr(ref, "part_refs", None) or {}
        cache, prs = {}, []
        for pn in parts.parts_for_view(ref.view, pcfg):
            try:
                pr = parts.measure_part(frame, res, pn, ref.view, ref.ppm, pcfg, prefs.get(pn), cache)
            except Exception as e:  # noqa: BLE001  (부품 검사 오류가 이격 검사를 멈추지 않게)
                nm = parts.PARTS[pn]["name"]
                pr = {"part": pn, "view": ref.view, "name": nm, "tag": parts.PARTS[pn]["tag"], "measured": False,
                      "verdict": None, "checks": [], "meas": None, "err": str(e), "text": f"{nm}: 측정 오류 ({e})"}
            prs.append(pr)
        res["parts"] = {pr["part"]: {k: pr.get(k) for k in ("name", "measured", "verdict", "text", "err")} for pr in prs}
        res["_part_meas"] = {pr["part"]: pr.get("meas") for pr in prs}      # [부품 기준 저장] 용 (화면/로그에는 안 씀)
        new_checks = [c for pr in prs for c in pr["checks"]]
        if new_checks:
            res["checks"] = res.get("checks", []) + new_checks
            res["fail_reasons"] = [c["text"] for c in res["checks"] if not c["ok"]]
        oc = _orient_check(frame, res, ref, pcfg, prs, cache)      # 12/14: 프론트/백 뒤바뀜
        if oc is not None:
            prs.append(oc)
            res["parts"][oc["part"]] = {k: oc.get(k) for k in ("name", "measured", "verdict", "text", "err")}
            res["checks"] = res.get("checks", []) + oc["checks"]
            res["fail_reasons"] = [c["text"] for c in res["checks"] if not c["ok"]]
        ng_parts = [pr for pr in prs if pr.get("verdict") == "NG"]
        if ng_parts:
            why = [c["text"] for pr in ng_parts for c in pr["checks"] if not c["ok"]] or [pr.get("text") for pr in ng_parts]
            # 이격이 이미 NG 면 그 원인 뒤에 붙이고, 이격 OK 였으면 ('최대 이격 ... < 허용치' 문구) 부품 원인으로 바꾼다
            res["reason"] = ", ".join(([res["reason"]] if res["verdict"] == "NG" and res.get("reason") else []) + why)
            res["verdict"] = "NG"
        ov = parts.draw(ov, prs)
    return res, ov


# 12/14: 차 방향(프론트/백) 확인. 프론트(보닛)와 백(트렁크)은 같은 카메라1로 보고 모양이 비슷해서,
#   차를 앞뒤 반대로 놓으면 백 검사에서 앞면이 트렁크 기준과 5.7mm 차이밖에 안 나 허용치(10mm, 6mm 도) 안으로 OK 가 났다.
#   (반대로 1차에서 뒷면을 보닛 기준으로 재면 +13mm 라 NG.) 그래서 이 면 기준과 '반대 면' 기준으로 둘 다 재서
#   반대 면 기준에 확실히 더 가까우면(ORIENT_MARGIN_MM 이상) '차 방향 반대' NG. 좌/우측은 차문 높이 줄 모양(앞쪽 대각)이
#   좌우가 거꾸로라 차문 기준으로 이미 -24mm NG 가 난다 (12/14 사진 확인) -> 여기서는 프론트/백만 본다.
ORIENT_OPP = {"up": ("down", "trunk"), "down": ("up", "hood")}
ORIENT_MIN_MM = 3.0       # 이 면 기준과의 차이(측정선 중앙값)가 이보다 작으면 방향 정상으로 본다 (정상품은 0~1.3mm)
ORIENT_MARGIN_MM = 2.0    # 반대 면 기준과의 차이가 이 면보다 이만큼 이상 작아야 '반대' 로 판정


def _h_err_mm(pr):
    """부품 측정 결과의 높이(H) 측정선별 기준 대비 차이(mm) 절대값 중앙값. 못 쟀으면 None."""
    rows = (pr or {}).get("meas") or {}
    ds = [abs(r["diff_mm"]) for r in (rows.get("H") or []) if r.get("ok") and "diff_mm" in r]
    return float(np.median(ds)) if len(ds) >= 3 else None


def _orient_check(frame, res, ref, pcfg, prs, cache):
    """프론트/백 면에서 차가 앞뒤 반대로 놓였는지. 반대면 NG 부품 결과(dict) 하나, 아니면 None."""
    opp = ORIENT_OPP.get(ref.view)
    if opp is None:
        return None
    opp_view, opp_part = opp
    oref = ((getattr(ref, "all_part_refs", None) or {}).get(opp_part) or {}).get(opp_view)
    own = next((pr for pr in prs if pr.get("part") in ("hood", "trunk")), None)
    if not oref or own is None or own.get("verdict") is None:
        return None
    try:
        op = parts.measure_part(frame, res, opp_part, opp_view, ref.ppm, pcfg, oref, cache)
    except Exception:  # noqa: BLE001  (방향 확인 실패가 검사를 멈추지 않게)
        return None
    e_own, e_opp = _h_err_mm(own), _h_err_mm(op)
    if e_own is None or e_opp is None:
        return None
    bad = e_own >= ORIENT_MIN_MM and e_opp + ORIENT_MARGIN_MM <= e_own
    here, there = VIEW_UI.get(ref.view, ref.view), VIEW_UI.get(opp_view, opp_view)
    txt = (f"차 방향: {there} 모양과 더 닮음 ({here} 기준 차이 {e_own:.1f}mm / {there} 기준 차이 {e_opp:.1f}mm) -> 앞뒤 반대 NG"
           if bad else f"차 방향 정상 ({here} 기준 차이 {e_own:.1f}mm / {there} 기준 {e_opp:.1f}mm)")
    return {"part": "orient", "view": ref.view, "name": "차 방향", "tag": "DIR", "measured": True,
            "verdict": "NG" if bad else "OK", "text": txt, "err": None, "meas": None,
            "checks": [{"name": "차 방향(앞뒤)", "value": round(e_own, 2), "limit": ORIENT_MIN_MM, "unit": "mm",
                        "ok": not bad, "text": txt}]}


def inspect_frame(ref, frame, tol_mm, min_cols):
    """실시간/PLC 용: OK/NG 만 돌려주고 차 없음은 gap.NoCarError, 측정 불가는 GapError."""
    res, ov = measure(ref, frame, tol_mm, min_cols)
    if res["verdict"] == "NOCAR":
        raise gap.NoCarError(res["reason"])
    if res["verdict"] not in ("OK", "NG"):
        raise GapError(res.get("reason", "측정 불가"))
    return res, ov


def result_lines(res):
    """결과를 사람이 읽는 문장으로 (판정 / 초과 측정선 수 / 최대 이격)."""
    if res.get("verdict") not in ("OK", "NG"):
        return [res.get("reason", "-")]
    return [f"기준 초과 측정선 {res['n_over']}/{res['n_valid']}개  (NG 조건: {res.get('min_cols', gap.MIN_COLS)}개 이상)",
            f"최대 이격 {res['gap_max_mm']:g}mm  /  중앙값 {res['gap_median_mm']:g}mm  /  허용치 {res['limit_mm']:g}mm",
            f"px/mm {res['px_per_mm']:g}"] + ([res["lift_text"]] if res.get("lift_text") else []) \
        + ([res["jig_tilt_text"]] if res.get("jig_tilt_text") else []) \
        + [pr["text"] for pr in (res.get("parts") or {}).values() if pr.get("text")] \
        + ([res["align"]["text"]] if (res.get("align") or {}).get("text") else [])


# ---------------- 카메라 슬롯 (백그라운드 스레드로 프레임 수신) ----------------
class CamSlot:
    def __init__(self):
        self.cap = None
        self.index = None
        self.frame = None
        self.seq = 0                    # 새 프레임이 들어올 때마다 증가 (실시간 검사에서 같은 프레임 중복 검사 방지)
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

    @property
    def connected(self):
        return self.running

    def start(self, index):
        cap = open_capture(index)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap, self.index, self.running = cap, index, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def _loop(self):
        while self.running:
            ok, fr = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = fr
                    self.seq += 1
            else:
                time.sleep(0.05)

    def get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()
        self.cap, self.index, self.frame, self.thread = None, None, None, None


# ---------------- 실시간 검사 스레드 ----------------
class LiveInfo(Exception):
    """사용자에게 보여줄 안내 (오류 아님)."""


class LiveWorker(threading.Thread):
    """카메라 최신 프레임을 계속 이격 측정. UI 스레드가 갱신하는 app.snap(일반 dict)만 읽는다."""
    VOTE_N, NG_VOTES = plc_auto.VOTE_N, 3          # 최근 5프레임 중 3번 이상 NG 면 NG (VOTE_N 은 plc_auto 와 공용)

    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.stop_evt = threading.Event()
        self.hist = {1: deque(maxlen=self.VOTE_N), 2: deque(maxlen=self.VOTE_N)}
        self.last = {1: {"seq": -1, "view": None, "t": None}, 2: {"seq": -1, "view": None, "t": None}}

    NG_LOG_DIR = APP_DIR / "ng_log"
    NG_LOG_GAP_S, NG_LOG_MAX = 2.0, 300               # 카메라마다 2초에 1장, 폴더에 최대 300장

    def _save_ng(self, n, view, frame, res):
        """실시간 검사에서 순간 NG 가 나온 원본 프레임을 ng_log 폴더에 저장 (간헐 NG 원인 분석용, 12/8 추가)."""
        try:
            now = time.time()
            if now - self.ng_last.get(n, 0.0) < self.NG_LOG_GAP_S:
                return
            self.ng_last[n] = now
            d = self.NG_LOG_DIR
            d.mkdir(exist_ok=True)
            if sum(1 for _ in d.glob("*.jpg")) >= self.NG_LOG_MAX:     # 꽉 차면 멈추지 말고 통째로 옮기고 새로 시작 (12/8)
                d.rename(d.with_name("ng_log_" + time.strftime("%Y%m%d_%H%M%S", time.localtime(now))))
                d.mkdir(exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now * 1000) % 1000:03d}"
            name = f"{stamp}_cam{n}_{view}"
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                buf.tofile(str(d / (name + ".jpg")))
            with open(d / "ng_log.txt", "a", encoding="utf-8") as f:
                f.write(name + "\t" + " / ".join(gap.short_reasons(res)) + "\n")
        except Exception:  # noqa: BLE001  (로그 저장 실패가 검사를 멈추면 안 됨)
            pass

    def _plc_window_ok(self):
        """12/10 밤: PLC 자동 검사 중이면 1차/2차 판정 시간 안의 프레임만 ng_log 에 저장 (로봇 로딩·로터리 회전·
        2차 후 프론트/좌측 복귀 직후 같은 프레임은 PLC 판정에 안 쓰이므로 저장 안 함). PLC 를 안 쓰면 예전처럼 항상 저장."""
        plc = getattr(self.app, "plc", None)
        if plc is None or not getattr(plc, "running", False):
            return True
        t_end = (getattr(plc, "status", None) or {}).get("window_end")
        return bool(getattr(plc, "live_step", None)) and isinstance(t_end, (int, float)) and time.time() <= t_end

    def _save_err(self, n, view, frame, kind, msg):
        """12/10: 차 없음 / 검사 불가 프레임도 ng_log 에 저장 (원인 분석용). 빈 지그를 계속 쌓지 않도록
        PLC 1차/2차 검사가 시작된 뒤 판정 시간(window_end) 안에서만 저장한다 (로터리 회전 중·대기 중 화면은 저장 안 함).
        ng_log.txt 에는 '[차없음] 이유' 처럼 적는다."""
        plc = getattr(self.app, "plc", None)
        if plc is None or not getattr(plc, "running", False) or not getattr(plc, "live_step", None):
            return
        t_end = (getattr(plc, "status", None) or {}).get("window_end")
        if not isinstance(t_end, (int, float)) or time.time() > t_end:
            return
        self._save_ng(n, view, frame, {"reason": f"[{kind}] {msg}"})

    def run(self):
        self.ng_last = {}
        while not self.stop_evt.is_set():
            worked = False
            snap = self.app.snap
            for n in (1, 2):
                cfg = snap["live"][n]
                slot = self.app.slots[n]
                if not cfg["on"] or not slot.connected or snap["params"] is None:
                    self.hist[n].clear()
                    continue
                seq = slot.seq
                if seq == self.last[n]["seq"] and cfg["view"] == self.last[n]["view"]:
                    continue                                    # 새 프레임 없음
                fr = slot.get()
                if fr is None:
                    continue
                view = cfg["view"]
                if view != self.last[n]["view"]:
                    self.hist[n].clear()                        # 보는 면이 바뀌면 판정 이력 초기화
                try:
                    ref = self.app.get_reference(view)
                    if ref is None:
                        raise LiveInfo(f"{VIEW_KO[view]} ROI 가 설정되지 않았습니다 (탭 2에서 ROI 지정)")
                    res, ov = inspect_frame(ref, fr, **snap["params"])
                    self.hist[n].append(res["verdict"])
                    if res["verdict"] == "NG" and self._plc_window_ok():
                        self._save_ng(n, view, fr, res)
                    h = self.hist[n]
                    stable = None if len(h) < 3 else ("NG" if sum(v == "NG" for v in h) >= self.NG_VOTES else "OK")
                    now = time.time()
                    prev = self.last[n]["t"]
                    out = {"state": "ok", "res": res, "overlay": ov, "view": view, "t": now, "stable": stable, "n": len(h),
                           "fps": (1.0 / (now - prev)) if prev else 0.0}
                    self.last[n]["t"] = now
                except gap.NoCarError as e:
                    self.hist[n].clear()
                    out = {"state": "msg", "kind": "nocar", "msg": str(e), "view": view, "t": time.time()}
                    self._save_err(n, view, fr, "차없음", str(e))
                except LiveInfo as e:
                    self.hist[n].clear()
                    out = {"state": "msg", "kind": "noref", "msg": str(e), "view": view, "t": time.time()}
                except Exception as e:  # noqa: BLE001
                    self.hist[n].clear()
                    out = {"state": "msg", "kind": "other", "msg": f"검사 불가: {e}", "view": view, "t": time.time()}
                    self._save_err(n, view, fr, "검사불가", str(e))
                self.last[n]["seq"], self.last[n]["view"] = seq, view
                self.app.live_res[n] = out
                try:
                    self.app.live_hist.append(na.entry_from_live(n, view, out))     # 원인 분석용 프레임 기록 (12/8)
                except Exception:  # noqa: BLE001
                    pass
                worked = True
            time.sleep(0.01 if worked else 0.05)

    def stop(self):
        self.stop_evt.set()


# ---------------- ROI 지정 창 ----------------
class RoiDialog(tk.Toplevel):
    def __init__(self, parent, view, img, roi, on_save):
        super().__init__(parent)
        self.title(f"ROI 지정 - {VIEW_KO[view]}")
        self.on_save = on_save
        h, w = img.shape[:2]
        self.s = min(1.0, 1000 / w, 650 / h)
        disp = cv2.resize(img, None, fx=self.s, fy=self.s) if self.s < 1 else img
        self.photo = to_photo(disp)
        self.dw, self.dh = disp.shape[1], disp.shape[0]
        ttk.Label(self, text="마우스로 드래그: 이음선과 노란 지그가 들어가게 넉넉히 (노란 차는 지그 아랫선까지)").pack(pady=4)
        self.canvas = tk.Canvas(self, width=self.dw, height=self.dh, cursor="cross")
        self.canvas.pack()
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.sel = None
        self.rect = None
        self.start = (0, 0)
        if roi:
            x, y, rw, rh = roi
            self.sel = (x * self.s, y * self.s, (x + rw) * self.s, (y + rh) * self.s)
            self._draw()
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        bar = ttk.Frame(self)
        bar.pack(pady=6)
        ttk.Button(bar, text="확인", command=self._ok).pack(side="left", padx=6)
        ttk.Button(bar, text="ROI 해제", command=self._clear).pack(side="left", padx=6)
        ttk.Button(bar, text="취소", command=self.destroy).pack(side="left", padx=6)
        self.transient(parent)
        self.grab_set()

    def _press(self, e):
        self.start = (e.x, e.y)
        self.sel = (e.x, e.y, e.x, e.y)
        self._draw()

    def _drag(self, e):
        x = min(max(e.x, 0), self.dw)
        y = min(max(e.y, 0), self.dh)
        self.sel = (*self.start, x, y)
        self._draw()

    def _draw(self):
        if self.rect:
            self.canvas.delete(self.rect)
        x0, y0, x1, y1 = self.sel
        self.rect = self.canvas.create_rectangle(x0, y0, x1, y1, outline="yellow", width=2)

    def _ok(self):
        if not self.sel:
            messagebox.showwarning("ROI", "영역을 드래그해서 지정하세요.", parent=self)
            return
        x0, y0, x1, y1 = self.sel
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        if (x1 - x0) < 20 or (y1 - y0) < 20:
            messagebox.showwarning("ROI", "영역이 너무 작습니다.", parent=self)
            return
        self.on_save([int(x0 / self.s), int(y0 / self.s), int((x1 - x0) / self.s), int((y1 - y0) / self.s)])
        self.destroy()

    def _clear(self):
        self.on_save(None)
        self.destroy()


JIG_COLOR_UI = {"yellow": "노랑", "white": "흰색"}


# ---------------- 메인 앱 ----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("완성차 상/하부 이격 검사 (캘리퍼) + ArUco 위치 보정")
        st = load_settings()
        self.cfg = merge_cfg(st.get("gap"))
        gap.JIG_COLOR = self.cfg["jig_color"]           # 12/14: 지그 색 (실시간/PLC/시험 검사 모두 이 값으로 지그를 찾음)
        auto_done = apply_auto_refs(self.cfg)           # 12/8: 자동 부품 기준 (버전마다 한 번)
        self.last_dir = st.get("last_dir", "")
        self._ardu_cfg = st.get("arduino")              # 탭 4 설정 (host, port, 자동 재접속 ...)

        self.slots = {1: CamSlot(), 2: CamSlot()}
        self.cam_idx = {1: tk.StringVar(value="1"), 2: tk.StringVar(value="2")}
        self.cam_cb, self.cam_live, self.cam_status = {}, {}, {}
        self.photos = {}

        # 탭 2: 면별 시험 이미지 / 출처 / overlay / 결과 / 위젯
        self.imgs = {v: None for v in VIEWS}
        self.srcs = {v: "" for v in VIEWS}
        self.overlays = {v: None for v in VIEWS}
        self.results = {}
        self.w = {}

        self.plc = None                                 # PLC 자동 검사 (plc_auto.PlcAuto)
        self.force_mode = None                          # 12/11 시운전용 강제 판정 'ok'/'ng'/None. 설정에 저장 안 함 (재시작하면 항상 정상 검사)
        self.force_var = tk.StringVar(value="normal")
        self._plc_was_live = False                      # 직전 UI 갱신 때 PLC 가 실시간 검사 중이었는지
        self.plc_ip = tk.StringVar(value=st.get("plc_ip", "192.168.3.40"))
        self.plc_port = tk.StringVar(value=st.get("plc_port", "6000"))
        self.plc_series = tk.StringVar(value=st.get("plc_series", "Q/L/iQ-F"))
        self.plc_settle = tk.StringVar(value=st.get("plc_settle", "0.3"))
        self.plc_code = tk.StringVar(value=st.get("plc_code", "자동"))

        # 실시간 검사
        self.live_on = {n: tk.BooleanVar(value=False) for n in (1, 2)}
        self.live_view = {1: tk.StringVar(value="up"), 2: tk.StringVar(value="left")}
        self.live_ov = {n: tk.BooleanVar(value=False) for n in (1, 2)}
        self.live_verdict, self.live_detail = {}, {}
        self.live_res = {}
        self.live_hist = deque(maxlen=3000)              # 12/8: 실시간 검사 프레임 기록 (원인 분석용, 약 5~10분)
        self.detail_on = {n: tk.BooleanVar(value=False) for n in (1, 2)}      # 실시간 상세 문구 보이기
        self.panel_detail_on = {v: tk.BooleanVar(value=False) for v in VIEWS}
        self.alarm_on = tk.BooleanVar(value=True)       # PLC 1차/2차 NG 원인 알람 자동 표시
        self.live_view_ui = {n: tk.StringVar(value=VIEW_UI[self.live_view[n].get()]) for n in (1, 2)}
        self.analysis = None
        self._plc_prev_step, self._plc_step_t, self._plc_last_seen = None, {}, None
        self.snap = {"params": None, "live": {n: {"on": False, "view": "up"} for n in (1, 2)}}
        self._panel_t = 0.0                             # 실시간 결과를 탭 2 로 옮긴 마지막 시각
        self._panel_last = {}                           # 면 -> 탭 2 에 이미 옮긴 실시간 결과의 시각

        self.build_ui()
        self.worker = LiveWorker(self)
        self.worker.start()
        self.update_live()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        if auto_done:
            self.save_settings()
            self.log("부품 기준 자동 적용 (저장 버튼 안 눌러도 됨): " + ", ".join(auto_done))
        self.log(f"허용치 {self.cfg['tol_mm']:g}mm, NG 최소 측정선 {self.cfg['min_cols']}개, "
                 f"하판 {self.cfg['plate_mm']:g}mm  (설정 파일: {SETTINGS_FILE.name})")
        miss = [VIEW_KO[v] for v in VIEWS if not self.cfg["views"][v].get("roi")]
        if miss:
            self.log("ROI 미설정 면: " + ", ".join(miss) + "  -> 탭 2에서 ROI 지정")

    # ---------- UI 구성 ----------
    def build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        outer_cam, outer_insp = ttk.Frame(nb), ttk.Frame(nb)
        nb.add(outer_cam, text="  1. 카메라 · 촬영  ")
        nb.add(outer_insp, text="  2. ROI · 보정 · 시험 검사  ")
        tab_cam, tab_insp = self.make_scrollable(outer_cam), self.make_scrollable(outer_insp)
        self.build_cam_tab(tab_cam)
        self.build_insp_tab(tab_insp)
        # 탭 3: ArUco 위치 보정 (12/9). 자체 화면 배치·스크롤이 있어 make_scrollable 로 감싸지 않는다
        self.aruco = aru.ArucoTab(nb, busy_cams=self.busy_cam_indices, on_log=lambda m: self.log("[ArUco] " + m))
        nb.add(self.aruco, text="  3. ArUco 위치 보정 (카메라 3)  ")
        # 탭 4: 아두이노 원격 로그 (12/9). 메인 로그창에는 연결 상태·오류 줄만 보냄
        self.ardu = ardt.ArduinoTermTab(nb, cfg=self._ardu_cfg, on_log=lambda m: self.log("[아두이노] " + m))
        nb.add(self.ardu, text="  4. 아두이노 로그  ")
        self.logbox = tk.Text(self.root, height=6, state="disabled")
        self.logbox.pack(fill="x", padx=6, pady=(0, 6))
        self.log("프로그램 시작. 탭 1에서 카메라를 연결하고, 탭 2에서 면별 ROI 를 확인하세요.")

    def make_scrollable(self, outer):
        """outer 안에 세로(오른쪽)/가로(아래) 스크롤바가 달린 영역을 만들고 내용을 넣을 프레임을 반환."""
        canvas = tk.Canvas(outer, highlightthickness=0)
        vbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        hbar = ttk.Scrollbar(outer, orient="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        vbar.pack(side="right", fill="y")
        hbar.pack(side="bottom", fill="x")
        canvas.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        def wheel(e):
            if e.state & 0x1:                       # Shift + 휠 = 가로 이동
                canvas.xview_scroll(-1 if e.delta > 0 else 1, "units")
            else:
                canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")
        outer.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", wheel))
        outer.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
        return inner

    def build_cam_tab(self, tab):
        top = ttk.Frame(tab)
        top.pack(fill="x", pady=6)
        ttk.Button(top, text="카메라 검색", command=self.scan_cameras).pack(side="left", padx=6)
        ttk.Button(top, text="두 카메라 동시 촬영", command=self.capture_both).pack(side="left", padx=6)
        ttk.Label(top, text="카메라는 최대 2대. 실시간 검사는 탭 2에서 지정한 면별 ROI/보정값으로 이격을 측정합니다.",
                  foreground="#555").pack(side="left", padx=10)
        pf = ttk.LabelFrame(tab, text="PLC 자동 검사 (MC 프로토콜)")
        pf.pack(fill="x", padx=8, pady=(0, 4))
        r1 = ttk.Frame(pf)
        r1.pack(fill="x", pady=2)
        for txt, var, w in (("IP", self.plc_ip, 15), ("포트", self.plc_port, 6)):
            ttk.Label(r1, text=txt).pack(side="left", padx=(8, 2))
            ttk.Entry(r1, width=w, textvariable=var).pack(side="left")
        ttk.Label(r1, text="시리즈").pack(side="left", padx=(8, 2))
        ttk.Combobox(r1, width=9, state="readonly", values=("Q/L/iQ-F", "iQ-R"), textvariable=self.plc_series).pack(side="left")
        ttk.Label(r1, text="통신 코드").pack(side="left", padx=(8, 2))
        ttk.Combobox(r1, width=7, state="readonly", values=("자동", "바이너리", "ASCII"), textvariable=self.plc_code).pack(side="left")
        ttk.Label(r1, text="안정화 대기(초)").pack(side="left", padx=(8, 2))
        ttk.Entry(r1, width=5, textvariable=self.plc_settle).pack(side="left")
        self.plc_btn = ttk.Button(r1, text="PLC 자동 검사 시작", command=self.toggle_plc)
        self.plc_btn.pack(side="left", padx=12)
        self.plc_state = ttk.Label(r1, text="중지됨", font=("Arial", 10, "bold"))
        self.plc_state.pack(side="left", padx=4)
        plc_help = ttk.Label(pf, foreground="#555", justify="left",
                  text="D50=K30 1차 검사(프론트,좌): M1100 검사 중 -> M1101 완료 / D50=K40 + M405(실린더 180도 센서) ON 2차 검사(백,우): M1102 검사 중 -> M1103 완료\n"
                       f"결과: M1104 양품 / M1105 불량 / M1110 에러(원인 M1111 차 없음 / M1112 {plc_auto.ERR_TEXT['err_noref']} / M1113 시간 초과 / M1114 기타)\n"
                       "PC는 D50/M405를 읽기만 함. 검사 조건이 맞은 시점부터 10초 동안 검사(화면은 D50이 바뀔 때까지 유지). PLC가 D50을 K50(양품)/K60(불량)/K70(에러)로 바꾸면 초기 단계로. 완료·결과 비트는 2.2초 유지")
        r2 = ttk.Frame(pf)                              # 12/11: 시운전용 판정 모드 (재시작하면 항상 '정상 검사')
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="판정 모드(시운전)").pack(side="left", padx=(8, 4))
        for txt, val in (("정상 검사", "normal"), ("강제 양품", "ok"), ("강제 불량", "ng")):
            ttk.Radiobutton(r2, text=txt, value=val, variable=self.force_var, command=self._set_force).pack(side="left", padx=4)
        self.force_warn = tk.Label(pf, text="", bg="#d0021b", fg="white", font=("Arial", 12, "bold"))
        self.plc_last = ttk.Frame(pf)                   # 12/14: '마지막 검사' 문구는 PLC 단계 신호 오른쪽으로 옮김 (여기는 위치 기준용 빈 칸)
        self.plc_last.pack(anchor="w", padx=8)
        self._add_help_toggle(r1, plc_help, dict(anchor="w", padx=8, before=self.plc_last))         # 12/8: 신호 설명은 눌렀을 때만
        ttk.Checkbutton(pf, text="1차/2차 검사가 NG·오류로 끝나면 원인 분석 알람 띄우기 (알람 창의 ✕ = 닫기)",
                        variable=self.alarm_on).pack(anchor="w", padx=8, pady=(0, 3))
        row = ttk.Frame(tab)
        row.pack()
        for n in (1, 2):
            f = ttk.LabelFrame(row, text=f"카메라 {n}")
            f.grid(row=0, column=n - 1, padx=8, pady=4)
            lb = tk.Label(f, bg="#222")
            lb.pack(padx=4, pady=4)
            self.cam_live[n] = lb
            self.set_label(lb, ("live", n), fit(None, LW, LH))
            vrow = ttk.Frame(f)                                  # 12/8: 판정 + [원인 분석] [상세 보기]
            vrow.pack(pady=(0, 2))
            vd = tk.Label(vrow, text="실시간 검사 꺼짐", font=("Arial", 14, "bold"), bg="#888", fg="white", width=20)
            vd.pack(side="left")
            self.live_verdict[n] = vd
            ttk.Button(vrow, text="원인 분석", command=lambda n=n: self.analyze_cam(n)).pack(side="left", padx=(6, 2))
            db = ttk.Button(vrow, text="상세 보기 ▼", command=lambda n=n: self.toggle_detail(n))
            db.pack(side="left", padx=2)
            dt = ttk.Label(f, text="", wraplength=460, justify="left")      # 상세 문구: [상세 보기]를 눌렀을 때만 보임
            self.live_detail[n] = dt
            self.live_detail_btn = getattr(self, "live_detail_btn", {})
            self.live_detail_btn[n] = (db, vrow)
            ctl = ttk.Frame(f)
            ctl.pack(pady=3)
            ttk.Label(ctl, text="인덱스").pack(side="left")
            cb = ttk.Combobox(ctl, width=4, textvariable=self.cam_idx[n], values=("0", "1", "2", "3"))
            cb.pack(side="left", padx=(3, 8))
            self.cam_cb[n] = cb
            ttk.Button(ctl, text="연결", command=lambda n=n: self.connect(n)).pack(side="left", padx=2)
            ttk.Button(ctl, text="해제", command=lambda n=n: self.disconnect(n)).pack(side="left", padx=2)
            ttk.Button(ctl, text="촬영 (파일로 저장)", command=lambda n=n: self.capture(n)).pack(side="left", padx=(10, 2))
            ctl2 = ttk.Frame(f)
            ctl2.pack(pady=3)
            ttk.Checkbutton(ctl2, text="실시간 검사", variable=self.live_on[n]).pack(side="left", padx=(0, 8))
            ttk.Label(ctl2, text="검사 면").pack(side="left")
            vcb = ttk.Combobox(ctl2, width=6, state="readonly", values=[VIEW_UI[v] for v in VIEWS], textvariable=self.live_view_ui[n])
            vcb.pack(side="left", padx=(3, 8))
            vcb.bind("<<ComboboxSelected>>", lambda e, n=n: self.live_view[n].set(VIEW_FROM_UI.get(self.live_view_ui[n].get(), "up")))
            ttk.Checkbutton(ctl2, text="overlay 보기", variable=self.live_ov[n]).pack(side="left")
            st = ttk.Label(f, text="연결 안 됨")
            st.pack(pady=(0, 4))
            self.cam_status[n] = st
        lf = ttk.LabelFrame(row, text="PLC 단계 신호 (D50)")
        lf.grid(row=0, column=2, padx=12, pady=4, sticky="n")
        self.lamps = {}
        self.step_res = {}                              # 12/14: 단계별 마지막 검사 결과 (램프 오른쪽)
        for k, (title, sub) in {1: ("1차 검사 (D50=K30)", "카메라1=프론트 / 카메라2=좌"),
                                2: ("2차 검사 (D50=K40 & M405)", "카메라1=백 / 카메라2=우")}.items():
            srow = ttk.Frame(lf)
            srow.pack(padx=(16, 10), pady=14, anchor="w")
            box = ttk.Frame(srow)
            box.pack(side="left")
            rf = ttk.Frame(srow)
            rf.pack(side="left", padx=(14, 0), anchor="n", pady=(10, 0))
            ttk.Label(rf, text=f"마지막 {k}차 결과", foreground="#555").pack(anchor="w")
            rv = tk.Label(rf, text="-", font=("Arial", 14, "bold"), bg="#888", fg="white", width=16)
            rv.pack(anchor="w", pady=(2, 2))
            rd = ttk.Label(rf, text="", foreground="#245", wraplength=230, justify="left")
            rd.pack(anchor="w")
            self.step_res[k] = (rv, rd)
            cv = tk.Canvas(box, width=96, height=96, highlightthickness=0)
            oval = cv.create_oval(6, 6, 90, 90, fill="#777", outline="#444", width=3)
            cv.pack()
            ttk.Label(box, text=title, font=("Arial", 11, "bold")).pack(pady=(6, 0))
            ttk.Label(box, text=sub, foreground="#555").pack()
            state = ttk.Label(box, text="OFF", font=("Arial", 11, "bold"))
            state.pack()
            self.lamps[k] = (cv, oval, state)

    def build_insp_tab(self, tab):
        self.tol = tk.DoubleVar(value=self.cfg["tol_mm"])
        self.min_cols = tk.IntVar(value=self.cfg["min_cols"])
        self.plate = tk.DoubleVar(value=self.cfg["plate_mm"])
        self.ppm = {v: tk.StringVar(value=f"{self.cfg['views'][v]['ppm']:g}") for v in VIEWS}
        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(6, 2))
        for txt, var, w in (("이격 허용치(mm)", self.tol, 6), ("NG 최소 측정선 수", self.min_cols, 4), ("하판 두께(mm)", self.plate, 5)):
            ttk.Label(bar, text=txt).pack(side="left", padx=(10, 2))
            ttk.Entry(bar, width=w, textvariable=var).pack(side="left")
        ttk.Label(bar, text="지그 색").pack(side="left", padx=(10, 2))
        self.jig_color_ui = tk.StringVar(value=JIG_COLOR_UI[self.cfg["jig_color"]])
        jcb = ttk.Combobox(bar, width=5, state="readonly", values=tuple(JIG_COLOR_UI.values()), textvariable=self.jig_color_ui)
        jcb.pack(side="left")
        jcb.bind("<<ComboboxSelected>>", lambda e: self.set_jig_color())
        ttk.Button(bar, text="설정 저장", command=self.on_save).pack(side="left", padx=(16, 4))
        ttk.Button(bar, text="1차 검사 (카메라1→프론트, 카메라2→좌)", command=lambda: self.run_step(1)).pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="2차 검사 (카메라1→백, 카메라2→우)", command=lambda: self.run_step(2)).pack(side="left", padx=4)
        ttk.Button(bar, text="전체 검사", command=self.run_all).pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="결과 저장", command=self.save_results).pack(side="left", padx=4)
        self.final = tk.Label(bar, text="최종: -", font=("Arial", 16, "bold"), bg="#888", fg="white", width=14)
        self.final.pack(side="right", padx=8)
        help_lb = ttk.Label(tab, foreground="#555", justify="left",
                  text="판정: 측정선마다 상/하판 사이 '뚫린 틈'을 재서, 허용치 이상인 측정선이 'NG 최소 측정선 수' 이상이면 NG.\n"
                       "[1차 검사]/[2차 검사]: 카메라1·2 화면을 1차=프론트·좌, 2차=백·우 칸에 넣고 검사.  PLC/실시간 검사 결과도 같은 칸에 자동 표시.\n"
                       "ROI: 이음선과 노란 지그 윗부분이 들어가게 넉넉히 (지그 위 차체가 충분히 보이게).   "
                       "보정: 틈 두께를 아는 사진(예: 자석 2개 = 5.0mm)으로 px/mm 를 맞춤. 카메라를 옮기면 다시 보정.\n"
                       "추가 판정(12/7): 상판 들뜸·기울기(자홍 점/선) + 지그 기준 기울기(주황 선 = 지그 아랫선). "
                       "지그 기준 기울기는 면마다 정상품을 올리고 [정상 기울기 저장]을 한 번 눌러야 판정에 쓰임.\n"
                       "부품 검사(12/7): 프론트=보닛 높이·폭, 백=트렁크 높이·폭, 좌/우=보닛 길이 + 차문 높이·폭을 캘리퍼로 재서 정상 기준과 비교. "
                       "면마다 정상품으로 [... 기준 저장]을 한 번 눌러야 판정에 쓰임 (초록/하늘 = 정상, 빨강 = 허용치 초과).\n"
                       "overlay: 빨강 = 허용치 이상 틈 / 주황 = 허용치 미만 틈 / 초록 = 틈 없음 / 회색 = 제외(바퀴·차 밖·모서리)   |   이미지 클릭 = 확대"
                  )
        grid = ttk.Frame(tab)
        self._add_help_toggle(bar, help_lb, dict(anchor="w", padx=10, pady=(0, 4), before=grid))    # 12/8: 설명은 눌렀을 때만
        grid.pack()
        for i, v in enumerate(VIEWS):
            self.build_panel(grid, v, i // 2, i % 2)

    def build_panel(self, parent, view, r, c):
        kind = "측면" if VIEW_KIND[view] == "side" else "앞·뒤면"
        f = ttk.LabelFrame(parent, text=f"{VIEW_KO[view]}  -  카메라 {VIEW_CAM[view]} / {kind}")
        f.grid(row=r, column=c, padx=6, pady=4, sticky="nsew")
        img = tk.Label(f, bg="#222")
        img.pack(padx=3, pady=3)
        img.bind("<Button-1>", lambda e, v=view: self.show_big(v))
        vrow = ttk.Frame(f)                                      # 12/8: 판정 + [원인 분석] [상세 보기]
        vrow.pack(pady=2)
        verdict = tk.Label(vrow, text="-", font=("Arial", 16, "bold"), width=10, bg="#888", fg="white")
        verdict.pack(side="left")
        ttk.Button(vrow, text="원인 분석", command=lambda v=view: self.analyze_panel(v)).pack(side="left", padx=(8, 2))
        dbtn = ttk.Button(vrow, text="상세 보기 ▼", command=lambda v=view: self.toggle_panel_detail(v))
        dbtn.pack(side="left", padx=2)
        detail = ttk.Label(f, text="", justify="left", wraplength=PW)      # [상세 보기]를 눌렀을 때만 보임
        b1 = ttk.Frame(f)
        b1.pack(pady=2)
        ttk.Button(b1, text=f"카메라 {VIEW_CAM[view]} 화면 가져오기", command=lambda v=view: self.grab(v)).pack(side="left", padx=2)
        ttk.Button(b1, text="사진 불러오기", command=lambda v=view: self.load_photo(v)).pack(side="left", padx=2)
        ttk.Button(b1, text="ROI 지정", command=lambda v=view: self.set_roi(v)).pack(side="left", padx=2)
        ttk.Button(b1, text="검사", command=lambda v=view: self.run_view(v)).pack(side="left", padx=2)
        b2 = ttk.Frame(f)
        b2.pack(pady=(0, 4))
        ttk.Label(b2, text="px/mm").pack(side="left")
        ttk.Entry(b2, width=6, textvariable=self.ppm[view]).pack(side="left", padx=(3, 6))
        ttk.Button(b2, text="보정 (틈 두께 아는 사진)", command=lambda v=view: self.calibrate(v)).pack(side="left", padx=2)
        ttk.Button(b2, text="정상 기울기 저장", command=lambda v=view: self.save_tilt_ref(v)).pack(side="left", padx=2)
        pnames = [parts.PARTS[pn]["name"] for pn in parts.parts_for_view(view)]
        if pnames:                                          # 상=보닛, 하=트렁크, 좌/우=보닛·차문
            ttk.Button(b2, text="·".join(pnames) + " 기준 저장",
                       command=lambda v=view: self.save_part_ref(v)).pack(side="left", padx=2)
        roi_lb = ttk.Label(b2, text="", foreground="#555")
        roi_lb.pack(side="left", padx=8)
        self.w[view] = {"img": img, "verdict": verdict, "detail": detail, "roi": roi_lb, "dbtn": dbtn, "vrow": vrow}
        self.refresh_panel(view)

    # ---------- 공통 ----------
    def set_label(self, label, key, bgr):
        self.photos[key] = to_photo(bgr)      # 참조 유지 (GC 방지)
        label.configure(image=self.photos[key])

    def log(self, msg):
        self.logbox.configure(state="normal")
        self.logbox.insert("end", f"{time.strftime('%H:%M:%S')}  {msg}\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    def set_jig_color(self):
        """12/14: 지그 색 선택 -> 바로 적용 + 저장. 바꾼 뒤에는 면마다 정상품으로 [정상 기울기 저장] 을 다시 해야 한다."""
        col = {u: k for k, u in JIG_COLOR_UI.items()}.get(self.jig_color_ui.get(), "yellow")
        if col == self.cfg.get("jig_color"):
            return
        self.cfg["jig_color"] = col
        gap.JIG_COLOR = col
        self.save_settings()
        self.log(f"지그 색 -> {JIG_COLOR_UI[col]} (저장됨). 정상품을 올리고 면마다 [정상 기울기 저장] 을 다시 하세요.")

    def try_params(self):
        """판정 기준값 dict (inspect_frame 인자). 잘못된 값이면 None (대화상자 없음)."""
        try:
            t, c = float(self.tol.get()), int(self.min_cols.get())
        except (tk.TclError, ValueError, AttributeError):
            return None
        if t <= 0 or c < 1:
            return None
        return {"tol_mm": t, "min_cols": c}

    def params(self):
        p = self.try_params()
        if p is None:
            messagebox.showerror("기준값", "이격 허용치(0보다 큰 숫자)와 NG 최소 측정선 수(1 이상 정수)를 확인하세요.")
            raise ValueError("invalid params")
        return p

    def save_settings(self):
        p = self.try_params()
        if p:
            self.cfg["tol_mm"], self.cfg["min_cols"] = p["tol_mm"], p["min_cols"]
        try:
            pm = float(self.plate.get())
            if pm > 0:
                self.cfg["plate_mm"] = pm
        except (tk.TclError, ValueError, AttributeError):
            pass
        data = {"last_dir": self.last_dir, "gap": self.cfg,
                "plc_ip": self.plc_ip.get(), "plc_port": self.plc_port.get(), "plc_series": self.plc_series.get(),
                "plc_settle": self.plc_settle.get(), "plc_code": self.plc_code.get()}
        ardu = getattr(self, "ardu", None)
        data["arduino"] = ardu.get_settings() if ardu is not None else (self._ardu_cfg or {})
        try:
            # ensure_ascii: 한글을 \\uXXXX 로 저장 -> 어느 PC/인코딩에서 읽어도 깨지지 않음
            SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
        except OSError as e:
            self.log(f"설정 저장 실패: {e}")

    def get_reference(self, view):
        """면별 측정 설정. ROI 가 없으면 None (plc_auto 는 이것을 M1112 로 보낸다)."""
        v = self.cfg["views"].get(view) or {}
        roi = v.get("roi")
        if not roi:
            return None
        return SimpleNamespace(view=view, kind=VIEW_KIND[view], roi=list(roi),
                               ppm=float(v.get("ppm") or gap.PPM_HINT[VIEW_KIND[view]]),
                               plate_mm=float(self.cfg["plate_mm"]),
                               tilt_ref=v.get("tilt_ref"),
                               part_cfg=part_settings(self.cfg),
                               part_refs={pn: r[view] for pn, r in ((self.cfg.get("parts") or {}).get("refs") or {}).items()
                                          if isinstance(r, dict) and view in r},
                               all_part_refs=(self.cfg.get("parts") or {}).get("refs") or {})   # 12/14: 차 방향 확인용 (반대 면 기준)

    # ---------- 카메라 / PLC (탭 1) ----------
    def busy_cam_indices(self):
        """탭 1(카메라 1, 2)이 열고 있는 USB 인덱스. 탭 3(ArUco)이 같은 카메라를 열지 않게 넘겨준다."""
        return {s.index for s in self.slots.values() if s.connected and s.index is not None}

    def aruco_cam_index(self):
        """탭 3(ArUco)이 열고 있는 USB 인덱스 (없으면 None)."""
        a = getattr(self, "aruco", None)
        return a.cam_index_in_use() if a is not None else None

    def scan_cameras(self):
        self.log("카메라 검색 중...")
        self.root.update_idletasks()
        busy = {s.index for s in self.slots.values() if s.index is not None}
        aru_idx = self.aruco_cam_index()               # ArUco 카메라는 열어 보지도 않고 목록에서도 뺀다
        found = []
        for i in range(MAX_SCAN):
            if i == aru_idx:
                continue
            if i in busy:
                found.append(i)
                continue
            cap = open_capture(i)
            if cap.isOpened():
                found.append(i)
            cap.release()
        vals = tuple(str(i) for i in found) or ("0", "1")
        for n in (1, 2):
            self.cam_cb[n].configure(values=vals)
        if not busy and found:
            self.cam_idx[1].set(str(found[0]))
            if len(found) > 1:
                self.cam_idx[2].set(str(found[1]))
        self.log(f"사용 가능한 카메라 인덱스: {found if found else '없음'}"
                 + (f"  (ArUco 탭 3 사용 중: {aru_idx}번 제외)" if aru_idx is not None else ""))

    def connect(self, n):
        try:
            idx = int(str(self.cam_idx[n].get()).strip())
        except ValueError:
            messagebox.showwarning("카메라", "인덱스는 숫자(0, 1, 2 ...)로 입력하세요.")
            return
        other = self.slots[2 if n == 1 else 1]
        if other.connected and other.index == idx:
            messagebox.showwarning("카메라", f"인덱스 {idx}번 카메라는 이미 다른 화면에 연결되어 있습니다.")
            return
        if idx == self.aruco_cam_index():
            messagebox.showwarning("카메라", f"인덱스 {idx}번 카메라는 탭 3(ArUco 위치 보정)에서 쓰고 있습니다.")
            return
        self.slots[n].stop()
        if self.slots[n].start(idx):
            self.cam_status[n].configure(text=f"연결됨 (인덱스 {idx})")
            self.log(f"카메라 {n}: 인덱스 {idx} 연결됨")
        else:
            self.cam_status[n].configure(text="연결 실패")
            self.log(f"카메라 {n}: 인덱스 {idx} 연결 실패 (다른 프로그램이 사용 중이거나 없는 인덱스)")
            self.set_label(self.cam_live[n], ("live", n), fit(None, LW, LH))

    def disconnect(self, n):
        self.slots[n].stop()
        self.cam_status[n].configure(text="연결 안 됨")
        self.set_label(self.cam_live[n], ("live", n), fit(None, LW, LH))
        self.log(f"카메라 {n}: 연결 해제")

    def _set_force(self):
        """12/11 시운전: PLC 로 보내는 결과를 강제(양품/불량)하거나 정상 검사로 되돌린다. 설정 파일에는 저장하지 않음."""
        m = self.force_var.get()
        self.force_mode = m if m in ("ok", "ng") else None
        if self.force_mode:
            what = "양품(M1104)" if m == "ok" else "불량(M1105)"
            self.force_warn.configure(text=f"⚠ 시운전 모드: 비전 판정과 상관없이 PLC 에 항상 {what} 을 보냅니다  (끝나면 '정상 검사'로)")
            self.force_warn.pack(fill="x", padx=8, pady=(0, 3), before=self.plc_last)
            self.log(f"[시운전] 판정 모드 -> 강제 {what}")
        else:
            self.force_warn.pack_forget()
            self.log("[시운전] 판정 모드 -> 정상 검사")

    def toggle_plc(self):
        if self.plc is not None and self.plc.running:
            self.plc.stop()
            for n in (1, 2):
                self.live_on[n].set(False)
            self.plc_btn.configure(text="PLC 자동 검사 시작")
            self.log("PLC 자동 검사 중지")
            return
        try:
            port, settle = int(self.plc_port.get()), float(self.plc_settle.get())
        except ValueError:
            messagebox.showerror("PLC", "포트와 안정화 대기 시간은 숫자로 입력하세요.")
            return
        series = "R" if self.plc_series.get() == "iQ-R" else "Q"
        self.plc = plc_auto.PlcAuto(self, self.plc_ip.get().strip(), port, series, settle_s=settle,
                                  mode={"바이너리": "bin", "ASCII": "ascii"}.get(self.plc_code.get(), "auto"))
        self.plc.start()
        for n in (1, 2):                              # 12/10: 시작할 때 1차 면(프론트/좌측)으로 맞추고 실시간 검사 켬
            self.live_view[n].set(plc_auto.STEPS[1]["views"][n])
            self.live_on[n].set(True)
        self.plc_btn.configure(text="PLC 자동 검사 중지")
        self.log(f"PLC 자동 검사 시작: {self.plc_ip.get()}:{port}")

    def update_lamps(self, d50, waiting_cyl=False):
        for k, (cv, oval, state) in self.lamps.items():
            on = d50 is not None and d50 == plc_auto.STEPS[k]["k"]
            wait = on and waiting_cyl and plc_auto.NEEDS_CYL180[k]          # D50 은 맞는데 M405(180도 센서)를 기다리는 중
            cv.itemconfigure(oval, fill="#f5a623" if wait else ("#2ecc40" if on else "#777"))
            state.configure(text=(f"D50=K{d50} / M{plc_auto.M_CYL180} 대기" if wait else f"ON (D50={d50})") if on
                            else ("OFF" if d50 is not None else "-"))

    def plc_idle_text(self):
        """PLC 자동 검사 중 실시간 검사가 꺼져 있을 때 카메라 화면에 보여줄 이유."""
        plc = self.plc
        if plc is None or not plc.running:
            return None
        st = plc.status
        if st.get("d50") is None:
            return "PLC 연결 대기 중"
        if st.get("waiting_cyl"):
            return f"2차: M{plc_auto.M_CYL180}(180도 센서) ON 대기 (D50=K{st['d50']})"
        return f"PLC 대기 중 (D50=K{st['d50']})"

    def update_plc(self):
        plc = self.plc
        running = plc is not None and plc.running
        self.update_lamps(plc.status.get("d50") if running else None, bool(running and plc.status.get("waiting_cyl")))
        if plc is None:
            return
        if running:                                   # PLC 검사 중(live_step)인 동안만 해당 면으로 실시간 검사
            step = plc.live_step
            if step is not None:
                for n in (1, 2):
                    self.live_on[n].set(True)
                    self.live_view[n].set(plc_auto.STEPS[step]["views"][n])
            elif self._plc_was_live:                  # 검사가 막 끝났을 때 (그 외에는 수동 체크를 건드리지 않음)
                # 12/10: 실시간 검사는 끄지 않는다 (화면 계속 확인). 2차(백/우측)가 끝나면 다음 차를 위해
                #        1차 면(프론트/좌측)으로 되돌려 둔다. PLC 에는 검사 창 안의 결과만 쓰이므로 회전 중 값은 안 보낸다.
                if self._plc_was_live == 2:
                    for n in (1, 2):
                        self.live_view[n].set(plc_auto.STEPS[1]["views"][n])
            self._plc_was_live = step if step is not None else False
        while plc.events:
            self.log(plc.events.popleft())
        st = plc.status
        self._track_plc_alarm(plc, running)
        d50 = st.get("d50")
        cyl = st.get("cyl180")
        self.plc_state.configure(text=st["conn"] + (f"  |  D50=K{d50}" if running and d50 is not None else "")
                                 + (f"  |  M{plc_auto.M_CYL180}={'ON' if cyl else 'OFF'}" if running and cyl is not None and d50 == plc_auto.K_STEP2 else "")
                                 + (f"  |  {st['busy']}" if st["busy"] else ""))
        self._show_step_result(st.get("last", "-"))

    def _show_step_result(self, last):
        """12/14: plc.status['last'] 가 바뀌면 그 단계(1차/2차) 칸을 바로 갱신. 새 1차가 끝나면 2차 칸은 '대기'로."""
        if last == getattr(self, "_step_res_seen", None):
            return
        self._step_res_seen = last
        if last[:2] not in ("1차", "2차"):
            return
        k = int(last[0])
        m = re.match(r"(.*?)\s{2}(\d{2}:\d{2}:\d{2})\s{2}(.*)", last[3:], re.S)   # '{label}  {HH:MM:SS}  {text}'
        label, hms, text = (m.group(1).strip(), m.group(2), m.group(3).strip()) if m else (last[3:].strip(), "", "")
        if label.startswith("오류"):
            big, bg = "오류", "#f5a623"
        elif k == 1:
            big, bg = ("OK", "#2ecc40") if label.startswith("OK") else ("NG", "#d0021b")
        else:
            big, bg = ("최종 양품", "#2ecc40") if "양품" in label else ("최종 불량", "#d0021b")
        if "[강제 " in text:
            big += " (강제)"
        detail = label if big.startswith("오류") else (label[label.rfind("("):] if k == 2 and "(" in label else "")
        rv, rd = self.step_res[k]
        rv.configure(text=f"{big}  {hms}", bg=bg)
        rd.configure(text="\n".join(x for x in (detail, text) if x))
        if k == 1:                                      # 새 사이클 시작: 이전 2차 결과는 지움
            rv2, rd2 = self.step_res[2]
            rv2.configure(text="2차 대기", bg="#888")
            rd2.configure(text="")

    # ---------- NG 원인 분석 (12/8) ----------
    def _track_plc_alarm(self, plc, running):
        """PLC 1차/2차 검사가 끝나면(상태 '마지막 검사' 문구가 바뀌면) NG·오류일 때 원인 분석 알람을 띄운다.
        PLC 통신/단계 흐름은 건드리지 않고, plc.status 와 live_step 을 읽기만 한다."""
        step = plc.live_step if running else None
        if step is not None and step != self._plc_prev_step:
            self._plc_step_t[step] = time.time()          # 이 단계 실시간 검사 시작 시각
        self._plc_prev_step = step
        last = plc.status.get("last", "-")
        if self._plc_last_seen is None:                   # 시작 직후 이미 있던 문구로는 알람 안 띄움
            self._plc_last_seen = last
            return
        if last == self._plc_last_seen:
            return
        self._plc_last_seen = last
        if last[:2] not in ("1차", "2차"):
            return
        s = int(last[0])
        is_err = "오류" in last
        if s == 1:
            ng = last.startswith("1차 NG")
        else:
            ng = "불량" in last
        if not (ng or is_err) or not self.alarm_on.get() or "[강제 " in last:   # 12/11: 시운전 강제 모드 결과로는 알람 안 띄움
            return
        views = plc_auto.STEPS[s]["views"]
        t0 = self._plc_step_t.get(s, time.time() - plc_auto.INSPECT_S - 2)
        hist = self._hist_snapshot()
        ebv = {v: [e for e in hist if e["cam"] == n and e["view"] == v and e["t"] >= t0] for n, v in views.items()}
        note = "PLC: " + last
        if s == 2 and ng and "2차 ok" in last:
            note += "\n※ 2차(백·우측)는 정상인데 1차 결과가 NG 라서 최종 불량입니다. 1차 원인은 1차 알람/로그를 보세요."
        title = f"{s}차 검사 {'오류' if is_err else 'NG'} 원인 분석  {time.strftime('%H:%M:%S')}"
        self._show_analysis(na.build_tree(ebv, title, note), alarm=True)
        self.log(f"[알람] {title}")

    def _hist_snapshot(self):
        """검사 스레드가 기록을 추가하는 중에 읽으면 deque 오류가 날 수 있어 몇 번 다시 시도한다."""
        for _ in range(5):
            try:
                return list(self.live_hist)
            except RuntimeError:
                time.sleep(0.005)
        return []

    def _show_analysis(self, tree, alarm=False):
        if self.analysis is None:
            self.analysis = na.AnalysisWindow(self.root)
        self.analysis.show(tree, alarm=alarm)

    def _recent(self, view, cam=None, sec=10.0):
        now = time.time()
        return [e for e in self._hist_snapshot()
                if e["view"] == view and (cam is None or e["cam"] == cam) and now - e["t"] <= sec]

    def analyze_cam(self, n):
        """탭 1 [원인 분석]: 이 카메라가 지금 보는 면의 최근 10초 실시간 검사 기록으로 분석."""
        view = self.live_view[n].get()
        ents = self._recent(view, n)
        if not ents:
            r = self.results.get(view)
            if r is None:
                messagebox.showinfo("원인 분석", f"카메라 {n} ({VIEW_UI[view]}) 최근 검사 기록이 없습니다. 실시간 검사를 켜 주세요.")
                return
            ents = [self._entry_from_result(view, r)]
        self._show_analysis(na.build_tree({view: ents}, f"카메라 {n} · {VIEW_UI[view]} 원인 분석 (최근 10초)",
                                          "판정: 최근 5프레임 중 3번 이상 NG 면 NG"))

    def analyze_panel(self, view):
        """탭 2 [원인 분석]: 실시간 결과가 들어온 칸이면 최근 10초 기록, 직접 검사한 칸이면 그 한 장으로 분석."""
        r = self.results.get(view)
        live = (self.srcs[view] or "").startswith("실시간")
        ents = self._recent(view) if live else []
        if not ents:
            if r is None:
                messagebox.showinfo("원인 분석", f"{VIEW_KO[view]} 검사 결과가 없습니다.")
                return
            ents = [self._entry_from_result(view, r)]
        how = "최근 10초 실시간 기록" if len(ents) > 1 else "이 사진 한 장"
        self._show_analysis(na.build_tree({view: ents}, f"{VIEW_UI[view]} 원인 분석 ({how})", f"이미지: {self.srcs[view] or '-'}"))

    @staticmethod
    def _entry_from_result(view, r):
        e = {"t": time.time(), "cam": VIEW_CAM.get(view), "view": view}
        if r.get("verdict") in ("OK", "NG"):
            e["res"] = na.slim(r)
            e["stable"] = r["verdict"]
        else:
            e["msg"] = r.get("reason", "")
            e["kind"] = "nocar" if r.get("verdict") == "NOCAR" else "other"
        return e

    def _add_help_toggle(self, parent, label, pack_kw):
        """[설명 보기 ▼] 버튼: 누르면 label 을 보이고, 다시 누르면 숨긴다."""
        state = {"on": False}
        btn = ttk.Button(parent, text="설명 보기 ▼")

        def flip():
            state["on"] = not state["on"]
            if state["on"]:
                label.pack(**pack_kw)
            else:
                label.pack_forget()
            btn.configure(text="설명 숨기기 ▲" if state["on"] else "설명 보기 ▼")
        btn.configure(command=flip)
        btn.pack(side="left", padx=6)

    def toggle_detail(self, n):
        on = not self.detail_on[n].get()
        self.detail_on[n].set(on)
        btn, vrow = self.live_detail_btn[n]
        if on:
            self.live_detail[n].pack(anchor="w", padx=4, after=vrow)
        else:
            self.live_detail[n].pack_forget()
        btn.configure(text="상세 숨기기 ▲" if on else "상세 보기 ▼")

    def toggle_panel_detail(self, view):
        on = not self.panel_detail_on[view].get()
        self.panel_detail_on[view].set(on)
        w = self.w[view]
        if on:
            w["detail"].pack(anchor="w", padx=4, after=w["vrow"])
        else:
            w["detail"].pack_forget()
        w["dbtn"].configure(text="상세 숨기기 ▲" if on else "상세 보기 ▼")

    def update_live(self):
        """50ms 마다 화면 갱신. 한 번 예외가 나도 루프가 멈추지 않게 항상 다음 갱신을 예약한다."""
        try:
            self._update_live_body()
        except Exception as e:  # noqa: BLE001
            msg = f"화면 갱신 오류: {type(e).__name__}: {e}"
            if msg != getattr(self, "_last_ui_err", None):          # 같은 오류는 로그에 한 번만
                self._last_ui_err = msg
                try:
                    self.log(msg)
                except Exception:  # noqa: BLE001
                    pass
        self.root.after(50, self.update_live)

    def _update_live_body(self):
        # UI 스레드에서만 tk 변수를 읽어 일반 dict로 복사 -> 실시간 검사 스레드가 이것만 사용
        self.update_plc()                              # PLC 자동 검사 중이면 live_on/live_view 를 요청 비트에 맞춤
        self.snap = {"params": self.try_params(),
                     "live": {n: {"on": bool(self.live_on[n].get()), "view": self.live_view[n].get()} for n in (1, 2)}}
        for n in (1, 2):                               # PLC 가 검사 면을 바꾸면 선택 상자 표시도 맞춘다
            ui = VIEW_UI.get(self.live_view[n].get(), "")
            if self.live_view_ui[n].get() != ui:
                self.live_view_ui[n].set(ui)
        for n, slot in self.slots.items():
            fr = slot.get() if slot.connected else None
            cfg = self.snap["live"][n]
            vtext, vbg, dtext, color, dcolor = self.plc_idle_text() or "실시간 검사 꺼짐", "#888", "", None, "black"
            img = fr
            if cfg["on"]:
                r = self.live_res.get(n)
                if fr is None:
                    vtext, dtext = "카메라 연결 필요", "카메라를 연결하면 실시간 검사가 시작됩니다."
                elif r is None or r.get("view") != cfg["view"] or time.time() - r["t"] > 3:
                    vtext, vbg, color = "측정 중...", "#c80", (0, 150, 230)
                elif r["state"] == "msg":
                    vtext, vbg, dtext, color = ("차 없음" if r.get("kind") == "nocar" else "검사 불가"), "#c80", r["msg"], (0, 150, 230)
                else:
                    res, st = r["res"], r["stable"]
                    if st is None:
                        vtext, vbg, color = "측정 중...", "#c80", (0, 150, 230)
                    else:
                        vtext, vbg = st, ("#2e9e4f" if st == "OK" else "#d93636")
                        color = (0, 160, 0) if st == "OK" else (0, 0, 220)
                    dtext = (f"{VIEW_KO[r['view']]}  순간 판정 {res['verdict']}  |  기준 초과 {res['n_over']}/{res['n_valid']}개"
                             f"  최대 이격 {res['gap_max_mm']:g}mm (허용 {res['limit_mm']:g}mm)"
                             + (f"  |  상판 들뜸 {res['lift_mm']:g}mm 기울기 {res['tilt_mm']:g}mm" if res.get("lift_measured") else "")
                             + (f"  |  지그 기준 기울기 {res['jig_tilt_mm']:g}mm" if "jig_tilt_mm" in res else "")
                             + (f"  |  위치보정 {res['align']['dx']:+.0f},{res['align']['dy']:+.0f}px" if (res.get("align") or {}).get("applied")
                                else (f"  |  위치보정 안 함(상관 {res['align']['resp']:.2f})" if res.get("align") and res["align"]["resp"] < ALIGN_MIN_NCC
                                      else ("  |  위치기준 없음" if not res.get("align") else "")))
                             + f"  |  {r['fps']:.1f}회/초")
                    if res["verdict"] == "NG":
                        dtext += "\nNG 원인: " + " / ".join(gap.short_reasons(res))
                        dcolor = "#c00000"
                    if self.live_ov[n].get():
                        img = r["overlay"]
            end = self.plc.status.get("window_end") if (self.plc is not None and self.plc.running) else None
            if cfg["on"] and end and end > time.time():              # PLC 검사 시간(기본 10초) 남은 시간
                dtext = f"PLC 검사 중 - 남은 {end - time.time():.0f}초\n" + dtext
            if img is not None:
                canvas = fit(img, LW, LH)
                if color is not None:
                    cv2.rectangle(canvas, (0, 0), (LW - 1, LH - 1), color, 6)
                    if vtext in ("OK", "NG"):
                        cv2.putText(canvas, vtext, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 5)
                self.set_label(self.cam_live[n], ("live", n), canvas)
            self.live_verdict[n].configure(text=vtext, bg=vbg)
            self.live_detail[n].configure(text=dtext, foreground=dcolor)
        self.live_to_panels()

    def ask_save_path(self, default_name):
        p = filedialog.asksaveasfilename(title="촬영 이미지 저장 - 파일명 입력",
                                         initialdir=self.last_dir or str(APP_DIR),
                                         initialfile=default_name, defaultextension=".jpg", filetypes=SAVE_TYPES)
        if not p:
            return None
        path = Path(p)
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            path = path.with_suffix(".jpg")
        self.last_dir = str(path.parent)
        return path

    def capture(self, n):
        fr = self.slots[n].get()
        if fr is None:
            messagebox.showwarning("촬영", f"카메라 {n}이(가) 연결되지 않았거나 영상이 아직 들어오지 않았습니다.")
            return
        path = self.ask_save_path(f"cam{n}_{time.strftime('%Y%m%d_%H%M%S')}.jpg")
        if path is None:
            return
        try:
            gap.write_image(path, fr)
        except (OSError, IOError) as e:
            messagebox.showerror("저장 실패", str(e))
            return
        self.log(f"카메라 {n} 촬영 저장: {path}")

    def capture_both(self):
        frames = {n: s.get() for n, s in self.slots.items() if s.connected}
        frames = {n: f for n, f in frames.items() if f is not None}
        if not frames:
            messagebox.showwarning("촬영", "영상이 들어오는 카메라가 없습니다.")
            return
        path = self.ask_save_path(f"capture_{time.strftime('%Y%m%d_%H%M%S')}.jpg")
        if path is None:
            return
        for n, fr in frames.items():
            out = path.with_name(f"{path.stem}_cam{n}{path.suffix}")
            try:
                gap.write_image(out, fr)
                self.log(f"카메라 {n} 촬영 저장: {out}")
            except (OSError, IOError) as e:
                messagebox.showerror("저장 실패", str(e))

    # ---------- 탭 2: 면별 ROI / 보정 / 시험 검사 ----------
    def apply_ppm(self, view):
        try:
            p = float(self.ppm[view].get())
        except ValueError:
            p = 0
        if p <= 0:
            messagebox.showerror("px/mm", f"{VIEW_KO[view]} px/mm 에 0보다 큰 숫자를 입력하세요.")
            return False
        self.cfg["views"][view]["ppm"] = p
        return True

    def on_save(self):
        """[설정 저장] 버튼: 입력값 확인 -> 파일 저장."""
        if self.try_params() is None:
            messagebox.showerror("설정", "이격 허용치(0보다 큰 숫자)와 NG 최소 측정선 수(1 이상 정수)를 확인하세요.")
            return
        if not all(self.apply_ppm(v) for v in VIEWS):
            return
        self.save_settings()
        self.log(f"설정 저장: 허용치 {self.cfg['tol_mm']:g}mm, NG 최소 {self.cfg['min_cols']}개, 하판 {self.cfg['plate_mm']:g}mm, "
                 + ", ".join(f"{v} {self.cfg['views'][v]['ppm']:g}px/mm" for v in VIEWS))

    def set_image(self, view, img, src):
        self.imgs[view], self.srcs[view] = img, src
        self.overlays[view] = None
        self.results.pop(view, None)
        self.refresh_panel(view)

    def grab(self, view):
        n = VIEW_CAM[view]
        fr = self.slots[n].get()
        if fr is None:
            messagebox.showwarning("카메라", f"카메라 {n} 가 연결되지 않았거나 영상이 아직 없습니다 (탭 1에서 연결).")
            return
        self.set_image(view, fr, f"카메라 {n} {time.strftime('%H:%M:%S')}")
        self.log(f"[{VIEW_UI[view]}] 카메라 {n} 화면 가져옴")

    def load_photo(self, view):
        path = filedialog.askopenfilename(title=f"{VIEW_KO[view]} 사진 선택", initialdir=self.last_dir or str(APP_DIR),
                                          filetypes=IMG_TYPES)
        if not path:
            return
        try:
            img = gap.read_image(path)
        except FileNotFoundError as e:
            messagebox.showerror("불러오기 실패", str(e))
            return
        self.last_dir = str(Path(path).parent)
        self.set_image(view, img, Path(path).name)
        self.log(f"[{VIEW_UI[view]}] 사진 불러옴: {path}")

    def set_roi(self, view):
        img = self.imgs[view]
        if img is None:
            messagebox.showwarning("ROI", "먼저 카메라 화면을 가져오거나 사진을 불러오세요.")
            return

        def save(roi):
            self.cfg["views"][view]["roi"] = [int(t) for t in roi] if roi else None
            self.save_settings()
            self.log(f"[{VIEW_UI[view]}] ROI = {self.cfg['views'][view]['roi']}")
            # 12/11: ROI 는 지금 화면 좌표로 잡으므로 카메라 위치 기준 사진도 지금 화면으로 갱신
            #        (안 하면 예전 기준 사진과 비교해 '카메라 위치 확인'(60px 초과)으로 측정이 막힘)
            if roi and self._is_cam_src(view):
                save_align_ref(view, img)
                self.log(f"[{VIEW_UI[view]}] 카메라 위치 기준 사진도 지금 화면으로 갱신")
            self.overlays[view] = None
            self.results.pop(view, None)
            self.refresh_panel(view)

        RoiDialog(self.root, view, img, self.cfg["views"][view].get("roi"), save)

    def run_view(self, view, update_final=True, quiet=False):
        img = self.imgs[view]
        if img is None:
            if not quiet:
                self.log(f"[{VIEW_UI[view]}] 이미지가 없습니다 (카메라 화면 가져오기 / 사진 불러오기)")
            return None
        if not self.cfg["views"][view].get("roi"):
            if not quiet:
                messagebox.showwarning("ROI", f"{VIEW_KO[view]} ROI 를 먼저 지정하세요.")
            return None
        p = self.params()
        if not self.apply_ppm(view):
            return None
        res, ov = measure(self.get_reference(view), img, **p)      # 방금 입력한 px/mm 반영
        self.results[view], self.overlays[view] = res, ov
        self.refresh_panel(view)
        self.log(f"[{VIEW_UI[view]}] {res['verdict']}  " + " | ".join(result_lines(res)))
        if update_final:
            self.update_final()
        return res

    def run_step(self, step):
        """1차/2차 검사 버튼: 카메라 1, 2 화면을 그 단계의 면(1차 상·좌 / 2차 하·우)에 넣고 바로 검사."""
        if self.try_params() is None:
            messagebox.showerror("설정", "이격 허용치와 NG 최소 측정선 수를 확인하세요.")
            return
        got = []
        for n, view in plc_auto.STEPS[step]["views"].items():
            fr = self.slots[n].get()
            if fr is None:
                self.log(f"[{step}차] 카메라 {n} 영상 없음 (탭 1에서 연결) -> {VIEW_KO[view]} 건너뜀")
                continue
            self.set_image(view, fr, f"{step}차 검사 카메라 {n} {time.strftime('%H:%M:%S')}")
            self.run_view(view, update_final=False, quiet=True)
            got.append(view)
        self.update_final()
        if not got:
            messagebox.showwarning(f"{step}차 검사", "영상이 들어오는 카메라가 없습니다. 탭 1에서 카메라를 연결하세요.")

    def run_all(self):
        for v in VIEWS:
            self.run_view(v, update_final=False, quiet=True)
        self.update_final()

    def live_to_panels(self):
        """실시간 검사(수동/PLC) 결과를 탭 2 의 해당 면 칸에 자동으로 표시 (0.5초마다)."""
        now = time.time()
        if now - self._panel_t < 0.5:
            return
        self._panel_t = now
        for n in (1, 2):
            cfg = self.snap["live"][n]
            r = self.live_res.get(n)
            if not cfg["on"] or r is None or r.get("view") != cfg["view"] or now - r["t"] > 3:
                continue
            view = r["view"]
            if r.get("t") == self._panel_last.get(view):
                continue                                         # 새 결과 없음
            self._panel_last[view] = r.get("t")
            step = self.plc.live_step if (self.plc is not None and self.plc.running and self.plc.live_step) else None
            src = f"실시간 카메라 {n}" + (f" (PLC {step}차)" if step else "") + f" {time.strftime('%H:%M:%S')}"
            if r["state"] == "ok":
                fr = self.slots[n].get()
                self.imgs[view], self.srcs[view] = (fr if fr is not None else r["overlay"]), src
                self.overlays[view], self.results[view] = r["overlay"], r["res"]
            else:
                self.srcs[view] = src
                self.overlays[view] = None
                self.results[view] = {"view": view, "verdict": "NOCAR" if r.get("kind") == "nocar" else "ERR",
                                      "reason": r.get("msg", "")}
            self.refresh_panel(view)
        self.update_final()

    def update_final(self):
        judged = {v: r["verdict"] for v, r in self.results.items()}
        if not judged:
            self.final.configure(text="최종: -", bg="#888")
            return
        ok = all(j == "OK" for j in judged.values())
        part = "" if len(judged) == len(VIEWS) else f" ({len(judged)}/4면)"
        self.final.configure(text=f"최종: {'OK' if ok else 'NG'}{part}", bg="#2e9e4f" if ok else "#d93636")

    def calibrate(self, view):
        img = self.imgs[view]
        ref = self.get_reference(view)
        if img is None or ref is None:
            messagebox.showwarning("보정", "틈 두께를 아는 차(예: 자석 2개)를 올리고 화면을 가져온 뒤, ROI 를 지정하고 보정하세요.")
            return
        known = simpledialog.askfloat("px/mm 보정", f"{VIEW_KO[view]}: 이 사진에 끼운 실제 틈 두께(mm)를 입력하세요.\n"
                                      "(예: 자석 2개 = 5.0, 자석 1개 = 2.5)", parent=self.root, minvalue=0.5, maxvalue=30.0)
        if not known:
            return
        p = self.params()
        ppm = ref.ppm
        px = 0.0
        for _ in range(3):                         # 탐색 범위가 px/mm 에 따라 달라지므로 몇 번 반복해 수렴
            r = SimpleNamespace(**{**vars(ref), "ppm": ppm})
            res, _ov = measure(r, img, p["tol_mm"], p["min_cols"])
            if res["verdict"] not in ("OK", "NG"):
                messagebox.showerror("보정 실패", res.get("reason", "측정 불가"))
                return
            px = res["gap_median_mm"] * ppm
            if px < 3:
                messagebox.showerror("보정 실패", f"틈이 {px:.1f}px 로 너무 작습니다. 틈이 확실히 보이는 사진(예: 자석 2개)으로 보정하세요.")
                return
            ppm = px / known
        old = ref.ppm
        if not messagebox.askyesno("px/mm 보정", f"{VIEW_KO[view]}\n측정된 틈: {px:.1f}px = {known:g}mm\n"
                                   f"px/mm: {old:g} -> {ppm:.2f}\n\n적용할까요?"):
            return
        self.ppm[view].set(f"{ppm:.2f}")
        self.cfg["views"][view]["ppm"] = round(ppm, 2)
        self.save_settings()
        self.log(f"[{VIEW_UI[view]}] px/mm 보정 {old:g} -> {ppm:.2f} (틈 {px:.1f}px = {known:g}mm)")
        self.run_view(view)

    def _is_cam_src(self, view):
        src = self.srcs[view] or ""
        return "카메라" in src or src.startswith("실시간")

    def _confirm_align(self, view, img, title):
        """12/11: 카메라가 위치 기준 사진보다 한도(ALIGN_MAX_PX) 넘게 밀려 측정이 막혀 있으면,
        지금 카메라 위치를 새 기준으로 저장할지 묻는다. 계속 진행해도 되면 True."""
        _f, info = align_frame(view, img)
        if not info or not info.get("too_far"):
            return True
        # 12/11 사용자 요청: 확인창 없이 지금 카메라 위치를 새 기준으로 저장 (로그에만 남김)
        save_align_ref(view, img)
        self.log(f"[{VIEW_UI[view]}] 카메라 위치 기준 사진을 지금 화면으로 갱신 "
                 f"(기존 대비 가로 {info['dx']:+.0f} / 세로 {info['dy']:+.0f}px)")
        return True

    def save_tilt_ref(self, view):
        """정상품 사진의 지그 기준 상대 기울기를 이 면의 기준으로 저장 (지그 기준 기울기 검사용, 12/7 추가)."""
        img = self.imgs[view]
        ref = self.get_reference(view)
        if img is None or ref is None:
            messagebox.showwarning("정상 기울기 저장", "정상품을 올리고 화면을 가져온 뒤(ROI 지정 후) 저장하세요.")
            return
        if not self._confirm_align(view, img, "정상 기울기 저장"):
            return
        p = self.params()
        # 12/11: 기울기 저장은 이격·지그 기울기만 본다. 부품(차문 등) NG 때문에 '이격 NG' 로 막히지 않게 부품 검사는 끈다
        res, _ov = measure(SimpleNamespace(**{**vars(ref), "tilt_ref": None, "part_cfg": None}), img, p["tol_mm"], p["min_cols"])
        # 12/11 사용자 요청: 정상/NG 검증·확인창 없이 저장. 저장할 값(기울기)이 아예 없을 때만 안내
        if res.get("jig_rel_slope") is None:
            messagebox.showwarning("정상 기울기 저장",
                                   "저장할 값이 없습니다 (지그 기울기를 못 잼).\n"
                                   + (res.get("jig_tilt_text") or res.get("reason") or "지그 아랫선을 찾지 못함"))
            return
        new = float(res["jig_rel_slope"])
        old = self.cfg["views"][view].get("tilt_ref")
        self.cfg["views"][view]["tilt_ref"] = round(new, 5)
        self.save_settings()
        self.log(f"[{VIEW_UI[view]}] 정상 기울기 저장 {new:+.4f}" + (f" (기존 {old:+.4f})" if old is not None else ""))
        self.run_view(view)

    def save_part_ref(self, view):
        """정상품 사진의 부품(보닛·차문·트렁크) 길이(측정선별)를 이 면의 기준으로 저장 (12/7 추가)."""
        img = self.imgs[view]
        ref = self.get_reference(view)
        if img is None or ref is None:
            messagebox.showwarning("부품 기준 저장", "정상품을 올리고 화면을 가져온 뒤(ROI 지정 후) 저장하세요.")
            return
        if not self._confirm_align(view, img, "부품 기준 저장"):
            return
        p = self.params()
        res, _ov = measure(SimpleNamespace(**{**vars(ref), "part_refs": {}}), img, p["tol_mm"], p["min_cols"])
        # 12/11 사용자 요청: 이격 NG 여도 막지 않음. 측정 자체가 안 된 경우(부품 값 없음)만 아래에서 안내
        if res.get("verdict") not in ("OK", "NG"):
            messagebox.showwarning("부품 기준 저장", "저장할 값이 없습니다 (측정 불가).\n" + str(res.get("reason", "")))
            return
        meas_all = res.get("_part_meas") or {}
        info = res.get("parts") or {}
        new, lines, fails = {}, [], []
        kname = {"H": "높이", "W": "폭", "L": "길이"}
        for pn, meas in meas_all.items():
            nm = parts.PARTS[pn]["name"]
            if not (info.get(pn) or {}).get("measured") or not meas:
                fails.append(f"{nm}: {(info.get(pn) or {}).get('err') or '찾지 못함'}")
                continue
            r = parts.make_ref(meas)
            new[pn] = r
            segs = []
            for k in ("H", "W", "L"):
                vals = [t for t in r.get(k) or [] if t is not None]
                if vals:
                    segs.append(f"{kname[k]} {np.median(vals) / ref.ppm:.1f}mm ({len(vals)}/{len(r[k])}줄)")
            lines.append(f"{nm}: " + ", ".join(segs))
        if not new:
            messagebox.showwarning("부품 기준 저장", "저장할 값이 없습니다.\n" + ("\n".join(fails) or "부품을 찾지 못함"))
            return
        refs = self.cfg.setdefault("parts", {}).setdefault("refs", {})
        for pn, r in new.items():
            refs.setdefault(pn, {})[view] = r
        self.save_settings()
        self.log(f"[{VIEW_UI[view]}] 부품 기준 저장: " + " | ".join(lines)
                 + (("  (못 찾음: " + " / ".join(fails) + ")") if fails else ""))
        self.run_view(view)

    def refresh_panel(self, view):
        w = self.w[view]
        roi = self.cfg["views"][view].get("roi")
        shown = self.overlays[view] if self.overlays[view] is not None else draw_roi(self.imgs[view], roi)
        self.set_label(w["img"], ("panel", view), fit(shown, PW, PH))
        w["roi"].configure(text=f"ROI {roi if roi else '(미설정)'}")
        res = self.results.get(view)
        src = f"이미지: {self.srcs[view] or '(없음)'}"
        if not res:
            w["verdict"].configure(text="-", bg="#888")
            w["detail"].configure(text=src, foreground="black")
            return
        v = res["verdict"]
        label = {"OK": "OK", "NG": "NG", "NOCAR": "차 없음"}.get(v, "측정 불가")
        w["verdict"].configure(text=label, bg={"OK": "#2e9e4f", "NG": "#d93636"}.get(v, "#c80"))
        w["detail"].configure(text="\n".join(result_lines(res) + [src]), foreground="#c00000" if v == "NG" else "black")

    def show_big(self, view):
        """이미지 클릭 = 확대 창."""
        img = self.overlays[view] if self.overlays[view] is not None else self.imgs[view]
        if img is None:
            return
        top = tk.Toplevel(self.root)
        top.title(f"{VIEW_KO[view]} - 확대")
        photo = to_photo(fit(img, 1200, 700))
        lb = tk.Label(top, image=photo)
        lb.image = photo
        lb.pack()

    def save_results(self):
        if not self.results:
            messagebox.showinfo("결과 저장", "저장할 검사 결과가 없습니다.")
            return
        d = filedialog.askdirectory(title="결과를 저장할 폴더 선택", initialdir=self.last_dir or str(APP_DIR))
        if not d:
            return
        out = Path(d)
        for v, ov in self.overlays.items():
            if ov is not None:
                gap.write_image(out / f"{v}_gap.png", ov)
        data = {v: dict({k: x for k, x in r.items() if not k.startswith("_")}, image=self.srcs[v])   # _part_meas(원자료) 제외
                for v, r in self.results.items()}
        data["final"] = "OK" if all(r["verdict"] == "OK" for r in self.results.values()) else "NG"
        data["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (out / "gap_result.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.last_dir = str(out)
        self.log(f"결과 저장: {out}")

    def on_close(self):
        if self.plc is not None:
            self.plc.stop()
        self.worker.stop()
        try:
            self.aruco.close()                         # 로봇 서버 중지 + 3번 카메라 해제 (최대 3초) + ArUco 설정 저장
        except Exception:  # noqa: BLE001
            pass
        try:
            self.ardu.close()                          # 아두이노 접속 끊기 (설정은 아래 save_settings 에서 저장)
        except Exception:  # noqa: BLE001
            pass
        for s in self.slots.values():
            s.stop()
        self.save_settings()
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()