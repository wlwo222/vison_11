"""
상/하판 이격 캘리퍼 측정 + 공용 함수(이미지 읽기/저장, NG 원인 문구)

원리 (측면/앞면 공통, 큰 ROI 는 사람이 한 번 지정)
  1) ROI 안에서 노란 지그의 윗선을 열(column)마다 찾고 직선으로 맞춘다.
     -> 이 선 = 하판 아랫선. 바퀴가 가린 열은 지그 윗선이 직선에서 벗어나므로 자동 제외.
  2) 측정선(세로 캘리퍼)마다 하판 아랫선 위쪽(하판 두께의 0.5~2.5배 높이)에서 어두운 틈을 찾고,
     반치폭(차체 밝기와 틈 최저 밝기의 중간값보다 어두운 구간)으로 틈 길이(px)를 잰다.
     어두운 구간이 없으면 틈 0 (정상, 하판-상판 밀착).
  3) px/mm 는 카메라별 보정값(PPM_HINT)을 쓴다. 정상품에서 하판 5mm = 12px(측면)로 구한 값.
     상판이 들리면 하판 윗면까지 보여 하판이 두껍게 찍히므로, 들뜬 사진으로 자를 다시 재면 틀린다.
  4) 측정선별 이격(mm)을 이웃 5개 중앙값으로 다듬고, 기준(기본 2.5mm) 이상인 측정선이
     min_cols(기본 3)개 이상이면 NG.
  5) 상판 들뜸(위치/기울기) 검사 (2026-12-07 추가, 비스듬한 쐐기형 들뜸 대응)
     측정선마다 '상판 아랫선'이 지그 윗선보다 몇 px 위에 있는지(ht)를 잰다.
       - 뚫린 틈이 있으면 틈 윗끝 = 상판 아랫선
       - 틈이 없거나 틈 안이 하판색(노랗게 보이는 틈)이면, 아래에서부터 하판색이 끝나고 차체색이 시작되는 곳
     ht 를 x 에 대해 직선으로 맞추고(RANSAC), 바퀴/구간 끝 때문에 빠진 양 끝단까지 늘려(외삽) 끝단 높이를 구한다.
       - 상판 들뜸(끝단) = 양 끝단 높이 중 큰 값 - 정상 하판 높이(하판 두께 x px/mm)
       - 상판 기울기     = 양 끝단 높이 차 (정상 하판 높이와 무관, 쐐기 들뜸의 직접 신호)
     둘 중 하나라도 허용치 이상이면 NG. 차체색과 하판색이 같아 경계를 못 찾는 측정선은 뚫린 틈만 쓴다.
  6) 지그 기준 기울기 검사 (2026-12-07 추가, 차 전체가 지그 위에서 비스듬히 앉은 불량 대응)
     자석이 한쪽 모서리에 끼면 상판+하판이 한 덩어리로 기울어 '하판 윗선'(기준선)까지 같이 기울기 때문에
     1)~5)는 모두 정상으로 본다. 그래서 고정된 지그 아랫선(노랑 -> 회색 기계부)을 따로 직선으로 맞추고
     상대 기울기 = 기준선 기울기 - 지그 아랫선 기울기 를 구한다.
     정상품도 카메라 원근 때문에 면마다 일정한 상대 기울기가 있으므로(예: 앞면 약 -0.05),
     면별로 정상품의 값(tilt_ref)을 한 번 저장해 두고, 그 값과의 차이 x 차 이음선 폭 = 양 끝 높이 차(mm)로 판정한다.
     tilt_ref 가 없으면(정상 기울기 미저장) 값만 보여 주고 판정에는 쓰지 않는다.

사용 예
  python gap_caliper.py <이미지> --view side --roi x y w h
  python gap_caliper.py samples/side_ng.jpg --view side --roi 360 280 780 160
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ---------------- 기본 설정 (현장 값) ----------------
PLATE_MM = 5.0              # 하판 두께 (자)
GAP_NG_MM = 2.5             # 이 값 이상 벌어지면 NG
PPM_HINT = {"side": 2.4, "front": 2.2}   # 정상품처럼 자를 못 잴 때 쓰는 px/mm (2026-12-04 사진 기준)
N_LINES = 100               # 측정선 개수
MIN_COLS = 3                # 기준 이상인 측정선이 이 개수 이상이면 NG (먼지/잡음 1~2개 무시)
MIN_VALID = 8               # 유효 측정선이 이보다 적으면 '측정 불가'
NOCAR_FILL = 0.25           # 지그 위 띠에서 색 있는 재질 비율이 이보다 작으면 '차 없음'
JIG_H_PX = {"side": 74, "front": 57}   # 노란 지그 높이(px, 2026-12-04 카메라 위치). 카메라를 옮기면 다시 측정
JIG_H_PPM = {"side": 2.4, "front": 2.8}  # 12/11: 위 JIG_H_PX 를 잰 때의 px/mm. 실제 지그 높이(px)는 px/mm 에 비례해서 쓴다
                            # (측면 카메라를 수평으로 옮겨 지그가 74 -> 106px 로 크게 보임 -> 면별 px/mm 를 새로 맞추면 지그 높이도 따라감)
JIG_MERGE = 1.2             # 노란 구간이 지그 높이의 1.2배보다 길면 '노란 하판/차체와 붙어 보임'으로 판단

# 색 기준 (HSV, OpenCV 범위 H 0~179)
JIG_H = (15, 40)            # 노란 지그
JIG_SMIN_LO = 60            # 12/8: 지그 채도 하한의 최저값 (노출이 밝아져 지그가 바래 보일 때)
SAT_MIN, VAL_MIN = 80, 60   # 차체/하판 재질: 이 이상 채도·밝기면 '색 있는 재질' (차 색 무관)
DARK_RATIO = 0.5            # 그 자리 재질 밝기의 50% 미만이면 '틈'(어두움)으로 본다

# 상판 들뜸(위치/기울기) 검사 (2026-12-07 추가)
LIFT_CHECK = True           # False 로 바꾸면 기존 이격(틈 길이) 판정만 한다
EDGE_DH = 12                # 하판색과 색상(H)이 이 값보다 다르면 '차체(상판)'로 본다 (문 아래 홈 판정과 같은 값)
EDGE_RUN = 3                # 차체색이 이 px 이상 연속되어야 상판 아랫선으로 인정 (먼지/반사 1~2px 무시)
LIFT_EXTRAP = 1.0           # 끝단 외삽은 양쪽으로 측정점 범위 길이의 100% 까지만 (멀리 늘릴수록 오차가 커지므로)
JIG_TILT_MIN_SPAN = 0.5     # 지그 아랫선 측정점이 차 이음선 폭의 50% 이상 걸쳐 있어야 지그 기준 기울기를 믿는다
ARCH_SLOPE = 0.3            # 이웃 측정선끼리 틈 윗끝 높이가 x 1px 당 0.3px 넘게 변하면 '바퀴 아치 가장자리'(둥근 선)로 보고 제외.
                            # 실제 이음선 틈은 쐐기형이라도 기울기가 0.01 수준. (12/7 빨간 차, 바퀴 없는 아치를 11mm 틈으로 오판)
JIG_TILT_NG_MM = 5.0        # 12/10 저녁 2.5 -> 5.0 (차가 살짝 돌아간 정상품이 2.4~3.2mm 까지 나와 오검출).
                            # 지그 기준 기울기 허용치(mm). 12/7 저녁: 이격 허용치(1.5)와 따로, 덜 민감하게
JIG_TILT_MIN_W = {"side": 450, "front": 100}   # 차 이음선이 이 px 보다 짧게 보이면(바퀴가 가림) 지그 기준 기울기는 판정 제외.
                            # 실측: 측면 바퀴 없음 587~665px / 바퀴 있음 305~399px, 앞뒤면 139~148px(바퀴 영향 없음)
                            # 12/11: 더 이상 판정 제외에 쓰지 않음 (아래 JIG_TILT_FULL_W 로 연장 계산)
JIG_TILT_FULL_W = {"side": 620, "front": 145}   # 12/11 사용자 요청: 이음선은 노란 지그와 평행한 직선이므로, 바퀴에 가려
                            # 일부만 보여도 보이는 구간으로 맞춘 직선을 차 전체 길이(바퀴 없는 차 실측 587~665px 의 중간값)로
                            # 연장해 양 끝 높이 차를 계산한다. 보이는 구간이 더 길면 그 길이를 쓴다.
LIFT_NG_MM = 2.0            # 상판 들뜸·기울기 허용치(mm). 12/7 저녁: 바퀴 달린 정상품이 1.46mm 까지 나와 1.5 -> 2.0 (자석 1개 2.5mm 는 잡힘)
SEAM_PX = 2.0               # 정상(밀착) 이음선의 그림자+번짐 두께(px). 하판이 붙어 보이든 따로 보이든 정상 높이에 더한다.
                            # 2026-12-07 학원 카메라 정상 사진 실측: 앞면 약 2.6px, 측면 약 1.8px

# 12/11: 노란 차 (차체 색 = 지그 색). 차·하판·지그가 한 덩어리 노란 구간으로 보여
#   (1) 차 없음 판정 띠가 차 지붕 위 배경에 놓여 '차 없음', (2) 지그 윗선 근처 후보가 3px 안에 맞는 열이 적어
#   대부분 '가림' -> 유효 측정선 7~8개로 '측정 불가'. 사용자 실측: 지그 높이 25mm, 차 높이 약 75mm.
#   노란 구간이 지그 높이보다 YELLOW_CAR_EXTRA_MM 이상 긴 열이 YELLOW_CAR_FRAC 이상이면 '노란 차'로 보고:
#   - 지그 윗선 = 지그 아랫선(노랑 -> 회색 기계부, 차 색과 무관하게 선명)을 직선으로 맞춘 선 - 지그 높이 (열마다 기울기 따라감)
#   - 측정선 = 노란 구간이 지그 윗선을 가로질러 지그 아랫선(허용 오차 YELLOW_TOL_MM)까지 이어지는 열 (타이어 열은 끊겨서 제외)
#   - 차 있음 = 지그 윗선 위 차 높이(75mm) 범위의 색 있는 재질 비율
#   - 틈 = 어두운 곳만 (색 경계는 차와 지그가 같은 색이라 쓰지 않음 -> 색 경계로 재는 상판 들뜸 보조 검사는 노란 차에서 생략)
#   좌/우 측면은 비스듬히 찍혀 mm -> px 환산에 오차가 있으므로 판단 기준에 여유를 둔다.
CAR_H_MM = 75.0
YELLOW_CAR_EXTRA_MM = 30.0   # 차 높이 75mm 의 40%. 노란 하판(5mm)·지그 높이 오차(±30%)를 넉넉히 넘는 값
YELLOW_CAR_FRAC = 0.3        # 바퀴·창문으로 끊긴 열이 있어도 30% 이상이면 노란 차
YELLOW_TOL_MM = 4.0          # 지그 아랫선/윗선 위치 허용 오차 (측면 기울어짐·볼트 등)

# 12/14: 노란 차 + 노란 하판/지그에서 틈 사이로 보이는 것이 배경이 아니라 '그늘진 노란 면'(주황, 밝기 63~85%)이라
#   어둠/무색 기준(60%)으로는 틈이 0 으로 나와 자석 2개(약 4mm) 들뜸을 놓쳤다 (12/14 11:04~11:06 사진).
#   하판이 지그와 같은 색(plate_merged)일 때만, 기준선 바로 위에서 시작하는 '그늘 띠'(그 자리 재질 밝기의 SHADE_RATIO 미만)가
#   SHADE_MIN_MM 이상 두껍고 위아래가 밝은 재질이면 그 두께를 틈으로 잰다. 정상 이음선 그림자는 2~3px(약 1mm)라 걸리지 않는다.
SHADE_RATIO = 0.85
SHADE_MIN_MM = 2.0     # 정상 노란 차 이음선 그늘이 최대 5px(1.8mm, 12/14 11:03 사진) -> 2.0mm(약 6px) 이상만 틈
SHADE_BRIDGE = 2        # 그늘 띠 안의 밝은 줄(자석 윗면 반사 등)이 이 px 이하면 한 띠로 본다

# 12/14: 흰색 지그 (노란 차와 지그가 같은 색이라 겹치는 문제 때문에 지그를 흰색으로 교체). 차체 색에 흰색은 없음.
#   흰 지그 = 채도 낮고(WHITE_SMAX 이하) 밝은(아래 자동 문턱 이상) 픽셀. 지그 아래 은색 실린더(채도 7~14, 밝기 164~205)와는
#   밝기로 나눈다: 아래쪽 절반의 무채색 밝은 픽셀 밝기 상위 10% 값에서 WHITE_VDROP 뺀 값 (최저 WHITE_VMIN).
#   흰 지그에서는 노란 차/노란 하판이 지그와 붙어 보이지 않으므로 '노란 차'/'하판 붙어 보임' 분기를 쓰지 않는다.
JIG_COLOR = "yellow"        # "yellow" | "white" (GUI 설정 '지그 색' 으로 바꿈)
WHITE_SMAX = 60
WHITE_VMIN = 110            # 12/14 저녁: 170/40 -> 110/45. 저녁 조명에서 흰 지그 앞면이 밝기 158~180 으로 어두워져
WHITE_VDROP = 45            #   문턱 170 에 반쯤 잘리고 유효 측정선 0개(검사 불가)가 났다 (18:49 좌측). 실린더와는 사이의 어두운 링으로 나뉨

VIEWS = ("up", "down", "left", "right")   # 검사 면: 1차 상/좌, 2차 하/우


# ---------------- 공용 (GUI / plc_auto 가 같이 쓴다) ----------------
class NoCarError(RuntimeError):
    """지그 위에 차가 없음."""


def read_image(path):
    """한글/공백 경로에서도 읽히도록 imdecode 사용."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8) if path.exists() else np.zeros(0, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {path}")
    return img


def write_image(path, img):
    """한글/공백 경로에서도 저장되도록 imencode 사용."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"이미지 저장 실패: {path}")
    buf.tofile(str(path))


def short_reasons(res):
    """NG 원인을 짧은 문장 리스트로 (로그/실시간 화면용). 예: ['기준 초과 측정선 30개>2개']"""
    out = [f"{c['name']} {c['value']:g}{c['unit']}>{c['limit']:g}{c['unit']}" for c in res.get("checks", []) if not c["ok"]]
    if not out and res.get("reason"):
        out = [str(res["reason"])]
    return out


def _hue_mask(hsv, hrange, smin=SAT_MIN, vmin=VAL_MIN):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= hrange[0]) & (h <= hrange[1]) & (s >= smin) & (v >= vmin)


def _fit_line(xs, ys, iters=3, tol=3.0):
    """y = a*x + b 로버스트 맞춤 (벗어난 점을 빼며 반복). 반환 (a, b)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    # 시작점: RANSAC (두 점씩 골라 가장 많은 점이 맞는 직선). 차가 기울어져 놓여도,
    # 바퀴 뒤 지그 조각이나 문 아래 선 같은 이상값이 섞여도 하판 선을 찾는다.
    best, a, b = -1, 0.0, float(np.median(ys))
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] - xs[i] < 1e-6:
                continue
            aa = (ys[j] - ys[i]) / (xs[j] - xs[i])
            if abs(aa) > 0.2:                         # 약 11° 이상 기울어진 선은 하판이 아님
                continue
            bb = ys[i] - aa * xs[i]
            cnt = int((np.abs(ys - (aa * xs + bb)) <= tol).sum())
            if cnt > best:
                best, a, b = cnt, aa, bb
    keep = np.abs(ys - (a * xs + b)) <= tol
    for _ in range(iters):
        if keep.sum() < 2:
            break
        a, b = np.polyfit(xs[keep], ys[keep], 1)
        keep = np.abs(ys - (a * xs + b)) <= tol
    return a, b


def _top_edge(colored, mat, hue, k0, low_hue, s_max):
    """상판 아랫선 높이: 기준선에서 위로 몇 px 에서 상판(차체)이 시작되는지 (prof 인덱스). 못 찾으면 None.
    low_hue = 상판 아래쪽 재질의 색 (하판이 따로 보이면 하판색, 하판이 지그와 붙어 보이면 지그색).
    k0 부터 올라가며 'low_hue 와 다른 색의 재질'이 EDGE_RUN px 이상 이어지는 첫 위치를 상판 아랫선으로 본다.
    틈(어둡거나 색 없음)과 틈 안으로 보이는 하판 윗면(low_hue 색)은 건너뛰므로 노랗게 보이는 틈에서도 동작한다."""
    d = np.abs(hue - low_hue)
    d = np.minimum(d, 180.0 - d)
    body_px = mat & (d > EDGE_DH)
    top = min(s_max, len(body_px) - EDGE_RUN)
    for k in range(k0, top + 1):
        if body_px[k:k + EDGE_RUN].all():
            return k
    return None


LIFT_ABS_JUDGE = False  # False 면 '상판 들뜸(절대값)'은 표시만 하고 NG 는 기울기로만 (하판 두께가 차마다 달라 절대값이 흔들림)
LIFT_NEG_PX = 2.5     # 상판 아랫선이 정상보다 이만큼 넘게 낮게 잡힌 점은 오검출로 보고 뺌


def _lift_check(lines, valid, ppm, plate_mm, gap_ng_mm, seam_x=None):
    """상판 들뜸(위치/기울기). 반환 dict (ok, lift_mm, tilt_mm, n_pts, draw, text...)."""
    out = {"ok": True, "lift_mm": 0.0, "tilt_mm": 0.0, "n_pts": 0, "draw": None, "measured": False}
    pts_all = [(r["x"], r["ht"] - r["ht_ref"]) for r in valid if r.get("ht") is not None]
    # 상판이 정상 위치보다 '아래'로 내려갈 수는 없다(하판을 뚫고 들어갈 수 없음). 기준보다 LIFT_NEG_PX 넘게 낮게 잡힌 점은
    # 하판 속 그늘/반사선을 상판 경계로 잘못 잡은 것이므로 뺀다. (12/8 노랑 상판 + 초록 하판: +1 / -5px 두 층으로 갈려 기울기 3.5mm 오판)
    pts = [p for p in pts_all if p[1] >= -LIFT_NEG_PX]
    out["n_drop"] = len(pts_all) - len(pts)
    out["n_pts"] = len(pts)
    if len(pts) < MIN_VALID:
        out["text"] = f"상판 위치 측정점 {len(pts)}개 (최소 {MIN_VALID}) - 차체색과 하판색이 같아 경계를 못 찾음, 이격 판정만 사용"
        return out
    xs = np.array([p[0] for p in pts], float)
    hs = np.array([p[1] for p in pts], float)
    ah, bh = _fit_line(xs, hs)
    # 끝단: 차 이음선 전체 범위의 양 끝 (바퀴 아치/구간 끝으로 빠진 곳 포함). 단, 측정점 범위 x LIFT_EXTRAP 까지만 외삽
    span = list(seam_x or []) + [r["x"] for r in lines if r.get("pre_valid")]
    pmin, pmax = float(xs.min()), float(xs.max())
    ext = LIFT_EXTRAP * (pmax - pmin)
    xl = max(float(min(span)), pmin - ext)
    xr = min(float(max(span)), pmax + ext)
    hl, hr = ah * xl + bh, ah * xr + bh                   # 정상(밀착) 대비 상판 높이(px)
    lift_mm = max(0.0, max(hl, hr) / ppm)
    tilt_mm = abs(hr - hl) / ppm
    out.update(measured=True, lift_mm=round(float(lift_mm), 2), tilt_mm=round(float(tilt_mm), 2),
               h_left_mm=round(float(hl / ppm), 2), h_right_mm=round(float(hr / ppm), 2),
               x_left=int(round(xl)), x_right=int(round(xr)), line=(float(ah), float(bh)),
               ok=bool((lift_mm < gap_ng_mm or not LIFT_ABS_JUDGE) and tilt_mm < gap_ng_mm))
    out["text"] = (f"상판 들뜸(끝단 추정) {out['lift_mm']:g}mm, 기울기(양 끝 높이 차) {out['tilt_mm']:g}mm "
                   f"(왼쪽 {out['h_left_mm']:g} / 오른쪽 {out['h_right_mm']:g}mm, 측정점 {len(pts)}개"
                   + (f", 하판 속 오검출 {out['n_drop']}개 제외" if out["n_drop"] else "") + f", 기준 {gap_ng_mm:g}mm)")
    return out


def _shade_band(prof, mat, vloc, lim, min_px):
    """12/14: 기준선(인덱스 0) 바로 위에서 시작하는 그늘 띠 (lo, hi). 없으면 None.
    lim: 띠가 시작될 수 있는 최대 높이(px). 위아래(4px)가 밝은 재질이어야 한다 (타이어/배경 가장자리 제외)."""
    sh = prof < SHADE_RATIO * vloc
    n = len(prof)
    k = 0
    while k < min(lim, n) and not sh[k]:
        k += 1
    if k >= min(lim, n):
        return None
    lo, hi = k, k
    while True:
        j = hi + 1
        while j < n and sh[j]:
            j += 1
        hi = j - 1
        # 짧은 밝은 줄을 건너 다시 그늘이면 이어 붙인다
        nxt = j
        while nxt < n and nxt - j < SHADE_BRIDGE and not sh[nxt]:
            nxt += 1
        if nxt < n and nxt - j <= SHADE_BRIDGE and sh[nxt] and nxt != j:
            hi = nxt
            continue
        break
    if hi - lo + 1 < min_px:
        return None
    above = mat[hi + 1:hi + 5] & (prof[hi + 1:hi + 5] >= SHADE_RATIO * vloc)
    below = (prof[max(0, lo - 4):lo] >= SHADE_RATIO * vloc)
    if above.size < 3 or above.mean() < 0.75 or (lo >= 2 and below.mean() < 0.5):
        return None
    return lo, hi


def measure_gap(bgr, roi, view="side", plate_mm=PLATE_MM, gap_ng_mm=GAP_NG_MM, ppm_hint=None,
                n_lines=N_LINES, min_cols=MIN_COLS, jig_h_px=None, lift_check=None, tilt_ref=None, jig_color=None):
    """이격 측정. 반환 (결과 dict, overlay BGR)."""
    white_jig = (jig_color or JIG_COLOR) == "white"
    lift_check = LIFT_CHECK if lift_check is None else bool(lift_check)
    x0, y0, w, h = [int(v) for v in roi]
    crop = bgr[y0:y0 + h, x0:x0 + w]
    hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (3, 3), 0), cv2.COLOR_BGR2HSV)
    # 12/8: 카메라 자동 노출이 밝아지면 노란 지그가 바래 보인다 (채도 190 -> 100). 채도 하한을 지그의 실제 채도에 맞춘다.
    #   평소(채도 180~200): 0.6배 = 100 이상 -> 기존 100 그대로 / 바랜 화면(채도 ~105): 약 63
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lower = slice(int(0.5 * hsv.shape[0]), None)
    cand = (hh[lower] >= JIG_H[0]) & (hh[lower] <= JIG_H[1]) & (ss[lower] >= 50) & (vv[lower] >= 100)
    jig_smin = 100
    if cand.sum() >= 0.02 * cand.size:
        jig_smin = int(np.clip(0.6 * float(np.median(ss[lower][cand])), JIG_SMIN_LO, 100))
    jig = _hue_mask(hsv, JIG_H, smin=jig_smin, vmin=100)
    if white_jig:                                        # 12/14 흰 지그: 무채색 + 밝음 (은색 실린더보다 밝은 쪽)
        wc = (ss[lower] <= WHITE_SMAX) & (vv[lower] >= 150)
        wthr = WHITE_VMIN
        if wc.sum() >= 0.02 * wc.size:
            wthr = int(max(WHITE_VMIN, float(np.percentile(vv[lower][wc], 90)) - WHITE_VDROP))
        jig = (ss <= WHITE_SMAX) & (vv >= wthr)
    # 차체/하판 재질 = 색이 있는(채도 있는) 픽셀. 차 색(파랑/초록/노랑...)과 무관하게 동작
    body = (hsv[..., 1] >= SAT_MIN) & (hsv[..., 2] >= VAL_MIN)
    V = hsv[..., 2].astype(float)
    H = hsv[..., 0].astype(float)
    ppm_hint = ppm_hint or PPM_HINT.get(view, 2.4)
    jig_min = int(max(8, 1.5 * plate_mm * ppm_hint))

    # 1) 지그 윗선 (= 하판 아랫선)
    #    열마다 '가장 아래에 있는 충분히 긴 노란 구간'을 찾는다. 차의 노란 문/보닛은 틈보다 위에 있으므로 제외됨.
    #    그 구간이 지그 높이보다 확실히 길면(하판/차체까지 노란색이라 지그와 붙어 보임)
    #    지그 아랫선(노랑 -> 회색 기계부, 차 색과 무관하게 항상 선명)에서 지그 높이만큼 올라간 곳을 지그 윗선으로 쓴다.
    jig_h = float(jig_h_px or JIG_H_PX.get(view, 74) * float(ppm_hint or JIG_H_PPM.get(view, 2.4)) / JIG_H_PPM.get(view, 2.4))
    #    지그 위로 노란 하판이 붙거나, 아래로 노란 받침이 붙어 보일 수 있으므로 열마다 후보를 두 개 둔다:
    #      (가) 노란 구간 윗끝  (나) 노란 구간 아랫끝 - 지그 높이
    #    모든 열의 후보 중 '가장 많은 점이 한 직선에 놓이는' 쪽을 지그 윗선으로 고른다.
    cols = np.linspace(2, w - 3, n_lines).astype(int)
    cand_x, cand_y, raw_tops, raw_ends = [], [], [], []
    for c in cols:
        col = jig[:, c].astype(np.int8)
        d = np.diff(np.r_[0, col, 0])
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        runs = [(s, e) for s, e in zip(st, en) if e - s >= jig_min]
        if not runs:
            raw_tops.append(-1)
            raw_ends.append(-1)
            continue
        s, e = runs[-1]
        raw_tops.append(s)
        raw_ends.append(e)
        if s > 2:                                            # ROI 맨 위에 닿은 윗끝은 진짜 선이 아님 (노란 차가 ROI 위로 이어짐)
            cand_x.append(c)
            cand_y.append(s)                                 # (가)
        if e - s > JIG_MERGE * jig_h and e < h - 1:
            cand_x.append(c)
            cand_y.append(int(round(e - jig_h)))             # (나)
    raw_tops = np.array(raw_tops)
    res = {"view": view, "roi": [x0, y0, w, h], "plate_mm": plate_mm, "limit_mm": gap_ng_mm}
    if len(set(cand_x)) < MIN_VALID:
        res.update(verdict="ERR", reason=("지그(흰 받침)" if white_jig else "지그(노란 받침)") + "를 찾지 못함 - ROI 가 지그 아랫선까지 들어가게 지정하세요")
        return res, _overlay(bgr, roi, [], None, res)
    cand_x, cand_y = np.array(cand_x), np.array(cand_y)
    a, b = _fit_line(cand_x, cand_y)
    # 12/11: 노란 차 판별 (위 YELLOW_* 설명)
    ytol = max(3.0, YELLOW_TOL_MM * ppm_hint)
    run_all = np.array([raw_ends[i] - raw_tops[i] for i in range(len(cols)) if raw_tops[i] >= 0], float)
    yellow_car = (not white_jig) and bool(run_all.size) and float(np.mean(run_all > jig_h + YELLOW_CAR_EXTRA_MM * ppm_hint)) >= YELLOW_CAR_FRAC
    if yellow_car:
        bx = [c for i, c in enumerate(cols) if raw_tops[i] >= 0 and 0 <= raw_ends[i] < h - 1]
        by = [raw_ends[i] for i, c in enumerate(cols) if raw_tops[i] >= 0 and 0 <= raw_ends[i] < h - 1]
        # 12/14: 백(뒷면)은 지그 아래 가운데를 검은 센서 블록이 가려 가운데 열의 노란 구간이 22px 위에서 끝난다.
        #   가운데 열이 양옆보다 많아 직선이 센서 블록 윗면과 바퀴 쪽 점을 이어 0.27 로 기울어졌고,
        #   정상 노란 차가 '지그 기준 기울기 9~12mm' NG 가 났다 (11:37~11:38 사진). 지그 아랫선은 노란 구간이 끝나는
        #   '가장 아래' 선이므로, 아래쪽 25% 높이에서 ytol 안에 드는 점만 써서 맞춘다 (가려지지 않은 차는 모든 점이 남음).
        if len(by) >= MIN_VALID:
            ylow = float(np.percentile(by, 75))
            keep = [k for k, yv in enumerate(by) if yv >= ylow - ytol]
            if len(keep) >= MIN_VALID:
                bx, by = [bx[k] for k in keep], [by[k] for k in keep]
        if len(bx) >= MIN_VALID:
            ab, bb = _fit_line(bx, by, tol=ytol)
            a, b = float(ab), float(bb) - jig_h               # 지그 윗선 = 지그 아랫선 - 지그 높이 (기울기 그대로)
        else:
            yellow_car = False
    res["yellow_car"] = yellow_car
    res["jig_color"] = "white" if white_jig else "yellow"
    res["base_line"], res["jig_h"] = [float(a), float(b)], float(jig_h)   # 12/10: 부품 검사용 (지그 아랫선을 못 찾을 때 대신 씀)
    occl = np.ones(len(cols), bool)
    for i, c in enumerate(cols):                             # 직선에 맞는 후보가 없는 열 = 바퀴 등에 가려짐
        ys = cand_y[cand_x == c]
        if ys.size and np.abs(ys - (a * c + b)).min() <= 3.0:
            occl[i] = False
        elif yellow_car and raw_tops[i] >= 0:
            # 노란 차: 노란 구간이 지그 윗선 위에서 시작해 지그 아랫선(허용 오차 안)까지 끊기지 않고 이어지면 측정 가능한 열
            ybl = a * c + b
            if raw_tops[i] < ybl - 3.0 and raw_ends[i] >= ybl + jig_h - ytol:
                occl[i] = False
    # 기준선 종류: 기준선이 노란 구간 윗끝인 열들의 노란 구간 길이가 '지그 높이 + 하판 두께의 절반'보다 길면
    #   하판이 지그와 같은 노란색이라 붙어 보이는 경우 -> 기준선 = 하판 윗선 (정상이면 상판이 기준선 바로 위).
    #   아니면 기준선 = 지그 윗선 (하판이 따로 보임, 정상이면 상판이 하판 두께만큼 위).
    run_len = [raw_ends[i] - raw_tops[i] for i, c in enumerate(cols)
               if raw_tops[i] >= 0 and abs(raw_tops[i] - (a * c + b)) <= 3.0]
    plate_merged = yellow_car or (not white_jig and bool(run_len) and float(np.median(run_len)) > jig_h + 0.5 * plate_mm * ppm_hint)
    if plate_merged:
        # 상판이 들려 틈 사이로 노란 하판 윗면이 보이면 그 열의 노란 윗끝이 기준선보다 올라가 '가림'으로 빠진다.
        # 노란 구간이 기준선을 가로질러 이어지면(바퀴처럼 끊기지 않음) 가림이 아니므로 다시 측정한다.
        lift_lim = 3.2 * plate_mm * ppm_hint
        for i, c in enumerate(cols):
            ybl = a * c + b
            if occl[i] and raw_tops[i] >= 0 and ybl - lift_lim <= raw_tops[i] < ybl - 3.0 and raw_ends[i] > ybl + 3.0:
                occl[i] = False
    # 차 이음선 전체 범위 (상판 들뜸 끝단 외삽용): 지그/하판 윗선이 기준선 위에 있는 열 = 차 앞끝~뒤끝 (바퀴 사이 포함)
    seam_x = [int(c + x0) for i, c in enumerate(cols) if not occl[i]]

    # 지그 기준 기울기: 지그 아랫선(노란 구간 아랫끝, ROI 바닥에 닿지 않은 열만)을 직선으로 맞춘다
    jt = {"measured": False}
    bot_x = [c for i, c in enumerate(cols) if raw_ends[i] >= 0 and raw_ends[i] < h - 1]
    bot_y = [raw_ends[i] for i, c in enumerate(cols) if raw_ends[i] >= 0 and raw_ends[i] < h - 1]
    seam_w = float(max(seam_x) - min(seam_x)) if len(seam_x) >= 2 else 0.0
    if yellow_car and len(bot_y) >= MIN_VALID:            # 12/14: 위와 같은 이유 (센서 블록에 가린 가운데 열 제외)
        ylow = float(np.percentile(bot_y, 75))
        keep = [k for k, yv in enumerate(bot_y) if yv >= ylow - ytol]
        if len(keep) >= MIN_VALID:
            bot_x, bot_y = [bot_x[k] for k in keep], [bot_y[k] for k in keep]
    if len(bot_x) >= MIN_VALID and seam_w > 0:
        ab_, bb_ = _fit_line(bot_x, bot_y)
        kb = np.abs(np.asarray(bot_y, float) - (ab_ * np.asarray(bot_x, float) + bb_)) <= 3.0
        bx_in = np.asarray(bot_x)[kb]
        if kb.sum() >= MIN_VALID and (bx_in.max() - bx_in.min()) >= JIG_TILT_MIN_SPAN * seam_w:
            jt = {"measured": True, "rel": float(a - ab_), "bot_line": (float(ab_), float(bb_)), "width_px": seam_w}
    occl = occl | np.r_[False, occl[:-1]] | np.r_[occl[1:], False]   # 가린 곳의 바로 옆 측정선도 제외 (타이어 가장자리)

    # 차 없음 판정 (빈 지그): 노란 구간 위쪽 띠에 색 있는 재질이 거의 없고,
    # 노란 구간이 ROI 맨 위까지 이어지지도 않을 때 (노란 차는 노란색이 ROI 위쪽까지 이어짐)
    rt = raw_tops[raw_tops >= 0]
    touch = float((rt <= 2).mean()) if rt.size else 0.0
    band_h = int(round((3.2 * plate_mm + 20.0) * ppm_hint))
    ytop = int(np.median(rt)) if rt.size else 0
    band = body[max(0, ytop - band_h):max(0, ytop - 2), :]
    if yellow_car:
        # 12/11 노란 차: 노란 구간 윗끝은 차 지붕이라 그 위는 배경뿐 -> 지그 윗선 위 차 높이(75mm, 측면 기울어짐 여유 10%) 범위를 본다
        ybase = int(round(float(np.median(a * cols + b))))
        band = body[max(0, ybase - int(round(0.9 * CAR_H_MM * ppm_hint))):max(0, ybase - int(round(ytol))), :]
    fill = float(band.mean()) if band.size else 0.0
    if touch < 0.2 and fill < NOCAR_FILL:
        res.update(verdict="NOCAR", reason="차량 없음 (지그 위에 차체/하판이 보이지 않음)",
                   fill=round(fill, 3), touch=round(touch, 2))
        return res, _overlay(bgr, roi, [], (a, b), res)

    # 지그 색(H). 하판이 지그와 같은 노란색이라 붙어 보이면, 상판 아랫선은 '지그색이 끝나는 곳'으로 찾는다
    jig_hue = float(np.median(H[jig])) if jig.any() else float(sum(JIG_H) / 2.0)

    # 차체 기준 밝기
    vref = float(np.median(V[body & ~jig])) if (body & ~jig).any() else 180.0
    plate_px = plate_mm * ppm_hint
    # 틈은 하판 위에서 시작한다. 상판이 들리면 하판 '윗면'까지 보여서 하판이 두껍게 찍히므로
    # 틈이 시작될 수 있는 높이를 하판 두께의 3.2배까지 넉넉히 잡는다.
    # 틈 탐색 시작은 지그 윗선 바로 위(3px)부터: 하판이 지그와 같은 노란색이면 노란 덩어리 윗선 = 하판 윗선이라
    # 틈이 곧바로 시작되기 때문. (하판이 다른 색이면 그 3px~하판 두께 구간은 재질이라 틈으로 안 잡힘)
    s_lo, s_hi = 3, int(3.2 * plate_px)
    gap_max = int(round(20.0 * ppm_hint))         # 20mm 이상은 '측정 범위 초과'로 NG 처리

    # 2) 측정선별 캘리퍼 (반치폭: 차체 밝기와 틈 최저 밝기의 중간값보다 어두운 구간의 길이)
    lines = []
    for i, c in enumerate(cols):
        yb = int(round(a * c + b))
        rec = {"x": int(c + x0), "yb": yb + y0, "valid": False}
        if occl[i] or yb - s_hi - 8 < 0:
            rec["why"] = "가림(바퀴 등)" if occl[i] else "ROI 위쪽 여유 부족 (ROI 를 위로 넓히세요)"
            lines.append(rec)
            continue
        sl = slice(max(0, yb - s_hi - gap_max), yb)
        prof = V[sl, c][::-1]                            # 아래(지그 윗선)에서 위로
        colored = body[sl, c][::-1]
        # 밝기 기준은 측정선마다 그 자리 재질(색 있는 픽셀)의 밝기. 초록처럼 원래 어두운 차체를 틈으로 오인하지 않게 함
        vloc = float(np.percentile(prof[colored], 75)) if colored.sum() >= 5 else vref   # 틈 속 어두운 색 픽셀에 끌려 내려가지 않게 상위값
        mat = colored & (prof >= DARK_RATIO * vloc)     # 색 있는 밝은 재질 (상판/하판)
        gapm = ~mat                                       # 틈 = 어둡거나 색이 없는 것 (배경, 안쪽 축, 받침 핀)
        hue = H[sl, c][::-1]
        # 상판 아랫선 높이 (색 경계). 뚫린 틈이 확인되면 아래에서 틈 윗끝으로 바꾼다
        if yellow_car:                                   # 12/11 노란 차: 색 경계가 없으므로 상판 아랫선(색)은 재지 않는다 (틈은 어둠으로만)
            rec["ht_ref"] = SEAM_PX
            rec["ht"] = None
        elif plate_merged:                               # 기준선 = 하판 윗선. 정상이면 상판이 바로 위 (이음선 그림자 SEAM_PX 만큼)
            rec["ht_ref"] = SEAM_PX
            rec["ht"] = _top_edge(colored, mat, hue, 0, jig_hue, s_hi)
        else:                                            # 하판이 따로 보임. 정상이면 상판이 하판 두께만큼 위
            pk0 = colored[1:5]
            rec["ht_ref"] = float(plate_px) + SEAM_PX    # 하판 두께 + 이음선 그림자 (12/7 빨간 차 실측: 하판 윗선까지 15~16px)
            rec["ht"] = (_top_edge(colored, mat, hue, s_lo, float(np.median(hue[1:5][pk0])), s_hi)
                         if pk0.sum() >= 2 else None)
        shade = (_shade_band(prof, mat, vloc, s_hi, max(4, int(round(SHADE_MIN_MM * ppm_hint))))
                 if plate_merged else None)              # 12/14: 노란 하판에서 그늘진 틈
        hits = np.flatnonzero(gapm[s_lo:s_hi])
        if hits.size == 0:                               # 틈 없음 = 정상 (하판-상판 밀착)
            if shade is not None:
                lo_, hi_ = shade
                rec.update(valid=True, gap_px=hi_ - lo_ + 1, ybot=yb + y0 - lo_, ytop=yb + y0 - hi_, ht=None,
                           ht_ref=0.0, note="그늘진 틈(노란 하판)")   # 그늘 경계는 흐려서 상판 기울기 계산에는 안 씀
                lines.append(rec)
                continue
            rec.update(valid=True, gap_px=0, ytop=yb + y0 - s_lo)
            lines.append(rec)
            continue
        # 지그-하판 경계의 얇은 반사선(밑에서 6px 이내, 3px 이하)은 틈이 아니므로 건너뛰고 그 위의 구간을 본다
        lo = hi = -1
        k = 0
        while k < hits.size:
            j0 = s_lo + int(hits[k])
            a0 = j0
            while a0 > 0 and gapm[a0 - 1]:
                a0 -= 1
            b0 = j0
            while b0 + 1 < len(prof) and gapm[b0 + 1]:
                b0 += 1
            if b0 - a0 + 1 <= 3 and a0 < 6:
                k = int(np.searchsorted(hits, b0 - s_lo + 1))
                continue
            lo, hi = a0, b0
            break
        if lo < 0:                                       # 반사선뿐 = 틈 없음
            rec.update(valid=True, gap_px=0, ytop=yb + y0 - s_lo)
            lines.append(rec)
            continue
        # 가장자리 보정(반치폭): 틈 최저 밝기와 '틈 바로 위아래' 밝기의 중간값보다 어두운 번진 픽셀까지 포함.
        # (차 전체 밝기를 쓰면 초록처럼 원래 어두운 차체까지 틈으로 번진다)
        vmin = float(prof[lo:hi + 1].min())
        # 위아래 15px 안의 '재질' 픽셀 밝기 상위값(75%). 틈 속 그림자 그라데이션에 끌려 내려가지 않게 함
        nb = []
        for s_, e_ in ((max(0, lo - 15), lo), (hi + 1, min(len(prof), hi + 16))):
            seg = prof[s_:e_][mat[s_:e_]]
            if seg.size:
                nb.append(float(np.percentile(seg, 75)))
        vnb = max(min(nb), vmin) if nb else vloc
        # 진짜 틈은 '뚫려 보이는' 곳이라 위아래 재질보다 확실히 어둡거나(60% 미만), 색이 없다(배경/축/핀).
        # 밀착된 이음선의 얇은 그림자선(예: 초록-빨강 경계의 갈색 번짐)은 여기서 걸러 틈 0 으로 본다.
        is_dark = vmin < 0.6 * vnb
        is_nocolor = colored[lo:hi + 1].mean() < 0.5
        if not (is_dark or is_nocolor):
            if shade is not None:                        # 12/14: 노란 하판에서 그늘진 틈
                lo_, hi_ = shade
                rec.update(valid=True, gap_px=hi_ - lo_ + 1, ybot=yb + y0 - lo_, ytop=yb + y0 - hi_, ht=None,
                           ht_ref=0.0, note="그늘진 틈(노란 하판)")   # 그늘 경계는 흐려서 상판 기울기 계산에는 안 씀
                lines.append(rec)
                continue
            rec.update(valid=True, gap_px=0, ytop=yb + y0 - s_lo, note="그림자선(밀착)")
            lines.append(rec)
            continue
        half = (vmin + vnb) / 2.0
        while lo > 0 and prof[lo - 1] < half:
            lo -= 1
        while hi + 1 < len(prof) and prof[hi + 1] < half:
            hi += 1
        g = hi - lo + 1
        # 진짜 틈이면 바로 위(상판)와 바로 아래(하판)가 모두 색 있는 재질이어야 한다.
        # 타이어/배경/차 가장자리의 어두운 곳은 위나 아래가 재질이 아니므로 제외.
        above = mat[hi + 1:hi + 5]
        below = mat[max(0, lo - 4):lo]
        if g >= gap_max or above.size < 3 or above.mean() < 0.75 or below.size < 3 or below.mean() < 0.75:
            rec["why"] = "경계(바퀴/차 가장자리)"
            lines.append(rec)
            continue
        # 이음선 틈이면 바로 아래가 '하판'(지그 윗선 바로 위 색)이어야 한다.
        # 아래가 다른 색(예: 초록 차체)이면 문 아래 홈 같은 차체의 선이므로 이음선은 닫혀 있는 것(틈 0)으로 본다.
        pk = colored[1:5]
        bk = colored[max(0, lo - 4):lo]
        if pk.sum() >= 2 and bk.sum() >= 2:
            dh = abs(float(np.median(hue[1:5][pk])) - float(np.median(hue[max(0, lo - 4):lo][bk])))
            if min(dh, 180 - dh) > 12:
                rec.update(valid=True, gap_px=0, ytop=yb + y0 - s_lo, note="차체의 선(이음선 아님)")
                lines.append(rec)
                continue
        rec.update(valid=True, gap_px=g, ybot=yb + y0 - lo, ytop=yb + y0 - hi, ht=hi + 1,
                   ht_ref=0.0 if plate_merged else float(plate_px))   # 뚫린 틈은 반값 경계로 잰 값이라 그림자 보정 없음
        lines.append(rec)

    # 바퀴 아치 가장자리 제외: 바퀴가 없는 아치 안쪽(그늘진 하판/안쪽 부품)은 위아래가 재질이라 틈처럼 보이지만
    # 틈 윗끝이 아치 곡선을 따라 급하게 변한다. 이웃한 '틈 있는' 측정선과 비교해 기울기가 ARCH_SLOPE 를 넘으면 제외.
    gl = [i for i, r in enumerate(lines) if r["valid"] and r.get("gap_px", 0) > 0]
    arch = set()
    for k, i in enumerate(gl):
        for j in (gl[k - 1] if k > 0 else None, gl[k + 1] if k + 1 < len(gl) else None):
            if j is None or abs(j - i) > 1:
                continue
            dx = abs(lines[j]["x"] - lines[i]["x"])
            if dx and abs(lines[j]["ytop"] - lines[i]["ytop"]) / dx > ARCH_SLOPE:
                arch.add(i)
    for i in arch:
        lines[i]["valid"], lines[i]["why"] = False, "바퀴 아치 가장자리"

    # 연속된 유효 구간의 양 끝 측정선은 제외 (차체 모서리 그림자·바퀴 가장자리가 섞이기 쉬움)
    flags = [r["valid"] for r in lines]
    for r in lines:
        r["pre_valid"] = r["valid"]                       # 상판 들뜸 검사의 끝단 범위(차 전체 이음선)용
    n = len(lines)
    for i, r in enumerate(lines):
        near_end = any(not (0 <= j < n and flags[j]) for j in (i - 2, i - 1, i + 1, i + 2))
        if flags[i] and near_end:
            r["valid"], r["why"] = False, "구간 끝(모서리)"

    valid = [r for r in lines if r["valid"]]
    if len(valid) < MIN_VALID:
        res.update(verdict="ERR", reason=f"유효 측정선 {len(valid)}개 (최소 {MIN_VALID}) - ROI/조명 확인")
        return res, _overlay(bgr, roi, lines, (a, b), res)

    # 3) 자: 카메라별 보정값 (정상품에서 하판 5mm = 12px 로 구한 값). 들뜬 차는 하판 윗면이 같이 보여
    #    하판 두께가 부풀려지므로 사진마다 다시 재지 않는다.
    ppm, ppm_src = ppm_hint, "카메라 보정값 (정상품 하판 두께 기준)"

    # 4) 이격 mm + 이웃 중앙값으로 다듬기
    g = np.array([r["gap_px"] for r in valid], float) / ppm
    gs = np.array([np.median(g[max(0, i - 2):i + 3]) for i in range(len(g))])
    for r, mm in zip(valid, gs):
        r["gap_mm"] = round(float(mm), 2)
    n_over = int((gs >= gap_ng_mm).sum())
    imax = int(np.argmax(gs))
    gap_ng = n_over >= min_cols

    # 5) 상판 들뜸(위치/기울기): 비스듬한 들뜸, 노랗게 보이는 틈, 바퀴에 가린 끝단 대응
    lift_lim = max(float(gap_ng_mm), LIFT_NG_MM)
    lift = _lift_check(lines, valid, ppm, plate_mm, lift_lim, seam_x) if lift_check else None
    lift_ng = lift is not None and not lift["ok"]

    # 6) 지그 기준 기울기: 정상 기준(tilt_ref)과의 차이 x 이음선 폭 = 차 양 끝 높이 차
    jt_ng = False
    if jt["measured"]:
        res.update(jig_rel_slope=round(jt["rel"], 5), jig_width_px=int(jt["width_px"]), jig_bot_line=list(jt["bot_line"]))
        jt_lim = max(float(gap_ng_mm), JIG_TILT_NG_MM)
        # 12/11: 바퀴에 가려 짧게 보여도 판정 제외하지 않고, 직선을 차 전체 길이로 연장해 양 끝 높이 차를 계산
        full_w = max(float(jt["width_px"]), float(JIG_TILT_FULL_W.get(view, 0)))
        ext_txt = (f", 보이는 이음선 {int(jt['width_px'])}px -> {int(full_w)}px 로 연장 계산"
                   if full_w > jt["width_px"] else "")
        if tilt_ref is not None:
            jt_mm = abs(jt["rel"] - float(tilt_ref)) * full_w / ppm
            res.update(jig_tilt_mm=round(float(jt_mm), 2), jig_tilt_ref=float(tilt_ref))
            jt_ng = jt_mm >= jt_lim
            res["jig_tilt_text"] = (f"지그 기준 기울기 {jt_mm:.2f}mm (정상 대비 양 끝 높이 차, 기준 {jt_lim:g}mm, "
                                    f"상대 기울기 {jt['rel']:+.4f} / 정상 {float(tilt_ref):+.4f}{ext_txt})")
        else:
            res["jig_tilt_text"] = (f"지그 기준 기울기: 정상 기울기 미저장 (현재 상대 기울기 {jt['rel']:+.4f}) "
                                    f"- 정상품을 올리고 [정상 기울기 저장]")
    else:
        res["jig_tilt_text"] = "지그 기준 기울기: 지그 아랫선을 찾지 못함 (ROI 가 지그 아랫선까지 들어가게 지정)"

    res.update(px_per_mm=round(ppm, 2), ppm_source=ppm_src, n_lines=len(lines), n_valid=len(valid),
               gap_max_mm=round(float(gs.max()), 2), gap_median_mm=round(float(np.median(gs)), 2),
               gap_max_x=valid[imax]["x"], n_over=n_over,
               verdict="NG" if (gap_ng or lift_ng or jt_ng) else "OK")
    if lift is not None:
        res.update(lift_measured=lift["measured"], lift_mm=lift["lift_mm"], tilt_mm=lift["tilt_mm"],
                   lift_pts=lift["n_pts"], lift_text=lift["text"])
        if lift["measured"]:
            res.update(lift_left_mm=lift["h_left_mm"], lift_right_mm=lift["h_right_mm"],
                       lift_x=[lift["x_left"], lift["x_right"]], lift_line=list(lift["line"]))
    why = []
    if gap_ng:
        why.append(f"최대 이격 {res['gap_max_mm']}mm (x={res['gap_max_x']}) >= {gap_ng_mm}mm, {n_over}개 측정선")
    if jt_ng:
        why.append(f"지그 기준 기울기 {res['jig_tilt_mm']}mm (기준 {jt_lim:g}mm)")
    if lift_ng:
        why.append(f"상판 들뜸 {lift['lift_mm']}mm / 기울기 {lift['tilt_mm']}mm (기준 {lift_lim:g}mm)")
    res["reason"] = ", ".join(why) if why else f"최대 이격 {res['gap_max_mm']}mm < {gap_ng_mm}mm"
    # 판정 항목 (short_reasons / 화면이 읽는 형식)
    res["checks"] = [
        {"name": "기준 초과 측정선", "value": n_over, "limit": max(0, min_cols - 1), "unit": "개",
         "ok": n_over < min_cols,
         "text": f"기준({gap_ng_mm:g}mm) 초과 측정선 {n_over}/{len(valid)}개" + (f" >= {min_cols}개" if n_over >= min_cols else "")},
        {"name": "최대 이격", "value": res["gap_max_mm"], "limit": gap_ng_mm, "unit": "mm",
         "ok": res["gap_max_mm"] < gap_ng_mm or n_over < min_cols,
         "text": f"최대 이격 {res['gap_max_mm']:g}mm (기준 {gap_ng_mm:g}mm)"},
    ]
    if "jig_tilt_mm" in res:
        res["checks"].append(
            {"name": "지그 기준 기울기", "value": res["jig_tilt_mm"], "limit": max(float(gap_ng_mm), JIG_TILT_NG_MM), "unit": "mm",
             "ok": not jt_ng, "text": res["jig_tilt_text"]})
    if lift is not None and lift["measured"]:
        res["checks"] += [
            {"name": "상판 들뜸", "value": lift["lift_mm"], "limit": lift_lim, "unit": "mm",
             "ok": lift["lift_mm"] < lift_lim or not LIFT_ABS_JUDGE,
             "text": f"상판 들뜸(끝단 추정) {lift['lift_mm']:g}mm "
                     + (f"(기준 {lift_lim:g}mm)" if LIFT_ABS_JUDGE else "(표시만, 판정은 기울기로)")},
            {"name": "상판 기울기", "value": lift["tilt_mm"], "limit": lift_lim, "unit": "mm",
             "ok": lift["tilt_mm"] < lift_lim,
             "text": f"상판 기울기(양 끝 높이 차) {lift['tilt_mm']:g}mm (기준 {lift_lim:g}mm)"},
        ]
    res["fail_reasons"] = [c["text"] for c in res["checks"] if not c["ok"]]
    return res, _overlay(bgr, roi, lines, (a, b), res)


def _overlay(bgr, roi, lines, line_ab, res):
    vis = bgr.copy()
    x0, y0, w, h = [int(v) for v in roi]
    cv2.rectangle(vis, (x0, y0), (x0 + w, y0 + h), (255, 255, 0), 1)
    if line_ab is not None:
        a, b = line_ab
        cv2.line(vis, (x0, int(y0 + b)), (x0 + w, int(y0 + a * w + b)), (0, 255, 255), 1)
    lim = res.get("limit_mm", GAP_NG_MM)
    for r in lines:
        x, yb = r["x"], r["yb"]
        if not r["valid"]:
            cv2.line(vis, (x, yb - 6), (x, yb + 2), (140, 140, 140), 1)
            continue
        if r.get("gap_px", 0) > 0:
            col = (0, 0, 255) if r.get("gap_mm", 0) >= lim else (0, 200, 255)
            cv2.line(vis, (x, r["ybot"]), (x, r["ytop"]), col, 3)
        else:
            cv2.line(vis, (x, yb), (x, yb - 4), (0, 200, 0), 2)
        if r.get("ht") is not None:                       # 상판 아랫선 측정점 (자홍색 점)
            cv2.circle(vis, (x, yb - int(r["ht"])), 1, (255, 0, 255), -1)
    if res.get("jig_bot_line") is not None:             # 지그 아랫선 맞춤 직선 (주황)
        ab_, bb_ = res["jig_bot_line"]
        cv2.line(vis, (x0, int(y0 + bb_)), (x0 + w, int(y0 + ab_ * w + bb_)), (0, 128, 255), 1)
    if line_ab is not None and res.get("lift_line"):     # 상판 아랫선 맞춤 직선 (끝단 외삽 포함, 자홍색)
        a, b = line_ab
        ah, bh = res["lift_line"]
        pts = [(int(xx), int(round(y0 + a * (xx - x0) + b - (ah * xx + bh)))) for xx in res["lift_x"]]
        cv2.line(vis, pts[0], pts[1], (255, 0, 255), 1)
    v = res.get("verdict", "?")
    txt = f"{v}  max {res.get('gap_max_mm', '-')}mm  ({res.get('px_per_mm', '-')} px/mm)"
    if res.get("lift_measured"):
        txt += f"  lift {res['lift_mm']}mm tilt {res['tilt_mm']}mm"
    if "jig_tilt_mm" in res:
        txt += f"  jig {res['jig_tilt_mm']}mm"
    cv2.putText(vis, txt, (x0, max(25, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255) if v == "NG" else (0, 160, 0), 2)
    return vis


def main():
    ap = argparse.ArgumentParser(description="상/하판 이격 캘리퍼 측정")
    ap.add_argument("image")
    ap.add_argument("--view", choices=("side", "front"), default="side")
    ap.add_argument("--roi", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--plate_mm", type=float, default=PLATE_MM)
    ap.add_argument("--ng_mm", type=float, default=GAP_NG_MM)
    ap.add_argument("--out", default=None, help="overlay 저장 경로 (기본: 이미지이름_gap.png)")
    ap.add_argument("--ppm", type=float, default=None, help="px/mm (기본: 카메라별 PPM_HINT)")
    ap.add_argument("--no_lift", action="store_true", help="상판 들뜸(위치/기울기) 검사 끄기 (기존 판정과 비교용)")
    ap.add_argument("--tilt_ref", type=float, default=None, help="정상품의 지그 기준 상대 기울기 (GUI [정상 기울기 저장] 값)")
    a = ap.parse_args()
    res, ov = measure_gap(read_image(a.image), a.roi, a.view, a.plate_mm, a.ng_mm, ppm_hint=a.ppm,
                          lift_check=not a.no_lift, tilt_ref=a.tilt_ref)
    out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem + "_gap.png")
    write_image(out, ov)
    print(json.dumps(res, ensure_ascii=False))
    print("overlay:", out)


if __name__ == "__main__":
    main()
