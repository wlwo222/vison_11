"""
부품(보닛 / 차문 / 트렁크) 캘리퍼 검사 (2026-12-07 추가)

원리: 상하판 이격 검사와 같은 '캘리퍼' 방식. 측정선마다 명암 변화로 부품의 양 끝(이음선/윤곽)을 찾아
      '부품 길이(px)'를 재고, 정상품에서 저장한 기준 길이와 비교한다.
      재는 것이 '부품 자기 양 끝 사이 길이'라서 시작점(원점)을 따로 정할 필요가 없다.

  보닛
    상(up, 1차 카메라1, 앞면)      H: 세로 20줄, 보닛 아래 이음선 <-> 보닛 앞판 윗선 = 높이
                                    W: 가로 4줄,  보닛 왼쪽 이음선 <-> 오른쪽 이음선 = 폭
    좌/우(1차·2차 카메라2, 측면)   L: 가로 10줄, 보닛 앞 끝(배경 경계) <-> 앞유리 쪽 이음선 = 길이
  트렁크
    하(down, 2차 카메라1, 뒷면)    H/W: 보닛 앞면과 같은 방식 (트렁크 아래 이음선 <-> 트렁크 판 윗선, 좌우 이음선)
  차문
    좌/우(측면)                     H: 세로 8줄, 문 위 이음선 <-> 아래 이음선 = 높이 (앞쪽 대각 부분 포함)
                                    W: 가로 5줄, 문 앞 이음선 <-> 뒤 이음선 = 폭 (창문 아래 높이)

  경계는 Lab 명도(L)로 찾는다 -> 빨강/파랑 등 차 색과 무관.
  세로 위치의 원점은 '지그 아랫선'(노랑 -> 회색 기계부). 차 색과 무관하게 매 사진 ±0.5px 로 일정하다.

  판정: |길이 - 기준 길이| >= 허용치(mm) 인 측정선이 정해진 개수 이상이면 NG.
        측정선 절반 이상에서 부품을 못 찾으면 '없음/미검출' NG.
        기준이 저장되지 않은 부품·면은 값만 보여 주고 판정에 쓰지 않는다 (지그 기준 기울기 tilt_ref 와 같은 방식).
"""
import cv2
import numpy as np

SAT_MIN, VAL_MIN = 80, 60      # '색 있는 재질' (gap_caliper 와 같은 값)
BODY_DARK = 0.6                # 재질 밝기의 60% 미만이면 재질 아님 (배경, 창 안쪽 그늘)
SEAM_DIP = 6.0                 # 이음선: 양옆(±4px)보다 명도 L 이 6 이상 낮은 골짜기 (L 0~255)
EDGE_RUN = 3                   # 재질/배경이 이 px 이상 이어져야 경계로 인정
TOP_MIN = 8                    # 보닛 앞판 윗선은 이음선보다 최소 8px 위 (그보다 가까우면 이음선 그림자)
CLUSTER_PX = 4                 # 윗선 후보 묶기: 길이가 이 px 안이면 같은 선으로 본다
TOP_STEP = 15                  # 보닛 앞판 윗선: 명도 L 이 2px 사이에 15 이상 바뀌어야 경계로 인정
SIDE_SEAM_DIP = 4.5            # 측면 보닛 뒤 이음선 깊이 기준 (노란 차 윗줄은 5~6 으로 얕음)
SILH_SAT = 45                  # 차 윤곽(좌우 끝) 찾을 때 채도 기준
SILH_MIN_W = 100               # 차 윤곽 폭이 이보다 좁으면 그 줄은 버림 (차 폭 약 140~155px)
SILH_TRY = 4                   # 차 윤곽 줄을 못 찾으면 10px 씩 아래로 최대 3번 더 찾음
REF_WIN = 8                    # 기준 저장 후에는 기준 이음선 위치 ±8px 안에서만 찾는다 (차 놓인 위치 흔들림 흡수)
W_AGREE = 4.0         # 앞·뒷면 폭(W) 이음선: 이웃 줄 중앙값에서 이만큼(px) 넘게 벗어나면 다시 찾음 (12/8)
# 12/10: 측면 차 위치 따라가기.
#   차문 측정선(cols)·보닛 이음선 탐색창이 이미지 고정 좌표라, 차가 지그 위에서 앞뒤로 3mm(7px)만 밀리거나
#   로터리가 덜/더 돌아 차가 살짝 돌아가 있으면 차문 앞쪽 대각 이음선의 '다른 곳'을 재서(기울기 약 0.9px/px)
#   정상품도 높이 차 6px(2.5mm) 이상 -> NG 가 났다. (align_ref/left.png 를 가로로 8px 밀어 재현: 높이 초과 4/8줄 -> NG)
#   측면은 차문 앞·뒤 이음선(골짜기 깊이 20~80 으로 뚜렷)의 가운데 x 로 차 위치를 구해, 기준 대비 밀린 만큼
#   측정선과 탐색창을 같이 옮긴다. (카메라 위치 보정 align_frame 은 배경 기준이라 차가 밀린 것은 못 잡는다)
CAR_DX_MAX = 70.0     # 12/11 30 -> 70 (카메라가 옮겨져 차가 가로 30px 밀린 사진). 이보다 많이 밀리면(약 12mm) 차문 이음선을 잘못 잡았을 수 있으므로 옮기지 않는다
CAR_DX_MIN = 0.5      # 이보다 작은 이동은 무시
REF_WIN_WIDE = 20     # 12/10 밤: 차 위치를 모를 때(차문 불량 샘플) 보닛 이음선 탐색 폭 (기준 ±20px, 약 8mm)
# 12/11: 카메라가 옮겨져(세로 +156px) 차문 측정창(이미지 고정 좌표)이 차문 위쪽 창문/지붕을 봐서 차문 이음선을 13개 중 1~3개만 찾음.
#   차문 측정창의 세로 좌표를 '지그 아랫선' 기준으로 따라가게 한다 (보닛 측면은 원래 지그 기준).
#   jb0 = 차문 설정을 만든 사진(align_ref)에서의 지그 아랫선 y (x = x_c0 위치). 12/10 정렬된 사진 20여 장 실측 463~464.
#   가로는 차문 앞·뒤 이음선으로 차 위치를 구할 때 탐색창을 양쪽으로 CAR_FIND_PAD 만큼 넓혀 찾는다.
CAR_FIND_PAD = 50
SEAM_AGREE = 3.0      # 12/10 저녁: 측면 보닛 이음선이 이웃 줄(기준 대비 차이의 중앙값)에서 이만큼(px) 넘게 벗어나면 다시 찾음

# 기본 설정 (2026-12-07 학원 카메라, 1280x720).
#   front/side 의 *_dy 값은 '지그 아랫선 위로 몇 px' (클수록 위). box(차문)는 이미지 절대 좌표 (넓은 탐색 구간).
DEFAULT = {
    "enabled": True,
    "tol_front_mm": 10.0,      # 12/10 저녁 6.0 -> 10.0 (1cm 차이 = 불량). 12/10 2.5 -> 6.0 (불량 샘플은 크게 만듦, 정상품 최대 4.4mm 오차 흡수). 앞·뒷면 허용치 (1px ≈ 0.36mm -> 약 7px). 12/7 저녁 2.0 -> 2.5 (민감도 완화)
    "tol_side_mm": 10.0,       # 12/10 저녁 6.0 -> 10.0. 12/10 2.5 -> 6.0. 측면 허용치 (1px ≈ 0.42mm -> 약 6px). 12/7 저녁 1.5 -> 2.0, 12/8 2.0 -> 2.5 (차가 살짝 돌아가도 OK)
    "min_lines": 3,            # 허용치 넘은 측정선이 이 개수 이상이면 NG (W 처럼 줄이 적은 항목은 2개)
    "off": [],                 # 검사하지 않을 부품 이름 (예: ["trunk"])
}

PARTS = {
    "hood": {"name": "보닛", "tag": "HOOD", "views": {
        "up": {"type": "front", "x_mid": 735, "silh_dy": 160, "top_pick": "near", "top_step": 8,
               "seam_dy": [115, 165], "top_dy": 200, "n_h": 20, "h_frac": [0.2, 0.8],
               "w_frac": [0.25, 0.4, 0.55, 0.7], "w_win": 0.3},
        # 12/11 오후: 좌/우 카메라를 수평으로 옮겨(차 지붕까지 다 보이게) 위에서 내려다보던 보닛 윗면이 측면에서 안 보인다.
        #   측면 보닛 길이(앞 끝 <-> 앞유리 쪽 이음선)를 잴 수 없으므로 보닛은 앞면(카메라1) 에서만 검사한다.
        #   (예전 위치 설정: left x_out 330 / x_in 560 / seam_x [545,600], right x_out 1120 / x_in 950 / seam_x [845,925], rows_dy [268,306])
    }},
    "trunk": {"name": "트렁크", "tag": "TRUNK", "views": {
        "down": {"type": "front", "x_mid": 737, "silh_dy": 160,
                 "seam_dy": [115, 165], "top_dy": 250, "n_h": 20, "h_frac": [0.2, 0.8],   # 12/11: top_dy 235->250 (트렁크 진짜 윗끝 y≈145 가 범위 밖이라 노란 차에서 아래 꺾임을 잡음)
                 "w_frac": [0.25, 0.4, 0.55, 0.7], "w_win": 0.3},
    }},
    "door": {"name": "차문", "tag": "DOOR", "views": {
        # 12/11 오후 새 카메라 위치(수평, 차 전체가 보임) 실측 (빨간 정상 차):
        # 좌측(1차): 문 앞 이음선 x≈601~604, 뒤 x≈845~852, 위 y≈107(뒤쪽)~182(x650, 앞쪽 대각), 아래 y≈380~382, 지그 아랫선 y≈534
        "left": {"type": "box", "cols": [630, 658, 686, 714, 742, 770, 798, 825],
                 "top_y": [70, 250], "bot_y": [355, 405],
                 "rows": [200, 240, 280, 320, 355], "front_x": [575, 635], "rear_x": [815, 880],
                 "x_c0": 725.3, "jb0": 534.3},
        # 우측(2차): 문 앞 이음선 x≈576~580, 뒤 x≈821~826, 위 y≈107(앞쪽)~200(x800, 뒤쪽 대각), 아래 y≈378~381, 지그 아랫선 y≈535
        "right": {"type": "box", "cols": [602, 630, 658, 686, 714, 742, 770, 798],
                  "top_y": [70, 250], "bot_y": [355, 405],
                  "rows": [200, 240, 280, 320, 355], "front_x": [550, 610], "rear_x": [795, 855],
                  "x_c0": 700.5, "jb0": 534.8},
        # (예전 위치 설정, 12/10: left cols 665~835 top_y [100,238] bot_y [330,362] rows 235~315 front_x [612,672] rear_x [822,884]
        #  x_c0 750.5 jb0 463 / right cols 650~805 top_y [110,238] bot_y [335,370] front_x [592,652] rear_x [802,870] x_c0 725.2 jb0 464)
    }},
}


# ---------------- 12/10: 측면 차 위치 (차문 앞·뒤 이음선 가운데) ----------------
def _door_cfg(view, cfg=None):
    """이 면의 차문 설정 (설정 파일 parts_views 가 있으면 그것, x_c0 가 없으면 기본값에서 채움). 차문이 없는 면이면 None."""
    base = PARTS["door"]["views"].get(view)
    pv = ((cfg or {}).get("parts_views") or {}).get("door") or {}
    vc = pv.get(view) or base
    if vc is None:
        return None
    for k in ("x_c0", "jb0"):
        if k not in vc and base is not None and k in base:
            vc = {**vc, k: base[k]}
    return vc


def _door_dy(gap_res, dcfg):
    """12/11: 차문 설정을 만든 사진 대비 지그 아랫선이 세로로 밀린 양(px). 모르면 0."""
    if not dcfg or gap_res is None or "jb0" not in dcfg or "x_c0" not in dcfg:
        return 0.0
    jb = _jig_bottom(gap_res, dcfg["x_c0"])
    if jb is None:
        return 0.0
    dy = float(jb) - float(dcfg["jb0"])
    return dy if abs(dy) >= 1.0 else 0.0


def _shift_box_y(vc, dy):
    """차문 설정의 세로 좌표(위/아래 이음선 탐색창, 가로 측정선 rows)를 dy 만큼 옮긴 사본."""
    if not dy:
        return vc
    return {**vc, "top_y": [y + dy for y in vc["top_y"]], "bot_y": [y + dy for y in vc["bot_y"]],
            "rows": [int(round(y + dy)) for y in vc["rows"]]}


def _door_center(L, dcfg):
    """차문 앞·뒤 이음선 가운데 x (줄별 가운데의 중앙값). 절반 넘게 못 찾으면 None.
    탐색창(60px)을 양쪽으로 CAR_FIND_PAD 만큼 넓혀 가장 깊은 골짜기를 찾으므로 차가 ±70px 밀려도 찾는다."""
    f0, f1 = dcfg["front_x"][0] - CAR_FIND_PAD, dcfg["front_x"][1] + CAR_FIND_PAD
    r0, r1 = dcfg["rear_x"][0] - CAR_FIND_PAD, dcfg["rear_x"][1] + CAR_FIND_PAD
    cs = []
    for y in dcfg["rows"]:
        if not 0 <= int(y) < L.shape[0]:
            continue
        row = L[int(y)]
        xa, xb = _seam_in(row, f0, f1), _seam_in(row, r0, r1)
        if xa is not None and xb is not None:
            cs.append(0.5 * (xa + xb))
    if len(cs) < max(3, len(dcfg["rows"]) // 2 + 1):
        return None
    return float(np.median(cs))


def car_center(L, view, cfg=None, img_cache=None, gap_res=None):
    """측면(left/right) 사진에서 차 위치 x. 차문이 없는 면이거나 못 찾으면 None. img_cache 에 한 번만 계산."""
    if img_cache is not None and "car_c" in img_cache:
        return img_cache["car_c"]
    dcfg = _door_cfg(view, cfg)
    if dcfg is not None:
        dcfg = _shift_box_y(dcfg, _door_dy(gap_res, dcfg))
    c = _door_center(L, dcfg) if dcfg is not None and dcfg.get("type") == "box" else None
    if img_cache is not None:
        img_cache["car_c"] = c
    return c


def _car_dx(c, ref, x_c0):
    """기준 대비 차가 가로로 밀린 양(px). 기준에 저장된 차 위치(x_c)가 있으면 그것, 없으면 설정의 x_c0 와 비교.
    반환 (dx, 메모). 위치를 못 구했거나 한도를 넘으면 dx=0 (예전처럼 고정 좌표)."""
    if c is None:
        return 0.0, "차 위치 못 찾음 (고정 좌표로 검사)"
    c_ref = (ref or {}).get("x_c") if isinstance(ref, dict) else None
    if not isinstance(c_ref, (int, float)):
        c_ref = x_c0
    if not isinstance(c_ref, (int, float)):
        return 0.0, None
    dx = float(c) - float(c_ref)
    if abs(dx) > CAR_DX_MAX:
        return 0.0, f"차 위치가 기준보다 {dx:+.0f}px 밀림 (보정 한도 {CAR_DX_MAX:g}px 초과, 고정 좌표로 검사)"
    if abs(dx) < CAR_DX_MIN:
        return 0.0, None
    return dx, f"차 위치 보정 {dx:+.1f}px"


def _shift_box_cfg(vc, dx):
    """차문 설정의 가로 좌표(측정선 cols, 앞/뒤 이음선 탐색창)를 dx 만큼 옮긴 사본."""
    if not dx:
        return vc
    return {**vc, "cols": [int(round(x + dx)) for x in vc["cols"]],
            "front_x": [x + dx for x in vc["front_x"]], "rear_x": [x + dx for x in vc["rear_x"]]}


def _hsv(bgr):
    """채도 S, 밝기 V(HSV), 명도 L(Lab). 이음선·보닛 윗선은 L 로 찾는다 (빨강/파랑 등 차 색과 무관하게 명암만 봄)."""
    b = cv2.GaussianBlur(bgr, (3, 3), 0)
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)
    return hsv[..., 1].astype(float), hsv[..., 2].astype(float), lab[..., 0].astype(float)


def _jig_bottom(gap_res, x):
    """지그 아랫선 y (전체 이미지 좌표). 못 찾았으면 None."""
    jb = gap_res.get("jig_bot_line")
    roi = gap_res.get("roi")
    if roi is None:
        return None
    x0, y0 = roi[0], roi[1]
    if gap_res.get("jig_color") == "white":
        # 12/14: 흰 지그는 아래 은색 실린더와 밝기가 비슷하고 ROI 아래로 잘리기도 해서 아랫선이 부정확하다
        #   (16:31 좌측: 실제 573 인데 541 로 잡혀 차문 탐색창이 7px 내려가 아래 차체 이음선을 잡음 -> 차문 모양 오판).
        #   흰 지그 윗선(색 있는 차 <-> 흰 지그, 항상 선명) + 지그 높이로 쓴다.
        jb = None
    if jb is None:
        # 12/10: 백(뒷면)은 지그 아래 검은 센서 블록이 지그 아랫선 가운데를 가려 가끔 못 찾는다 (13/33 프레임 '측정 불가').
        # 그때는 지그 윗선(기준선) + 지그 높이로 아랫선 위치를 대신 쓴다.
        bl, jh = gap_res.get("base_line"), gap_res.get("jig_h")
        if bl is None or jh is None:
            return None
        return float(y0 + bl[0] * (x - x0) + bl[1] + jh)
    return float(y0 + jb[0] * (x - x0) + jb[1])


def _first_run(mask, start, step, n_run=EDGE_RUN, stop=None):
    """start 에서 step(+1/-1) 방향으로 가며 mask 가 n_run 개 연속 True 인 첫 위치. 없으면 None."""
    n = len(mask)
    stop = (n if step > 0 else -1) if stop is None else stop
    k = start
    while (k < stop if step > 0 else k > stop):
        ok = True
        for j in range(n_run):
            kk = k + j * step
            if not (0 <= kk < n) or not mask[kk]:
                ok = False
                break
        if ok:
            return k
        k += step
    return None


def _seam_in(prof, lo, hi, reach=4, min_dip=None):
    """prof[lo:hi] 에서 '주변(±reach px)보다 가장 깊게 어두운 곳' = 이음선. 깊이가 SEAM_DIP 미만이면 None.
    (측면 보닛 뒤 이음선은 앞쪽이 완만하게 어두워지는 계단 모양이라(노란 차) ±4px 로는 깊이가 4 정도밖에 안 나와 reach=8 사용)
    (밝기 자체가 아니라 주변 대비 골짜기 깊이를 보므로 차 색·조명에 덜 민감. sub-pixel: 3점 포물선)"""
    lo, hi = max(reach + 1, int(lo)), min(len(prof) - reach - 1, int(hi))
    if hi - lo < 3:
        return None
    best, i = -1.0, -1
    for k in range(lo, hi):
        left, right = float(prof[k - reach:k].max()), float(prof[k + 1:k + 1 + reach].max())
        dip = min(left, right) - float(prof[k])          # 양쪽 모두보다 어두워야 골짜기
        if dip > best:
            best, i = dip, k
    if best < (SEAM_DIP if min_dip is None else min_dip):
        return None
    y0_, y1_, y2_ = float(prof[i - 1]), float(prof[i]), float(prof[i + 1])
    den = y0_ - 2 * y1_ + y2_
    off = 0.5 * (y0_ - y2_) / den if den > 1e-6 else 0.0
    return i + float(np.clip(off, -0.5, 0.5))


def _body_mask(S, V, vref):
    return (S >= SAT_MIN) & (V >= max(VAL_MIN, BODY_DARK * vref))


# ---------------- 앞면 ----------------
def _measure_front(S, V, L, jb, cfg, ref):
    xm = int(cfg["x_mid"])
    # 차 윤곽(좌우 끝)을 찾는 줄. 색에 따라 판 윗면이 반사로 흐리게(채도 낮게) 보일 수 있어 (예: 초록 차 보닛 윗면)
    # 기본 높이에서 못 찾으면 10px 씩 아래(차 앞면 쪽)로 내려가며 다시 찾는다.
    body_row = None
    for k in range(SILH_TRY):
        y_s = int(round(jb - cfg["silh_dy"] + 10 * k))
        vref = float(np.percentile(V[y_s, max(0, xm - 40):xm + 40], 75))
        # 윤곽용은 채도 기준을 낮춘다 (배경 채도 15~30, 반사된 초록 보닛 윗면 60~80 → SAT_MIN 80 이면 프레임마다 폭이 들쭉날쭉)
        row = (S[y_s] >= SILH_SAT) & (V[y_s] >= max(VAL_MIN, BODY_DARK * vref))
        if row[xm]:
            a_ = b_ = xm
            while a_ > 0 and row[a_ - 1]:
                a_ -= 1
            while b_ + 1 < len(row) and row[b_ + 1]:
                b_ += 1
            if b_ - a_ >= SILH_MIN_W:                       # 폭이 너무 좁으면(얼룩만 잡힘) 다음 줄
                body_row = row
                break
    if body_row is None:
        return None, "부품 높이에서 차체를 찾지 못함 (없음/차 위치 확인)"
    xl = xm
    while xl > 0 and body_row[xl - 1]:
        xl -= 1
    xr = xm
    while xr + 1 < len(body_row) and body_row[xr + 1]:
        xr += 1
    w = xr - xl
    if w < 40:
        return None, f"차 폭이 너무 좁음 ({w}px)"
    out = {"silh": [xl, xr], "H": [], "W": []}
    top_step = float(cfg.get("top_step", TOP_STEP))       # 부품별로 다르게 (보닛 앞판 꺾임은 노출이 어두우면 13~17 로 약함)
    # H: 세로 측정선
    f0, f1 = cfg["h_frac"]
    xs = np.linspace(xl + f0 * w, xl + f1 * w, int(cfg["n_h"])).round().astype(int)
    for i, x in enumerate(xs):
        col_l = L[:, x]
        if ref and ref.get("H_seam") and ref["H_seam"][i] is not None:
            lo, hi = ref["H_seam"][i] - REF_WIN, ref["H_seam"][i] + REF_WIN
        else:
            lo, hi = jb - cfg["seam_dy"][1], jb - cfg["seam_dy"][0]
        ys = _seam_in(col_l, lo, hi)
        if ys is None:
            out["H"].append({"x": int(x), "ok": False, "why": "아래 이음선 없음"})
            continue
        # 윗선 후보: 이음선에서 위로 올라가며 명도 L 이 크게 바뀌는 곳을 '모두' 모은다.
        # (보닛·트렁크 판 윗면은 비스듬히 보여 밝기 띠가 하나 더 생기므로, 측정선마다 다른 띠를 고르면 길이가 뒤섞인다.
        #  어느 띠가 진짜 윗선인지는 2단계에서 '모든 측정선이 같은 높이'인 쪽으로 고른다)
        yi = int(round(ys))
        y_hi = int(round(jb - cfg["top_dy"]))
        cand, y = [], yi - TOP_MIN
        while y > max(y_hi, 3):
            gval = abs(float(col_l[y - 2]) - float(col_l[y + 1]))
            if gval >= top_step:
                yb_, gb_ = y, gval                         # 이어지는 구간에서 가장 가파른 곳 하나만
                while y > max(y_hi, 3) and abs(float(col_l[y - 2]) - float(col_l[y + 1])) >= top_step:
                    gg = abs(float(col_l[y - 2]) - float(col_l[y + 1]))
                    if gg > gb_:
                        yb_, gb_ = y, gg
                    y -= 1
                cand.append(yb_)
            y -= 1
        if not cand:
            out["H"].append({"x": int(x), "ok": False, "why": "윗선 없음"})
            continue
        out["H"].append({"x": int(x), "ok": True, "y_seam": float(ys), "cand": cand, "col": col_l})
    # 2단계: 측정선마다 여러 후보 중 '가장 많은 측정선이 같은 길이로 모이는' 후보를 고른다.
    cands = [(i, float(r["y_seam"]) - c) for i, r in enumerate(out["H"]) if r["ok"] for c in r["cand"]]
    if cands:
        lens = np.array([c[1] for c in cands])
        scored = []
        for c0 in lens:                                    # 후보 길이마다 ±CLUSTER_PX 안에 몇 개의 측정선이 모이는지
            near = {i for i, L_ in cands if abs(L_ - c0) <= CLUSTER_PX}
            scored.append((len(near), float(c0)))
        best_n = max(n for n, _ in scored)
        # 가장 많이 모인 후보들 중 '가장 위'(길이가 긴) 쪽 = 판의 진짜 윗선.
        # (판 윗면의 밝기 띠는 진짜 윗선보다 아래에 생기므로 길이가 짧게 나온다)
        # 단, 보닛(top_pick="near")은 앞판 윗선(가장 가까운 꺾임)을 쓴다: 그 위 앞유리 경계는 차 색에 따라 잡혔다 말았다 해서
        # 측정선 수가 비슷할 때 둘 중 어느 쪽을 고를지 흔들린다 (초록 차: 24px 띠와 46px 띠가 16:16 동점)
        if cfg.get("top_pick") == "near":                  # 측정선 절반 이상이 모인 띠 중 가장 가까운 것
            best_c = min(c0 for n, c0 in scored if n >= max(3, 0.5 * best_n))
        else:
            best_c = max(c0 for n, c0 in scored if n >= best_n - 1)
        # 기준(ref)은 쓰지 않는다: 불량으로 윗선이 움직였을 때 기준 쪽 후보를 골라 불량을 놓치지 않도록
        for r in out["H"]:
            if not r["ok"]:
                continue
            ok_c = [c for c in r["cand"] if abs(float(r["y_seam"]) - c - best_c) <= CLUSTER_PX]
            if not ok_c:
                r["ok"], r["why"] = False, "윗선이 다른 측정선과 다름"
                continue
            yt = min(ok_c, key=lambda c: abs(float(r["y_seam"]) - c - best_c))
            col_l = r["col"]
            # 반값 경계 (위아래 명도의 중간을 지나는 위치)
            a_, b_ = float(col_l[yt - 2]), float(col_l[yt + 1])
            half = (a_ + b_) / 2.0
            ytf = float(yt)
            for yy in range(yt - 2, yt + 1):
                p_, q_ = float(col_l[yy]), float(col_l[yy + 1])
                if (p_ - half) * (q_ - half) <= 0 and p_ != q_:
                    ytf = yy + (half - p_) / (q_ - p_)
                    break
            r["y_top"] = ytf
            r["len"] = float(r["y_seam"] - ytf)
            del r["cand"], r["col"]
    for r in out["H"]:
        r.pop("cand", None)
        r.pop("col", None)
    hv = [r for r in out["H"] if r["ok"]]
    if len(hv) < len(xs) / 2:
        return out, f"높이 측정선 {len(hv)}/{len(xs)}개만 찾음 (없음/미검출)"
    y_seam = float(np.median([r["y_seam"] for r in hv]))
    h_med = float(np.median([r["len"] for r in hv]))
    # W: 가로 측정선 (보닛 높이의 일정 비율 위치)
    for j, fr in enumerate(cfg["w_frac"]):
        y = int(round(y_seam - fr * h_med))
        row = L[y].astype(float)
        if ref and ref.get("W_l") and ref["W_l"][j] is not None:
            # 차가 좌우로 밀린 만큼(차 윤곽 중심 이동) 기준 이음선 위치를 옮겨서 찾는다
            dx = 0.5 * (xl + xr) - float(ref.get("silh_c", 0.5 * (xl + xr)))
            l_lo, l_hi = ref["W_l"][j] + dx - REF_WIN, ref["W_l"][j] + dx + REF_WIN
            r_lo, r_hi = ref["W_r"][j] + dx - REF_WIN, ref["W_r"][j] + dx + REF_WIN
        else:
            l_lo, l_hi = xl + 3, xl + cfg["w_win"] * w
            r_lo, r_hi = xr - cfg["w_win"] * w, xr - 3
        l_lo, r_hi = max(l_lo, xl + 3), min(r_hi, xr - 3)          # 차 윤곽(배경 경계)은 이음선이 아님
        x_l, x_r = _seam_in(row, l_lo, l_hi), _seam_in(row, r_lo, r_hi)
        if x_l is None or x_r is None:
            out["W"].append({"y": y, "ok": False, "why": "옆 이음선 없음"})
            continue
        out["W"].append({"y": y, "ok": True, "x_l": float(x_l), "x_r": float(x_r), "len": float(x_r - x_l)})
    # 12/8: 차가 살짝 돌아가면(요 회전) 옆면이 보이면서 한 줄만 차 모서리를 이음선으로 잡는 일이 생긴다.
    # 같은 이음선은 줄마다 거의 같은 x 이므로, 이웃 줄 중앙값에서 W_AGREE px 넘게 벗어난 줄은 그 중앙값 근처에서 다시 찾는다.
    wv = [r for r in out["W"] if r["ok"]]
    if len(wv) >= 3:
        ml = float(np.median([r["x_l"] for r in wv]))
        mr = float(np.median([r["x_r"] for r in wv]))
        for r in wv:
            x_l, x_r = r["x_l"], r["x_r"]
            row = L[r["y"]].astype(float)
            if abs(x_l - ml) > W_AGREE:
                x_l = _seam_in(row, ml - W_AGREE, ml + W_AGREE)
            if abs(x_r - mr) > W_AGREE:
                x_r = _seam_in(row, mr - W_AGREE, mr + W_AGREE)
            if x_l is None or x_r is None:
                r.update(ok=False, why="이웃 줄과 다른 선을 잡음 (차 모서리 등)")
                continue
            r.update(x_l=float(x_l), x_r=float(x_r), len=float(x_r - x_l))
    return out, None


# ---------------- 측면 ----------------
def _measure_side(S, V, L, jb, cfg, ref, dx=0.0, win=REF_WIN, dx_ref=None):
    """dx: 설정 좌표(x_c0) 대비 차가 가로로 밀린 양(px) -> 앞 끝 탐색 구간·설정 이음선 탐색창을 옮긴다.
    dx_ref: 저장된 기준(ref x_c) 대비 밀린 양 -> 기준 이음선(L_seam) 탐색창을 옮긴다 (12/11 둘을 분리. 없으면 dx)."""
    if dx_ref is None:
        dx_ref = dx
    if dx:
        cfg = {**cfg, "x_out": int(round(cfg["x_out"] + dx)), "x_in": int(round(cfg["x_in"] + dx)), "seam_x": [int(round(x + dx)) for x in cfg["seam_x"]]}
    d = int(cfg["dir"])                          # +1: 보닛 앞 끝이 왼쪽(좌측 면), -1: 오른쪽(우측 면)
    r0, r1 = cfg["rows_dy"]
    dys = np.linspace(r0, r1, int(cfg["n_l"]))
    out = {"L": []}
    for i, dy in enumerate(dys):
        y = int(round(jb - dy))
        row_v = np.convolve(V[y].astype(float), np.ones(3) / 3.0, mode="same")
        row_s = S[y]
        vref = float(np.percentile(row_v[min(cfg["seam_x"]):max(cfg["seam_x"])], 75))
        body = _body_mask(row_s, row_v, vref)
        xf = _first_run(body, int(cfg["x_out"]), d, n_run=4, stop=int(cfg["x_in"]))
        if xf is None:
            out["L"].append({"y": y, "ok": False, "why": "앞 끝 없음"})
            continue
        # 반값 경계 (배경 -> 재질)
        outside = [row_v[xf - k * d] for k in (1, 2, 3) if 0 <= xf - k * d < len(row_v)]
        inside = [row_v[xf + k * d] for k in (0, 1, 2) if 0 <= xf + k * d < len(row_v)]
        half = (float(np.median(outside)) + float(np.median(inside))) / 2.0 if outside else float(row_v[xf])
        xff = float(xf)
        a_, b_ = row_v[xf - d], row_v[xf]
        if (a_ - half) * (b_ - half) < 0 and a_ != b_:
            xff = (xf - d) + d * (half - a_) / (b_ - a_)
        if ref and ref.get("L_seam") and ref["L_seam"][i] is not None:
            lo, hi = ref["L_seam"][i] + dx_ref - win, ref["L_seam"][i] + dx_ref + win
        else:
            lo, hi = cfg["seam_x"]
        xs = _seam_in(L[y].astype(float), lo, hi, reach=8, min_dip=SIDE_SEAM_DIP)
        if xs is None:
            out["L"].append({"y": y, "ok": False, "why": "앞유리 쪽 이음선 없음"})
            continue
        out["L"].append({"y": y, "ok": True, "x_front": xff, "x_seam": float(xs), "len": float(abs(xs - xff))})
    # 12/10 저녁: 앞유리 쪽 이음선은 대각선이라 줄마다 x 가 다르지만, 기준 이음선(L_seam)과의 '차이'는 모든 줄이 같아야 한다
    # (차가 밀리면 이음선 전체가 같이 밀림). 몇 줄만 탐색창 끝의 엉뚱한 골짜기를 잡으면(초록 차 실측: 4줄이 12~16px 벗어남)
    # 길이가 12mm 길게 나와 NG 가 났다. 이웃 줄 중앙값에서 SEAM_AGREE px 넘게 벗어난 줄은 그 중앙값 근처에서 다시 찾는다.
    if ref and ref.get("L_seam"):
        offs = [(r, float(r["x_seam"]) - (ref["L_seam"][i] + dx_ref)) for i, r in enumerate(out["L"])
                if r["ok"] and i < len(ref["L_seam"]) and ref["L_seam"][i] is not None]
        if len(offs) >= 3:
            med = float(np.median([o for _, o in offs]))
            for i, r in enumerate(out["L"]):
                if not r["ok"] or i >= len(ref["L_seam"]) or ref["L_seam"][i] is None:
                    continue
                exp_x = ref["L_seam"][i] + dx_ref + med
                if abs(float(r["x_seam"]) - exp_x) <= SEAM_AGREE:
                    continue
                xs = _seam_in(L[r["y"]].astype(float), exp_x - SEAM_AGREE, exp_x + SEAM_AGREE + 1, reach=8,
                              min_dip=SIDE_SEAM_DIP)
                if xs is None:
                    r.update(ok=False, why="이음선이 이웃 줄과 다름 (엉뚱한 선)")
                    continue
                r.update(x_seam=float(xs), len=float(abs(xs - r["x_front"])))
    lv = [r for r in out["L"] if r["ok"]]
    if len(lv) < len(dys) / 2:
        return out, f"길이 측정선 {len(lv)}/{len(dys)}개만 찾음 (없음/미검출)"
    return out, None


# ---------------- 차문 (상자형: 네 변이 모두 이음선) ----------------
SHAPE_PX = 6.0      # 12/10 3.0 -> 6.0px(약 2.5mm, 불량 샘플은 크게 만듦). 12/8: 차문 테두리(아래·앞·뒤 이음선)가 직선에서 이만큼(px, 약 1.2mm) 넘게 벗어난 점이
SHAPE_MIN = 2       #        이 개수 이상이면 '차문 모양 이상' (모서리를 잘라낸 문 등). 정상품은 최대 0.5px.
SHAPE_STEP = 5      #        테두리를 5px 간격으로 촘촘히 찾는다


GAP_W_PX = 6.0      # 12/8: 앞·뒷면 아래 이음선(보닛/트렁크 앞끝)의 어두운 폭(반값 폭) 중앙값이 이 이상이고
GAP_DEPTH = 90.0    #        깊이(주변 밝기 - 바닥 밝기) 중앙값도 이 이상이면 '이음선 벌어짐' (보닛이 들려 속이 검게 보임).
                    #        정상품: 폭 2~3px(가끔 5.5), 깊이 22~74 / 들린 보닛: 폭 8px, 깊이 155


def _seam_gap(L, rows, key="y_seam"):
    """측정선마다 이음선 골짜기의 반값 폭(px)과 깊이. 반환 (폭 중앙값, 깊이 중앙값, 줄 수)."""
    ws, ds = [], []
    for r in rows:
        if not r.get("ok") or key not in r:
            continue
        prof = L[:, int(r["x"])].astype(float)
        c = int(round(r[key]))
        if c - 14 < 0 or c + 14 >= len(prof):
            continue
        base = max(float(np.median(prof[c - 14:c - 5])), float(np.median(prof[c + 6:c + 15])))
        seg = prof[c - 12:c + 13]
        bot = float(seg.min())
        ws.append(int((seg < (base + bot) / 2.0).sum()))
        ds.append(base - bot)
    if not ws:
        return None, None, 0
    return float(np.median(ws)), float(np.median(ds)), len(ws)


def _box_shape(L, cfg):
    """차문 네 변 중 직선인 세 변(아래, 앞, 뒤)이 곧은지 본다.
    차마다 문 높이가 조금씩 달라도(214~222px) 한 문 안에서 테두리는 직선이므로, 같은 사진 안에서 직선 맞춤 잔차로 판단한다
    (기준 사진이 필요 없고, 차 색·위치에 강함). 이음선을 못 찾은 점은 판정에 넣지 않는다 (파랑 차에서 가끔 빠짐)."""
    f0, f1 = cfg["front_x"]
    r0, r1 = cfg["rear_x"]
    t1 = max(cfg["top_y"])
    b0 = min(cfg["bot_y"])
    xa, xb = max(f0, f1) + 6, min(r0, r1) - 4
    ya, yb = t1 + 4, b0 - 4
    edges = {
        "아래": [(x, _seam_in(L[:, x], *cfg["bot_y"])) for x in range(int(xa), int(xb) + 1, SHAPE_STEP)],
        "앞": [(y, _seam_in(L[y], f0, f1)) for y in range(int(ya), int(yb) + 1, SHAPE_STEP)],
        "뒤": [(y, _seam_in(L[y], r0, r1)) for y in range(int(ya), int(yb) + 1, SHAPE_STEP)],
    }
    out = []
    for nm, pts in edges.items():
        ok = [(c, v) for c, v in pts if v is not None]
        if len(ok) < max(6, len(pts) // 2):
            out.append({"edge": nm, "ok": True, "n_bad": 0, "max_px": 0.0, "pts": [], "skip": True})
            continue
        c = np.array([p[0] for p in ok], float)
        v = np.array([p[1] for p in ok], float)
        keep = np.ones(len(c), bool)
        for _ in range(2):                                   # 튀는 점을 빼고 다시 맞춤 (잘린 모서리 점이 직선을 끌어당기지 않게)
            a, b = np.polyfit(c[keep], v[keep], 1)
            res = v - (a * c + b)
            keep = np.abs(res) < SHAPE_PX * 0.8
            if keep.sum() < 4:
                keep = np.ones(len(c), bool)
                break
        bad = np.abs(res) >= SHAPE_PX
        out.append({"edge": nm, "ok": int(bad.sum()) < SHAPE_MIN, "n_bad": int(bad.sum()),
                    "max_px": round(float(np.max(np.abs(res))), 1),
                    "pts": [(float(ci), float(vi), bool(bi)) for ci, vi, bi in zip(c, v, bad)]})
    return out


def _measure_box(L, cfg):
    """세로선마다 위/아래 이음선, 가로선마다 앞/뒤 이음선을 넓은 탐색 구간에서 '가장 깊은 골짜기'로 찾는다.
    차문 이음선은 골짜기 깊이가 20~80 으로 뚜렷해서 기준 위치로 좁히지 않아도 된다 (차 색·차 위치 흔들림에 강함)."""
    out = {"type": "box", "H": [], "W": []}
    t0, t1 = cfg["top_y"]
    b0, b1 = cfg["bot_y"]
    for x in cfg["cols"]:
        col = L[:, int(x)]
        ya, yb = _seam_in(col, t0, t1), _seam_in(col, b0, b1)
        if ya is None or yb is None:
            out["H"].append({"x": int(x), "ok": False, "why": "위/아래 이음선 없음"})
            continue
        out["H"].append({"x": int(x), "ok": True, "a": float(ya), "b": float(yb), "len": float(yb - ya)})
    f0, f1 = cfg["front_x"]
    r0, r1 = cfg["rear_x"]
    for y in cfg["rows"]:
        row = L[int(y)]
        xa, xb = _seam_in(row, f0, f1), _seam_in(row, r0, r1)
        if xa is None or xb is None:
            out["W"].append({"y": int(y), "ok": False, "why": "앞/뒤 이음선 없음"})
            continue
        out["W"].append({"y": int(y), "ok": True, "a": float(xa), "b": float(xb), "len": float(xb - xa)})
    n_ok = sum(r["ok"] for r in out["H"]) + sum(r["ok"] for r in out["W"])
    n_all = len(out["H"]) + len(out["W"])
    if n_ok < n_all / 2:
        return out, f"이음선 측정선 {n_ok}/{n_all}개만 찾음 (없음/미검출)"
    return out, None


# ---------------- 공용 ----------------
def _drop_outliers(meas_rows, key, tol=6.0):
    """기준 저장용: 이음선 위치가 이웃 줄들의 직선 추세에서 tol px 넘게 벗어난 줄은 기준에서 뺀다 (엉뚱한 선을 잡은 줄)."""
    idx = [i for i, r in enumerate(meas_rows) if r["ok"]]
    if len(idx) < 4:
        return set()
    pos = np.array([meas_rows[i][key] for i in idx], float)
    ii = np.array(idx, float)
    keep = np.ones(len(idx), bool)
    for _ in range(3):
        a, b = np.polyfit(ii[keep], pos[keep], 1)
        res = np.abs(pos - (a * ii + b))
        keep = res <= max(tol, 2.5 * float(np.median(res)))
    return {idx[k] for k in range(len(idx)) if not keep[k]}


def _clip_to_median(vals, tol=3.0):
    """기준 저장용: 중앙값에서 tol px 넘게 벗어난 값은 버린다(None). 측정선마다 다른 선을 잡은 줄 제거."""
    ok = [t for t in vals if t is not None]
    if len(ok) < 3:
        return vals
    med = float(np.median(ok))
    return [t if (t is not None and abs(t - med) <= tol) else None for t in vals]


def make_ref(meas):
    """정상품 측정 결과 -> 저장할 기준 (길이 + 이음선 위치)."""
    ref = {}
    if meas.get("type") == "box":                      # 차문: 길이만 저장 (이음선은 매번 넓게 찾음)
        for key in ("H", "W"):
            ref[key] = [round(r["len"], 2) if r["ok"] else None for r in meas.get(key, [])]
        if isinstance(meas.get("x_c"), (int, float)):   # 12/10: 기준 저장 때의 차 위치 (차문 앞·뒤 이음선 가운데 x)
            ref["x_c"] = round(float(meas["x_c"]), 1)
        return ref                                     # 차문 H 는 앞쪽 대각 때문에 줄마다 달라 중앙값 정리를 하지 않는다
    for key, seam_key in (("H", "y_seam"), ("L", "x_seam")):
        bad = _drop_outliers(meas.get(key) or [], seam_key) | _drop_outliers(meas.get(key) or [], "len", tol=3.0)
        for i in bad:
            meas[key][i]["ok"] = False
            meas[key][i]["why"] = "기준 저장 시 제외 (이음선이 이웃 줄과 다름)"
    for key, seam_key in (("H", "y_seam"), ("L", "x_seam")):
        if meas.get(key):
            vals = [round(r["len"], 2) if r["ok"] else None for r in meas[key]]
            # 측면 보닛 길이(L)는 앞쪽이 비스듬해서 줄마다 길이가 원래 다르다 (예: 190 -> 177px).
            # 중앙값 ±3px 로 자르면 10줄 중 3줄만 남으므로, L 은 위의 직선 추세 검사(_drop_outliers)만 쓴다.
            ref[key] = vals if key == "L" else _clip_to_median(vals)
            ref[key + "_seam"] = [round(r[seam_key], 1) if r["ok"] and rl is not None else None
                                  for r, rl in zip(meas[key], ref[key])]
    if meas.get("silh"):
        ref["silh_c"] = round(0.5 * (meas["silh"][0] + meas["silh"][1]), 1)
    if meas.get("W"):
        ref["W"] = _clip_to_median([round(r["len"], 2) if r["ok"] else None for r in meas["W"]])
        ref["W_l"] = [round(r["x_l"], 1) if r["ok"] and rl is not None else None for r, rl in zip(meas["W"], ref["W"])]
        ref["W_r"] = [round(r["x_r"], 1) if r["ok"] and rl is not None else None for r, rl in zip(meas["W"], ref["W"])]
    if isinstance(meas.get("x_c"), (int, float)):       # 12/10: 측면 보닛 기준도 저장 때의 차 위치를 같이 남긴다
        ref["x_c"] = round(float(meas["x_c"]), 1)
    return ref


def _drop_ref_outliers(vals, tol=6.0):
    """12/14: 차문 폭 기준(W)에서 직선 추세보다 tol px 넘게 벗어난 줄을 None 으로 바꾼다 (리스트를 직접 고침).
    12/11 카메라 이동 뒤 저장한 기준의 맨 위 폭 줄이 차문 앞쪽 대각선에 걸려 219px(나머지 241~248px)로 저장됐고,
    ref_ok 가 이 한 줄 때문에 차문 기준 전체를 버려서 차문이 '기준 미저장'(판정 안 함)이 됐다
    -> 차문을 빼도, 좌우를 바꿔 놓아도 OK. 한 번에 가장 많이 벗어난 줄 하나씩 빼고 다시 맞춘다 (3줄 이상 남을 때까지만)."""
    if not isinstance(vals, list):
        return
    while True:
        pts = [(i, float(t)) for i, t in enumerate(vals) if isinstance(t, (int, float))]
        if len(pts) <= 3:
            return
        ii = np.array([p[0] for p in pts], float)
        vv = np.array([p[1] for p in pts], float)
        a, b = np.polyfit(ii, vv, 1)
        dev = np.abs(vv - (a * ii + b))
        k = int(np.argmax(dev))
        if dev[k] <= tol:
            return
        vals[pts[k][0]] = None


def ref_ok(part, ref):
    """저장된 기준이 쓸 만한지. 보닛·트렁크의 높이/폭/길이는 측정선끼리 비슷해야 한다
    (12/7 오후 버전에서 측정선마다 다른 선을 잡아 섞인 기준이 저장될 수 있었음 -> 그런 기준은 버리고 다시 저장하게 한다).
    차문 높이는 앞쪽 대각 때문에 줄마다 다른 것이 정상이므로 검사하지 않는다."""
    if not isinstance(ref, dict):
        return False
    if part == "door":
        _drop_ref_outliers(ref.get("W"))                 # 12/14: 튀는 줄 하나 때문에 차문 기준 전체가 버려지지 않게
    keys = ("H", "W", "L") if part in ("hood", "trunk") else ("W",)
    for k in keys:
        pts = [(i, t) for i, t in enumerate(ref.get(k) or []) if isinstance(t, (int, float))]
        if not pts:
            continue
        vals = np.array([t for _, t in pts], float)
        if (k == "L" or part == "door") and len(pts) >= 3:   # 측면 길이·차문 폭은 줄마다 직선으로 변함 -> 직선에서 벗어난 정도로 본다 (12/8)
            ii = np.array([i for i, _ in pts], float)
            a, b = np.polyfit(ii, vals, 1)
            dev = np.abs(vals - (a * ii + b))
        else:
            dev = np.abs(vals - float(np.median(vals)))
        if float(dev.max()) > 6.0:
            return False
    return bool(ref)


def measure_part(bgr, gap_res, part, view, ppm, cfg=None, ref=None, img_cache=None):
    """부품 하나(part = 'hood'/'door'/'trunk') 측정 + 판정. 반환 dict:
       part, view, name, measured(bool), verdict('OK'/'NG'/None=기준 없음/검사 없음), text, checks(list), meas, err
       img_cache: 같은 사진의 여러 부품을 잴 때 색 변환을 한 번만 하도록 넘기는 dict (없으면 새로 계산)."""
    cfg = cfg or DEFAULT
    pdef = PARTS[part]
    name = pdef["name"]
    vc = ((cfg.get("parts_views") or {}).get(part) or pdef["views"]).get(view)
    out = {"part": part, "view": view, "name": name, "tag": pdef["tag"], "measured": False, "verdict": None,
           "checks": [], "meas": None, "err": None, "text": ""}
    if not cfg.get("enabled", True) or part in (cfg.get("off") or []) or vc is None:
        return out                                    # 이 면에서는 이 부품을 보지 않음 (text 빈칸 = 화면에 안 씀)
    if img_cache is not None and "SVL" in img_cache:
        S, V, L = img_cache["SVL"]
    else:
        S, V, L = _hsv(bgr)
        if img_cache is not None:
            img_cache["SVL"] = (S, V, L)
    # 12/10: 측면은 차가 기준보다 가로로 밀린 양(dx)만큼 측정선·탐색창을 옮긴다 (차문 대각 이음선 오판 방지)
    car_c, dx, dx_note = None, 0.0, None
    if vc["type"] in ("box", "side"):
        car_c = car_center(L, view, cfg, img_cache, gap_res)
        dcfg = _door_cfg(view, cfg) or {}
        dx, dx_note = _car_dx(car_c, ref, dcfg.get("x_c0"))
        # 12/11: 측정창(설정 좌표)은 항상 설정 기준 차 위치 x_c0 대비로 옮긴다. 저장된 기준(ref x_c) 대비 dx 로 옮기면
        #   기준을 저장한 그 사진에서도 dx=0 이 되어 측정창이 원래 고정 좌표로 돌아가 차문을 못 찾았다 (저장 OK -> 판정 NG).
        dx_cfg, _n = _car_dx(car_c, None, dcfg.get("x_c0"))
    else:
        dx_cfg = 0.0
    if vc["type"] == "box":
        door_dy = _door_dy(gap_res, _door_cfg(view, cfg))
        vcs = _shift_box_y(_shift_box_cfg(vc, dx_cfg), door_dy)
        if door_dy:
            dx_note = ((dx_note + ", ") if dx_note else "") + f"지그 기준 세로 {door_dy:+.0f}px 따라감"
        meas, err = _measure_box(L, vcs)
        if not err:
            meas["shape"] = _box_shape(L, vcs)               # 12/8: 테두리 직선 검사 (모서리 잘린 문)
        tol_mm = float(cfg.get("tol_side_mm", DEFAULT["tol_side_mm"]))
    else:
        jb = _jig_bottom(gap_res, vc["x_mid"])
        if jb is None:
            out["err"] = out["text"] = f"{name}: 지그 아랫선을 찾지 못해 측정 불가"
            if ref:
                out["verdict"] = "NG"
                out["checks"].append({"name": f"{name} 측정 불가", "value": 1, "limit": 0, "unit": "", "ok": False,
                                      "text": out["text"]})
            return out
        out["jb"] = jb
        if vc["type"] == "front":
            meas, err = _measure_front(S, V, L, jb, vc, ref)
            if not err:
                meas["gap_w"], meas["gap_d"], _n = _seam_gap(L, meas.get("H") or [])
            tol_mm = float(cfg.get("tol_front_mm", DEFAULT["tol_front_mm"]))
        else:
            # 차 위치를 못 구하면(차문 불량 등으로 차문 이음선을 못 찾음) 보닛 이음선을 넓게(±20px) 찾는다.
            # 엉뚱한 골짜기는 아래 '이웃 줄과 다른 줄 다시 찾기'(SEAM_AGREE)가 걸러 낸다.
            meas, err = _measure_side(S, V, L, jb, vc, ref, dx_cfg, REF_WIN if car_c is not None else REF_WIN_WIDE, dx_ref=dx)
            tol_mm = float(cfg.get("tol_side_mm", DEFAULT["tol_side_mm"]))
    if car_c is not None and isinstance(meas, dict):
        meas["x_c"], meas["dx"] = float(car_c), float(dx)
    out["car_dx"], out["car_dx_note"] = round(float(dx), 1), dx_note
    out["meas"] = meas
    tol_px = tol_mm * ppm
    if err:
        out["err"] = err
        out["text"] = f"{name}: {err}"
        if ref:                                       # 기준이 있는데 못 찾음 = 부품 없음/모양 이상
            out["verdict"] = "NG"
            out["checks"].append({"name": f"{name} 미검출", "value": 1, "limit": 0, "unit": "", "ok": False,
                                  "text": f"{name}: {err}"})
        return out
    out["measured"] = True
    parts, ng = [], False
    min_lines = int(cfg.get("min_lines", 3))
    names = {"H": f"{name} 높이", "W": f"{name} 폭", "L": f"{name} 길이"}
    for key in ("H", "W", "L"):
        rows = meas.get(key)
        if not rows:
            continue
        lens = [r["len"] for r in rows if r["ok"]]
        if not ref or not ref.get(key):
            parts.append(f"{names[key]} {np.median(lens) / ppm:.1f}mm (기준 미저장)")
            continue
        need = min(min_lines, 2) if key == "W" else min_lines
        n_bad, dmax = 0, 0.0
        pairs = [(r, r["len"] - rl) for r, rl in zip(rows, ref[key]) if r["ok"] and rl is not None]
        raw = np.array([p[1] for p in pairs], float)
        if key != "W" and raw.size >= 3:              # 이웃 3줄 중앙값 (먼지/반사로 한 줄만 튀는 것 무시, 이격 검사와 같은 취지)
            sm = np.array([np.median(raw[max(0, i - 1):i + 2]) for i in range(raw.size)])
        else:
            sm = raw
        for (r, _), dd in zip(pairs, sm):
            r["diff_mm"] = round(float(dd) / ppm, 2)
            r["bad"] = bool(abs(dd) >= tol_px)
            n_bad += int(r["bad"])
            if abs(dd) > abs(dmax):
                dmax = dd
        dmax_mm = round(float(dmax) / ppm, 2)
        bad = n_bad >= need
        ng |= bad
        parts.append(f"{names[key]} 최대 차이 {dmax_mm:+.2f}mm, 초과 {n_bad}/{len(lens)}줄")
        out["checks"].append({"name": names[key] + " 차이", "value": abs(dmax_mm), "limit": tol_mm, "unit": "mm",
                              "ok": not bad,
                              "text": f"{names[key]}: 기준 대비 최대 {dmax_mm:+.2f}mm, 허용치({tol_mm:g}mm) 초과 "
                                      f"{n_bad}줄" + (f" >= {need}줄 -> NG" if bad else "")})
    if meas.get("gap_w") is not None:                       # 12/8: 이음선 벌어짐 (들린 보닛/트렁크)
        gw, gd = meas["gap_w"], meas["gap_d"]
        gbad = gw >= GAP_W_PX and gd >= GAP_DEPTH
        ng |= gbad
        parts.append(f"{name} 앞끝 이음선 폭 {gw / ppm:.1f}mm" + (" (벌어짐)" if gbad else ""))
        out["checks"].append({"name": f"{name} 이음선 벌어짐", "value": round(gw / ppm, 2),
                              "limit": round(GAP_W_PX / ppm, 2), "unit": "mm", "ok": not gbad,
                              "text": f"{name} 앞끝 이음선: 폭 {gw / ppm:.1f}mm, 어두운 정도 {gd:.0f}"
                                      + (f" -> 벌어짐 NG (기준 폭 {GAP_W_PX / ppm:.1f}mm, 어두움 {GAP_DEPTH:g})" if gbad else "")})
    shp = meas.get("shape") or []
    if shp:
        bad_e = [e for e in shp if not e["ok"]]
        mx = max(e["max_px"] for e in shp)
        ng |= bool(bad_e)
        parts.append(f"{name} 테두리 " + ("이상: " + ", ".join(f"{e['edge']} {e['max_px'] / ppm:.1f}mm" for e in bad_e)
                                        if bad_e else f"직선 OK (최대 {mx / ppm:.1f}mm)"))
        out["checks"].append({"name": f"{name} 모양(테두리 직선)", "value": round(mx / ppm, 2),
                              "limit": round(SHAPE_PX / ppm, 2), "unit": "mm", "ok": not bad_e,
                              "text": f"{name} 모양: " + (" / ".join(f"{e['edge']} 이음선이 직선에서 최대 {e['max_px'] / ppm:.1f}mm 벗어남"
                                                                   f" ({e['n_bad']}점) -> NG" for e in bad_e)
                                                         if bad_e else f"테두리 직선 (최대 {mx / ppm:.1f}mm)")})
    if dx_note:                                              # 12/10: 차 위치 보정 표시
        parts.append(dx_note)
    out["text"] = f"{name}: " + " / ".join(parts)
    if ref:
        out["verdict"] = "NG" if ng else "OK"
    return out


def draw(vis, results):
    """overlay 에 부품 측정선 그리기 (초록/하늘 = 정상, 빨강 = 허용치 초과). 왼쪽 위에 부품별 판정 글자."""
    row_y = 30
    for pr in results:
        m = pr.get("meas") or {}
        for r in m.get("H", []):
            if not r["ok"]:
                continue
            col = (0, 0, 255) if r.get("bad") else (0, 220, 0)
            if m.get("type") == "box":
                y0_, y1_ = r["a"], r["b"]
            else:
                y0_, y1_ = r["y_top"], r["y_seam"]
            cv2.line(vis, (r["x"], int(round(y0_))), (r["x"], int(round(y1_))), col, 1)
        for r in m.get("W", []):
            if not r["ok"]:
                continue
            col = (0, 0, 255) if r.get("bad") else (255, 200, 0)
            xa, xb = (r["a"], r["b"]) if m.get("type") == "box" else (r["x_l"], r["x_r"])
            cv2.line(vis, (int(round(xa)), r["y"]), (int(round(xb)), r["y"]), col, 1)
        for e in m.get("shape") or []:                         # 12/8: 차문 테두리 점 (빨강 = 직선에서 벗어남)
            for c_, v_, b_ in e.get("pts", []):
                pt = (int(round(c_)), int(round(v_))) if e["edge"] == "아래" else (int(round(v_)), int(round(c_)))
                cv2.circle(vis, pt, 3 if b_ else 1, (0, 0, 255) if b_ else (255, 200, 0), -1)
        for r in m.get("L", []):
            if r["ok"]:
                col = (0, 0, 255) if r.get("bad") else (0, 220, 0)
                cv2.line(vis, (int(round(r["x_front"])), r["y"]), (int(round(r["x_seam"])), r["y"]), col, 1)
        if pr.get("text"):
            v = pr.get("verdict")
            cv2.putText(vis, f"{pr['tag']} " + (v or ("ref?" if pr.get("measured") else "ERR")), (10, row_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if v == "NG" else (0, 160, 0), 2)
            row_y += 30
    return vis


def parts_for_view(view, cfg=None):
    """이 면에서 검사하는 부품 이름 목록."""
    cfg = cfg or DEFAULT
    pv = cfg.get("parts_views") or {}
    return [p for p in PARTS if ((pv.get(p) or PARTS[p]["views"]).get(view)) and p not in (cfg.get("off") or [])]
