# -*- coding: utf-8 -*-
"""
ArUco 기준 위치 보정 프로그램
  카메라 1대 + 마커 3개  →  기준 이미지 티칭  →  dx, dy, dθ 계산  →  ABB IRB 1200 전송

흐름
  1. 카메라 연결 (USB 번호 또는 RTSP 주소. 검사 GUI 에서는 3번 카메라, 해상도 1280x720 고정)
  2. [기준 티칭] : 올바른 위치에서 15프레임 평균으로 마커 위치 저장 (teach/teach.json)
     [기준점 설정]: 화면을 클릭해 로봇 작업점(픽업 위치 등)을 지정. 기본값은 마커들의 중심
  3. 매 프레임 기준 대비 회전·이동(강체 변환)을 계산 → 기준점의 dx, dy(mm) 와 dθ(deg)
  4. 로봇(RAPID)이 PC로 접속해 "REQ" 를 보내면 최근 N프레임 중앙값으로
     "OK,dx,dy,dth" 또는 "NG,코드" 로 응답

필요 패키지:  pip install opencv-python numpy      (OpenCV 4.7 이상 권장)
실행:         car_inspect_gap_gui.py 의 탭 3 "ArUco 위치 보정" (이 파일만 단독 실행: python aruco_align.py)
파일 위치:    이 파일과 같은 폴더의 aruco_align_settings.json, teach/teach.json, teach/teach.png
"""
import os
import json
import time
import math
import socket
import threading
import collections

try:                                         # GUI 없이 import 해도 되게 (엔진·계산 시험용)
    import tkinter as tk
    from tkinter import ttk, messagebox
except ImportError:
    tk = ttk = messagebox = None

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import numpy as np
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(BASE, "aruco_align_settings.json")
TEACH_DIR = os.path.join(BASE, "teach")
TEACH_JSON = os.path.join(TEACH_DIR, "teach.json")
TEACH_IMG = os.path.join(TEACH_DIR, "teach.png")

CAM_W, CAM_H = 1280, 720     # 12/9: 해상도 고정. 설정 파일·화면에서 바꿀 수 없음 (티칭 기준 px 좌표가 이 해상도 기준)

DEFAULTS = dict(
    camera="3",               # USB 카메라 번호 또는 RTSP 주소 (12/9: 검사 GUI 에서는 3번 카메라 = ArUco 전용)
    dict_name="DICT_4X4_50",
    marker_ids="0,1,2",       # 사용할 마커 ID 3개
    marker_mm=18.0,           # 마커 한 변 실제 길이(mm)
    min_markers=2,            # 계산에 필요한 최소 마커 수
    teach_frames=15,          # 티칭 때 평균낼 프레임 수
    avg_frames=10,            # 로봇 요청 시 중앙값 낼 프레임 수
    req_timeout=5.0,          # 요청 후 프레임 수집 제한 시간(초)
    max_rms_mm=2.0,           # 맞춤 잔차가 이보다 크면 잘못 검출로 보고 버림
    max_shift_mm=30.0,        # 안전 한계: 이동량
    max_rot_deg=10.0,         # 안전 한계: 회전량
    axis_rot_deg=0,           # 화면 축 → 로봇 축 회전 (0/90/180/270)
    axis_mirror=False,        # 카메라가 아래에서 위를 보는 등 좌우가 뒤집힌 경우
    server_port=5000,         # 로봇이 접속할 PC 포트
    cam_width=CAM_W,          # 고정값 (load_settings 가 항상 CAM_W x CAM_H 로 덮어씀)
    cam_height=CAM_H,
    use_clahe=False,          # 검출 전 대비 보정. 작은 마커에선 오히려 놓칠 수 있어 기본 끔
    # 카메라 노출·초점 (USB 카메라만). 자동이면 다시 연결할 때마다 영상이 달라질 수 있음
    auto_exposure=True,
    exposure=-6,              # DSHOW 기준 2^값 초 (-6 ≈ 1/64 s). 작을수록 어두움. 보통 -13 ~ 0
    autofocus=True,
    focus=0,                  # 카메라마다 범위 다름 (Logitech 0~255, 5 단위). 클수록 가까운 곳
    show_debug=True,          # 못 읽은 후보(빨강)·안 쓰는 ID(주황) 화면 표시
)


def cam_props(cfg):
    return dict(auto_exposure=bool(cfg.get("auto_exposure", True)), exposure=float(cfg.get("exposure", -6)),
                autofocus=bool(cfg.get("autofocus", True)), focus=float(cfg.get("focus", 0)))

# NG 코드 (RAPID 쪽과 같게 유지)
NG_NO_TEACH = 1      # 기준 티칭 없음
NG_MARKERS = 2       # 마커 부족 / 검출 불안정
NG_LIMIT = 3         # 보정량이 안전 한계 초과
NG_CAMERA = 4        # 카메라 끊김 / 시간 초과


# ─────────────────────────── 검출·계산 코어 ───────────────────────────
def make_detector(dict_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    new_api = hasattr(cv2.aruco, "ArucoDetector")
    p = cv2.aruco.DetectorParameters() if new_api else cv2.aruco.DetectorParameters_create()
    # 후보 찾기: 작은 마커·비스듬한 마커 허용
    p.minMarkerPerimeterRate = 0.01
    p.polygonalApproxAccuracyRate = 0.05      # 기본 0.03 → 원근으로 찌그러진 사각형도 허용
    p.minCornerDistanceRate = 0.03
    p.minDistanceToBorder = 1
    # 이진화: 창 크기를 여러 단계로 시도 → 조명이 고르지 않아도 한 번은 잡힘
    p.adaptiveThreshWinSizeMin = 3
    p.adaptiveThreshWinSizeMax = 53           # 기본 23
    p.adaptiveThreshWinSizeStep = 4           # 기본 10 (단계 많을수록 안정, 약간 느림)
    p.adaptiveThreshConstant = 7
    # 비트 읽기: 셀 가장자리 무시 비율을 늘려 번짐·반사에 강하게
    p.perspectiveRemovePixelPerCell = 8
    p.perspectiveRemoveIgnoredMarginPerCell = 0.2   # 기본 0.13
    # 코너 정밀화 (rms에 직접 영향)
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 5
    p.cornerRefinementMaxIterations = 50
    p.cornerRefinementMinAccuracy = 0.01
    if new_api:
        det = cv2.aruco.ArucoDetector(d, p)
        return lambda g: det.detectMarkers(g)
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def detect_all(detect, frame, wanted, clahe=False):
    """검출 결과 전부.
    markers : {id: (4,2) 코너 px}  - 계산에 쓰는 마커 (같은 ID가 두 번 보이면 그 ID는 버림)
    others  : [(라벨, 코너)]        - ID는 읽었지만 안 쓰는 것 (다른 ID / 중복)
    rejected: [코너]                - 사각형은 찾았지만 ID를 못 읽은 후보"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if clahe:
        gray = _CLAHE.apply(gray)
    corners, ids, rej = detect(gray)
    rejected = [np.asarray(c, dtype=np.float64).reshape(4, 2) for c in (rej if rej is not None else [])]
    out, dup, others = {}, set(), []
    if ids is None:
        return out, others, rejected
    for c, i in zip(corners, ids.flatten()):
        i = int(i)
        c = c.reshape(4, 2).astype(np.float64)
        if wanted and i not in wanted:
            others.append((f"id={i} (not used)", c))
            continue
        if i in out:
            dup.add(i)
            others.append((f"id={i} (dup)", c))
        out[i] = c
    for i in dup:
        others.append((f"id={i} (dup)", out.pop(i)))
    return out, others, rejected


def detect_markers(detect, frame, wanted, clahe=False):
    """{id: (4,2) 코너 px}. 같은 ID가 두 번 보이면(여분 시트 등) 그 ID는 버림."""
    return detect_all(detect, frame, wanted, clahe)[0]


def marker_side_px(c):
    return float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))


def px_to_mm(pts, s):
    """화면 px → 오른손 좌표 mm (x 오른쪽, y 위쪽)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([pts[:, 0] * s, -pts[:, 1] * s])


def mm_to_px(pts, s):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([pts[:, 0] / s, -pts[:, 1] / s])


def rigid_fit_2d(A, B):
    """B ≈ R·A + t (회전+이동만, 크기 고정). 반환 R, t, rms."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    t = cb - R @ ca
    res = B - (A @ R.T + t)
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return R, t, rms


def compute_offset(teach, cur, cfg):
    """기준(teach) 대비 현재 마커(cur)의 보정량. 실패 시 (None, 사유)."""
    s = teach["mm_per_px"]
    common = sorted(set(teach["markers"]) & set(cur))
    if len(common) < int(cfg["min_markers"]):
        return None, f"markers {len(common)}/{int(cfg['min_markers'])}"
    A = np.vstack([px_to_mm(teach["markers"][i], s) for i in common])
    B = np.vstack([px_to_mm(cur[i], s) for i in common])
    R, t, rms = rigid_fit_2d(A, B)
    theta = math.degrees(math.atan2(R[1, 0], R[0, 0]))       # 반시계 +
    ref = px_to_mm(teach["ref_px"], s)[0]
    ref_now = R @ ref + t
    d = ref_now - ref                                         # 기준점 이동량(화면 mm)

    # 화면 축 → 로봇 축
    if cfg.get("axis_mirror"):
        d = np.array([d[0], -d[1]])
        theta = -theta
    phi = math.radians(float(cfg.get("axis_rot_deg", 0)))
    Rr = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    d = Rr @ d
    return dict(dx=float(d[0]), dy=float(d[1]), dth=float(theta), rms=rms,
                n=len(common), ids=common,
                ref_now_px=mm_to_px(ref_now, s)[0].tolist()), "ok"


def check_limits(r, cfg):
    if r["rms"] > float(cfg["max_rms_mm"]):
        return NG_MARKERS, f"rms {r['rms']:.2f} mm"
    if math.hypot(r["dx"], r["dy"]) > float(cfg["max_shift_mm"]) or abs(r["dth"]) > float(cfg["max_rot_deg"]):
        return NG_LIMIT, "limit"
    return 0, "ok"


def build_teach(frames_markers, ref_px=None, mm=18.0, img_size=None):
    """여러 프레임 검출 결과를 평균해 기준 데이터 생성. 모든 프레임에 있던 ID만 사용."""
    ids = set(frames_markers[0])
    for m in frames_markers[1:]:
        ids &= set(m)
    if not ids:
        return None
    markers = {i: np.mean([m[i] for m in frames_markers], axis=0) for i in sorted(ids)}
    side = np.mean([marker_side_px(c) for c in markers.values()])
    if ref_px is None:
        ref_px = np.mean([c.mean(0) for c in markers.values()], axis=0).tolist()
    return dict(markers=markers, mm_per_px=mm / side, ref_px=list(map(float, ref_px)),
                marker_mm=mm, img_size=list(img_size) if img_size else None,
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


def save_teach(teach, frame=None):
    os.makedirs(TEACH_DIR, exist_ok=True)
    js = dict(teach)
    js["markers"] = {str(i): c.tolist() for i, c in teach["markers"].items()}
    with open(TEACH_JSON, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=2)
    if frame is not None:
        cv2.imwrite(TEACH_IMG, frame)


def load_teach():
    if not os.path.exists(TEACH_JSON):
        return None
    with open(TEACH_JSON, encoding="utf-8") as f:
        js = json.load(f)
    js["markers"] = {int(i): np.array(c, dtype=np.float64) for i, c in js["markers"].items()}
    return js


def format_reply(r=None, ng=0):
    if ng:
        return f"NG,{ng}"
    return f"OK,{r['dx']:.2f},{r['dy']:.2f},{r['dth']:.3f}"


# ─────────────────────────── 카메라 ───────────────────────────
class Camera:
    """항상 최신 프레임만 보관 (RTSP 지연 누적 방지). 끊기면 자동 재연결.
    Windows USB 카메라는 DSHOW → MSMF → 기본 순서로 열어 보고 첫 프레임까지 확인."""

    def __init__(self, src, log=print, size=(0, 0), props=None):
        self.src = int(src) if str(src).strip().isdigit() else str(src).strip()
        self.log = log
        self.size = (int(size[0] or 0), int(size[1] or 0))
        self.props = dict(props) if props else None   # 열 때 적용할 노출·초점
        self.pending = None                           # GUI에서 바꾼 값 (카메라 스레드가 적용)
        self.want_dialog = False
        self.lock = threading.Lock()
        self.frame, self.fid, self.ok = None, 0, False
        self.stop_flag = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    @staticmethod
    def backends():
        if os.name == "nt":
            return [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]
        return [("ANY", cv2.CAP_ANY)]

    @staticmethod
    def try_open(src, api, size=(0, 0)):
        """열고 첫 프레임까지 받아 보면 (cap, frame), 실패면 (None, None).
        size=(w,h) 를 주면 USB 카메라에 그 해상도를 요청 (지원 안 하면 카메라가 가까운 값으로 맞춤)."""
        cap = cv2.VideoCapture(src, api)
        if not cap.isOpened():
            cap.release()
            return None, None
        w, h = size
        if w > 0 and h > 0 and isinstance(src, int):
            # 고해상도는 YUY2로는 USB 대역폭이 모자라 fps가 크게 떨어짐 → MJPG 먼저 요청
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(20):                 # 첫 몇 프레임은 비어 오는 카메라가 있음
            ok, f = cap.read()
            if ok and f is not None:
                return cap, f
            time.sleep(0.05)
        cap.release()
        return None, None

    def _open(self):
        if isinstance(self.src, int):
            for name, api in self.backends():
                if self.stop_flag:
                    return None, None
                cap, f = self.try_open(self.src, api, self.size)
                if cap is not None:
                    h, w = f.shape[:2]
                    rw, rh = self.size
                    note = f"  (요청 {rw}x{rh} 미지원 → 카메라가 {w}x{h}로 맞춤)" if rw and (w, h) != (rw, rh) else ""
                    self.log(f"카메라 {self.src} 열림 ({name}, {w}x{h}){note}")
                    return cap, f
            self.log(f"카메라 {self.src} 열기 실패 - 번호가 맞는지, 다른 프로그램이 쓰고 있지 않은지 확인")
            return None, None
        cap, f = self.try_open(self.src, cv2.CAP_FFMPEG)
        if cap is None:
            self.log("RTSP 열기 실패 - 주소/계정/RTSP 설정 확인")
            return None, None
        self.log("RTSP 연결됨")
        return cap, f

    # ── 노출·초점
    def set_props(self, props):
        """GUI 스레드에서 호출. 실제 적용은 카메라 스레드에서."""
        with self.lock:
            self.pending = dict(props)

    def open_dialog(self):
        with self.lock:
            self.want_dialog = True

    def _apply_props(self, cap, p):
        if not isinstance(self.src, int) or not p:
            return
        if p["auto_exposure"]:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)      # DSHOW/V4L: 0.75 자동, 0.25 수동
        else:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, p["exposure"])
        if p["autofocus"]:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        else:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, p["focus"])
        # 카메라가 실제로 받아들인 값 (지원 안 하면 -1 이나 0 으로 나옴)
        g = cap.get
        self.log(f"카메라 설정: 자동노출 {g(cv2.CAP_PROP_AUTO_EXPOSURE):g}, 노출 {g(cv2.CAP_PROP_EXPOSURE):g}, "
                 f"자동초점 {g(cv2.CAP_PROP_AUTOFOCUS):g}, 초점 {g(cv2.CAP_PROP_FOCUS):g}")

    def _run(self):
        cap, fails = None, 0
        while not self.stop_flag:
            if cap is None:
                cap, f = self._open()
                if cap is None:
                    self.ok = False
                    for _ in range(30):      # 3초 뒤 재시도
                        if self.stop_flag:
                            break
                        time.sleep(0.1)
                    continue
                self._apply_props(cap, self.props)
            else:
                with self.lock:
                    p, self.pending = self.pending, None
                    dlg, self.want_dialog = self.want_dialog, False
                if p:
                    self.props = p
                    self._apply_props(cap, p)
                if dlg and isinstance(self.src, int):
                    # 드라이버 설정창 (DSHOW). 창을 닫을 때까지 영상이 멈춤
                    self.log("드라이버 설정창 열림 (닫으면 영상 다시 진행)")
                    cap.set(cv2.CAP_PROP_SETTINGS, 1)
                ok, f = cap.read()
                if not ok or f is None:
                    fails += 1
                    if fails >= 30:
                        self.log("카메라 프레임 끊김 → 다시 연결")
                        self.ok = False
                        cap.release()
                        cap, fails = None, 0
                    time.sleep(0.03)
                    continue
            fails = 0
            with self.lock:
                self.frame, self.fid, self.ok = f, self.fid + 1, True
        if cap is not None:
            cap.release()

    def get(self):
        with self.lock:
            return self.frame, self.fid

    def close(self):
        """장치를 놓을 때까지 기다림 (바로 다시 열 때 충돌 방지)."""
        self.stop_flag = True
        self.th.join(timeout=3)


def probe_cameras(max_index=6, log=print, skip=()):
    found = []
    for i in range(max_index):
        if i in skip:
            continue
        for name, api in Camera.backends():
            cap, f = Camera.try_open(i, api)
            if cap is not None:
                h, w = f.shape[:2]
                found.append(i)
                log(f"  카메라 {i}: {w}x{h} ({name})")
                cap.release()
                break
    return found


# ─────────────────────────── 로봇 통신 (PC = 서버) ───────────────────────────
class RobotServer(threading.Thread):
    """RAPID가 접속해 'REQ' 를 보내면 handler() 결과 문자열로 응답."""

    def __init__(self, port, handler, log):
        super().__init__(daemon=True)
        self.port, self.handler, self.log = port, handler, log
        self.stop_flag = False
        self.connected = False

    def run(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind(("", self.port))
        except OSError as e:
            self.log(f"서버 시작 실패 (포트 {self.port}): {e}")
            return
        srv.listen(1)
        srv.settimeout(1.0)
        self.log(f"로봇 대기 중 (포트 {self.port})")
        while not self.stop_flag:
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            self.connected = True
            self.log(f"로봇 접속: {addr[0]}")
            conn.settimeout(1.0)
            buf = ""
            while not self.stop_flag:
                try:
                    data = conn.recv(1024)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                buf += data.decode(errors="ignore")
                while "REQ" in buf:
                    buf = buf[buf.index("REQ") + 3:]
                    reply = self.handler()
                    why = ""
                    if isinstance(reply, tuple):          # (로봇용 문자열, 사유)
                        reply, why = reply
                    try:
                        conn.sendall(reply.encode())      # 로봇에는 사유 없이 기존 형식만
                    except OSError:
                        break
                    self.log(f"REQ → {reply}" + (f"  [{why}]" if why else ""))
                buf = buf[-8:]
            conn.close()
            self.connected = False
            self.log("로봇 연결 끊김")
        srv.close()


# ─────────────────────────── 처리 엔진 (GUI와 분리) ───────────────────────────
class Engine:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.cam = None
        self.teach = load_teach()
        self.lock = threading.Lock()
        self.results = collections.deque(maxlen=300)   # (time, result or None, msg)
        self.view = None
        self.last = None
        self.last_msg = ""
        self.teach_buf = None
        self.teach_frame = None
        self.reset_detector()
        self.stop_flag = False
        threading.Thread(target=self._loop, daemon=True).start()

    def reset_detector(self):
        self.detect = make_detector(self.cfg["dict_name"])
        self.wanted = {int(x) for x in str(self.cfg["marker_ids"]).replace(" ", "").split(",") if x}

    # 카메라
    def connect(self, src):
        self.disconnect()
        self.cam = Camera(src, self.log, (CAM_W, CAM_H), cam_props(self.cfg))     # 해상도 고정 (12/9)

    def disconnect(self):
        if self.cam:
            self.cam.close()
            self.cam = None

    # 티칭
    def start_teach(self):
        self.teach_buf = []

    def set_ref(self, px):
        if not self.teach:
            return False
        self.teach["ref_px"] = [float(px[0]), float(px[1])]
        save_teach(self.teach)
        self.results.clear()
        return True

    def _loop(self):
        while not self.stop_flag:
            try:
                self._loop_inner()
            except Exception as e:          # 처리 스레드가 죽지 않도록
                self.log(f"처리 오류: {e}")
                time.sleep(0.5)

    def _loop_inner(self):
        last_fid = -1
        while not self.stop_flag:
            cam = self.cam
            if cam is None:
                time.sleep(0.05)
                continue
            frame, fid = cam.get()
            if frame is None or fid == last_fid:
                time.sleep(0.005)
                continue
            last_fid = fid
            fh, fw = frame.shape[:2]
            if (fw, fh) != (CAM_W, CAM_H):
                # 12/9: 해상도 고정. 카메라가 다른 해상도로 열렸으면 티칭·계산 모두 하지 않음 (로봇에는 NG,2)
                msg = f"res {fw}x{fh} != fixed {CAM_W}x{CAM_H} -> reconnect camera"
                if self.teach_buf is not None:
                    self.teach_buf = None
                    self.log(f"티칭 취소: 카메라 해상도 {fw}x{fh} (고정 {CAM_W}x{CAM_H} 아님)")
                with self.lock:
                    self.results.append((time.time(), None, msg))
                    self.last, self.last_msg = None, msg
                    self.view = self._draw(frame, {}, None, msg)
                continue
            markers, others, rejected = detect_all(self.detect, frame, self.wanted,
                                                   bool(self.cfg.get("use_clahe", False)))

            # 티칭 수집
            if self.teach_buf is not None:
                if markers:
                    self.teach_buf.append(markers)
                    self.teach_frame = frame.copy()
                if len(self.teach_buf) >= int(self.cfg["teach_frames"]):
                    t = build_teach(self.teach_buf, mm=float(self.cfg["marker_mm"]), img_size=(fw, fh))
                    self.teach_buf = None
                    if t is None or len(t["markers"]) < int(self.cfg["min_markers"]):
                        self.log("티칭 실패: 마커가 매 프레임 안정적으로 보이지 않음")
                    else:
                        self.teach = t
                        save_teach(t, self.teach_frame)
                        self.results.clear()
                        miss = sorted(self.wanted - set(t["markers"]))
                        self.log(f"티칭 완료: ID {sorted(t['markers'])}, "
                                 f"{t['mm_per_px']:.4f} mm/px" + (f"  (안 보인 ID {miss})" if miss else ""))

            # 보정량 계산
            r, msg = (None, "no teach")
            ts = self.teach.get("img_size") if self.teach else None
            if ts and tuple(ts) != (fw, fh):
                # 기준과 해상도가 다르면 픽셀 좌표가 안 맞아 결과가 전부 틀림
                msg = f"res {fw}x{fh} != teach {ts[0]}x{ts[1]} -> re-teach"
            elif self.teach:
                r, msg = compute_offset(self.teach, markers, self.cfg)
                if r:
                    ng, why = check_limits(r, self.cfg)
                    r["ng"], msg = ng, why
            with self.lock:
                self.results.append((time.time(), r, msg))
                self.last, self.last_msg = r, msg
                self.view = self._draw(frame, markers, r, msg, others, rejected)

    def _draw(self, frame, markers, r, msg, others=(), rejected=()):
        img = frame.copy()
        if self.cfg.get("show_debug", True):
            # 빨강: 사각형은 찾았지만 ID를 못 읽은 후보 / 주황: 읽었지만 안 쓰는 ID·중복
            for c in rejected:
                cv2.polylines(img, [c.astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
            for label, c in others:
                cv2.polylines(img, [c.astype(np.int32)], True, (0, 165, 255), 2, cv2.LINE_AA)
                cv2.putText(img, label, tuple(c[0].astype(int) + [0, -6]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            sides = [marker_side_px(c) for c in markers.values()]
            dbg = (f"found {len(markers)}  other {len(others)}  rejected {len(rejected)}"
                   + (f"  side {min(sides):.0f}-{max(sides):.0f}px" if sides else ""))
            h = img.shape[0]
            cv2.rectangle(img, (0, h - 26), (img.shape[1], h), (0, 0, 0), -1)
            cv2.putText(img, dbg, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        if self.teach:
            for i, c in self.teach["markers"].items():
                cv2.polylines(img, [c.astype(np.int32)], True, (160, 160, 160), 1, cv2.LINE_AA)
            rx, ry = map(int, self.teach["ref_px"])
            cv2.drawMarker(img, (rx, ry), (200, 200, 200), cv2.MARKER_CROSS, 24, 2)
        for i, c in markers.items():
            cv2.polylines(img, [c.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(img, f"id={i}", tuple(c[0].astype(int) + [0, -6]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if r:
            nx, ny = map(int, r["ref_now_px"])
            col = (0, 200, 0) if r.get("ng", 0) == 0 else (0, 0, 255)
            cv2.drawMarker(img, (nx, ny), col, cv2.MARKER_TILTED_CROSS, 24, 2)
            txt = f"dx={r['dx']:+.2f}mm dy={r['dy']:+.2f}mm dth={r['dth']:+.3f}deg  n={r['n']} rms={r['rms']:.2f}"
        else:
            col, txt = (0, 0, 255), msg
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
        return img

    # 로봇 요청 처리
    def handle_request(self):
        """반환: (로봇에 보낼 문자열, 사람이 읽을 사유).
        로봇에는 기존 형식 그대로 "OK,dx,dy,dth" / "NG,코드" 만 보냄 (RAPID가 숫자로 읽음)."""
        if not self.teach:
            return format_reply(ng=NG_NO_TEACH), "기준 티칭이 없음 → [기준 티칭] 먼저"
        if self.cam is None or not self.cam.ok:
            return format_reply(ng=NG_CAMERA), "카메라 연결 안 됨 / 영상 없음"
        t0 = time.time()
        n = int(self.cfg["avg_frames"])
        tout = float(self.cfg["req_timeout"])
        deadline = t0 + tout
        spread = None
        while time.time() < deadline:
            with self.lock:
                new = [(r, m) for (t, r, m) in self.results if t > t0]
            good = [r for r, _ in new if r and r.get("ng", 0) == 0]
            if len(good) >= n:
                med = {k: float(np.median([g[k] for g in good[-n:]])) for k in ("dx", "dy", "dth", "rms")}
                spread = max(np.ptp([g["dx"] for g in good[-n:]]), np.ptp([g["dy"] for g in good[-n:]]))
                if spread > 2.0:          # 흔들리는 중이면 계속 수집
                    time.sleep(0.02)
                    continue
                return format_reply(med), (f"정상 ({n}프레임 중앙값, rms {med['rms']:.2f} mm, "
                                           f"흔들림 {spread:.2f} mm)")
            time.sleep(0.02)

        # ── 실패: 모은 프레임을 사유별로 세어서 설명
        with self.lock:
            new = [(r, m) for (t, r, m) in self.results if t > t0]
        if not new:
            return format_reply(ng=NG_CAMERA), f"{tout:g}초 동안 새 프레임이 안 들어옴 (카메라 멈춤)"
        total = len(new)
        lim = [r for r, _ in new if r and r.get("ng") == NG_LIMIT]
        bad_rms = [r for r, _ in new if r and r.get("ng") == NG_MARKERS]
        good = [r for r, _ in new if r and r.get("ng", 0) == 0]
        few = [m for r, m in new if r is None and str(m).startswith("markers")]
        res = [m for r, m in new if r is None and str(m).startswith("res")]

        if res:
            if "fixed" in res[-1]:
                return format_reply(ng=NG_MARKERS), (f"카메라가 {CAM_W}x{CAM_H} 로 열리지 않음 ({res[-1]}) "
                                                     "→ USB 포트/허브 대역폭 확인 후 카메라 다시 연결")
            return format_reply(ng=NG_MARKERS), f"카메라 해상도가 티칭 때와 다름 ({res[-1]}) → 다시 티칭"
        if lim and len(lim) >= len(good):
            r = lim[-1]
            return format_reply(ng=NG_LIMIT), (
                f"보정량이 안전 한계 초과: 이동 {math.hypot(r['dx'], r['dy']):.1f} mm "
                f"(한계 {float(self.cfg['max_shift_mm']):g}), 회전 {abs(r['dth']):.2f}° "
                f"(한계 {float(self.cfg['max_rot_deg']):g}°)")
        parts = [f"{tout:g}초 동안 정상 프레임 {len(good)}/{n}개 (전체 {total}프레임)"]
        if few:
            parts.append(f"마커 부족 {len(few)}프레임 (최소 {int(self.cfg['min_markers'])}개 필요)")
        if bad_rms:
            rms_med = float(np.median([r["rms"] for r in bad_rms]))
            parts.append(f"rms 초과 {len(bad_rms)}프레임 (중앙값 {rms_med:.2f} mm > "
                         f"한계 {float(self.cfg['max_rms_mm']):g} mm → 마커 평면/카메라 각도 확인)")
        if len(good) >= n and spread is not None:
            parts.append(f"값이 계속 흔들림 (dx/dy 변화 {spread:.1f} mm > 2 mm)")
        return format_reply(ng=NG_MARKERS), ", ".join(parts)


# ─────────────────────────── 설정 ───────────────────────────
def load_settings():
    cfg = dict(DEFAULTS)
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    cfg["cam_width"], cfg["cam_height"] = CAM_W, CAM_H      # 해상도 고정 (예전 설정 파일 값은 무시)
    return cfg


def save_settings(cfg):
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)



# ─────────────────────────── GUI (탭) ───────────────────────────
def _to_photo(bgr):
    """BGR -> tk.PhotoImage (PPM: PIL 불필요)."""
    h, w = bgr.shape[:2]
    header = f"P6 {w} {h} 255\n".encode()
    return tk.PhotoImage(width=w, height=h, data=header + cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes(), format="PPM")


class ArucoTab(ttk.Frame if ttk else object):
    """ArUco 위치 보정 화면. car_inspect_gap_gui.py 의 탭 3 으로 들어가고, 단독 실행(run_gui)에서도 같은 화면.

    busy_cams : () -> set[int]  다른 탭이 쓰고 있는 USB 카메라 번호 (같은 카메라를 두 번 열지 않게)
    on_log    : (str) -> None   로그 한 줄을 메인 로그창에도 보냄 (UI 스레드에서 불림)
    설정은 aruco_align_settings.json, 기준은 teach/ 폴더 (이 파일과 같은 폴더)."""

    def __init__(self, master, busy_cams=None, on_log=None):
        super().__init__(master)
        self.cfg = load_settings()
        self.busy_cams = busy_cams or (lambda: set())
        self.on_log = on_log
        self.logq = collections.deque(maxlen=1000)     # 다른 스레드 → UI (deque.append 는 스레드 안전)
        self.eng = Engine(self.cfg, self.log)
        self.server = None
        self.vars_ = {}
        self.lbl = {}
        self.click_on = False
        self.disp = {"scale": 1.0, "ox": 0, "oy": 0, "img": None, "drawn": False}
        self._closed = False
        self._build()
        self._log_teach_state()
        self.after(40, self._refresh_loop)

    # ── 로그
    def log(self, msg):
        self.logq.append(msg)

    def _flush_log(self):
        if not self.logq:
            return
        self.log_box.configure(state="normal")
        while self.logq:
            msg = self.logq.popleft()
            self.log_box.insert("end", time.strftime("[%H:%M:%S] ") + msg + "\n")
            if self.on_log:
                try:
                    self.on_log(msg)
                except Exception:  # noqa: BLE001
                    pass
        if int(self.log_box.index("end-1c").split(".")[0]) > 1500:
            self.log_box.delete("1.0", "500.0")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _log_teach_state(self):
        t = self.eng.teach
        if t:
            ts = t.get("img_size")
            self.log(f"저장된 기준 불러옴 ({t.get('time', '-')}), ID {sorted(t['markers'])}, "
                     f"{t['mm_per_px']:.4f} mm/px, 기준점 ({t['ref_px'][0]:.0f}, {t['ref_px'][1]:.0f}) px"
                     + (f", {ts[0]}x{ts[1]}" if ts else ", 해상도 정보 없음 → 다시 티칭 권장"))
            if ts and tuple(ts) != (CAM_W, CAM_H):
                self.log(f"주의: 기준이 {ts[0]}x{ts[1]} 에서 만들어짐 (지금은 {CAM_W}x{CAM_H} 고정) → 다시 티칭하세요")
            miss = sorted(self.eng.wanted - set(t["markers"]))
            if miss:
                self.log(f"주의: 설정의 마커 ID 중 {miss} 는 기준에 없음 (기준 ID {sorted(t['markers'])})")
        else:
            self.log(f"저장된 기준 없음 ({TEACH_JSON}) → teach 폴더를 넣고 [기준 다시 불러오기], 또는 카메라 연결 후 [기준 티칭]")

    # ── 화면 구성
    def _build(self):
        main = ttk.PanedWindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=4, pady=4)
        left = ttk.PanedWindow(main, orient="vertical")
        main.add(left, weight=3)

        self.canvas = tk.Canvas(left, bg="black", highlightthickness=0, width=760, height=430)
        left.add(self.canvas, weight=4)
        self.canvas.bind("<Button-1>", self._on_click)

        log_frame = ttk.Frame(left)
        self.log_box = tk.Text(log_frame, height=7, state="disabled", font=("Consolas", 9))
        log_sb = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=log_sb.set)
        log_sb.pack(side="right", fill="y")
        self.log_box.pack(side="left", fill="both", expand=True)
        left.add(log_frame, weight=1)

        # 오른쪽 패널: 세로 스크롤
        right_outer = ttk.Frame(main)
        main.add(right_outer, weight=1)
        rc = tk.Canvas(right_outer, highlightthickness=0, width=270)
        rsb = ttk.Scrollbar(right_outer, orient="vertical", command=rc.yview)
        rc.configure(yscrollcommand=rsb.set)
        rsb.pack(side="right", fill="y")
        rc.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(rc, padding=(4, 0))
        right_id = rc.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>", lambda e: rc.configure(scrollregion=rc.bbox("all")))
        rc.bind("<Configure>", lambda e: rc.itemconfigure(right_id, width=e.width))

        def _wheel(e):
            rc.yview_scroll(int(-e.delta / 120) or (-1 if getattr(e, "num", 0) == 4 else 1), "units")
        right_outer.bind("<Enter>", lambda e: (rc.bind_all("<MouseWheel>", _wheel),
                                               rc.bind_all("<Button-4>", _wheel), rc.bind_all("<Button-5>", _wheel)))
        right_outer.bind("<Leave>", lambda e: (rc.unbind_all("<MouseWheel>"),
                                               rc.unbind_all("<Button-4>"), rc.unbind_all("<Button-5>")))

        # 버튼
        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(0, 4))
        r1 = ttk.Frame(btns); r1.pack(fill="x")
        self.b_cam = ttk.Button(r1, text="카메라 연결", command=self.on_connect)
        self.b_cam.pack(side="left", fill="x", expand=True)
        ttk.Button(r1, text="카메라 찾기", command=self.on_probe).pack(side="left", fill="x", expand=True)
        r2 = ttk.Frame(btns); r2.pack(fill="x")
        ttk.Button(r2, text="기준 티칭", command=self.on_teach).pack(side="left", fill="x", expand=True)
        ttk.Button(r2, text="기준점 클릭", command=self.on_ref).pack(side="left", fill="x", expand=True)
        r2b = ttk.Frame(btns); r2b.pack(fill="x")
        ttk.Button(r2b, text="기준 다시 불러오기 (teach 폴더)", command=self.on_reload_teach).pack(
            side="left", fill="x", expand=True)
        r3 = ttk.Frame(btns); r3.pack(fill="x")
        self.b_srv = ttk.Button(r3, text="로봇 서버 시작", command=self.on_server)
        self.b_srv.pack(side="left", fill="x", expand=True)
        ttk.Button(r3, text="테스트 요청", command=self.on_test).pack(side="left", fill="x", expand=True)

        # 결과
        stat = ttk.LabelFrame(right, text="결과", padding=4)
        stat.pack(fill="x", pady=4)
        for k, t in [("dx", "dx (mm)"), ("dy", "dy (mm)"), ("dth", "dθ (deg)"), ("n", "마커"),
                     ("st", "상태"), ("robot", "로봇")]:
            row = ttk.Frame(stat)
            row.pack(fill="x")
            ttk.Label(row, text=t, width=8).pack(side="left")
            self.lbl[k] = ttk.Label(row, text="-", font=("Consolas", 11, "bold"))
            self.lbl[k].pack(side="left")
        self.lbl_teach = ttk.Label(stat, text="", foreground="#555", wraplength=250, justify="left")
        self.lbl_teach.pack(fill="x", pady=(4, 0))

        # 설정
        g1 = ttk.LabelFrame(right, text="카메라 / 마커", padding=4)
        g1.pack(fill="x", pady=4)
        self._field(g1, "카메라(번호/RTSP)", "camera")
        ttk.Label(g1, text=f"해상도: {CAM_W}x{CAM_H} 고정", foreground="#555").pack(anchor="w", pady=1)
        self._field(g1, "대비 보정(CLAHE)", "use_clahe", kind="check")
        self._field(g1, "디버그 표시", "show_debug", kind="check", command=self.apply_cfg)
        self._field(g1, "마커 사전", "dict_name", kind="combo",
                    values=["DICT_4X4_50", "DICT_4X4_100", "DICT_5X5_50", "DICT_6X6_50"])
        self._field(g1, "마커 ID", "marker_ids")
        self._field(g1, "마커 크기(mm)", "marker_mm")
        self._field(g1, "최소 마커 수", "min_markers")

        g3 = ttk.LabelFrame(right, text="카메라 조정 (노출·초점)", padding=4)
        g3.pack(fill="x", pady=4)
        self._field(g3, "자동 노출", "auto_exposure", kind="check", command=self.on_cam_apply)
        self._field(g3, "노출", "exposure", kind="scale", rng=(-13, 0, 1), command=self.on_cam_apply)
        self._field(g3, "자동 초점", "autofocus", kind="check", command=self.on_cam_apply)
        self._field(g3, "초점", "focus", kind="scale", rng=(0, 255, 5), command=self.on_cam_apply)
        r4 = ttk.Frame(g3); r4.pack(fill="x", pady=(2, 0))
        ttk.Button(r4, text="다시 적용", command=self.on_cam_apply).pack(side="left", fill="x", expand=True)
        ttk.Button(r4, text="드라이버 설정창", command=self.on_cam_dialog).pack(side="left", fill="x", expand=True)

        g2 = ttk.LabelFrame(right, text="로봇", padding=4)
        g2.pack(fill="x", pady=4)
        self._field(g2, "PC 포트", "server_port")
        self._field(g2, "화면→로봇 회전", "axis_rot_deg", kind="combo", values=["0", "90", "180", "270"])
        self._field(g2, "좌우 반전", "axis_mirror", kind="check")
        self._field(g2, "평균 프레임", "avg_frames")
        self._field(g2, "최대 이동(mm)", "max_shift_mm")
        self._field(g2, "최대 회전(deg)", "max_rot_deg")
        ttk.Label(right, text=f"설정: {os.path.basename(SETTINGS_PATH)}\n기준: teach/teach.json, teach.png",
                  foreground="#777", justify="left").pack(anchor="w", pady=(2, 6))

    def _field(self, parent, label, key, kind="entry", values=None, command=None, rng=None):
        cfg = self.cfg
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=1)
        ttk.Label(row, text=label, width=13).pack(side="left")
        if kind == "check":
            v = tk.BooleanVar(value=bool(cfg[key]))
            ttk.Checkbutton(row, variable=v, command=command).pack(side="left")
        elif kind == "scale":
            v = tk.DoubleVar(value=float(cfg[key]))
            lo, hi, step = rng
            val_lbl = ttk.Label(row, text=f"{float(cfg[key]):g}", width=5)

            def _move(x, v=v, step=step, lbl=val_lbl):
                q = round(float(x) / step) * step            # 단위에 맞춰 스냅
                v.set(q)
                lbl.config(text=f"{q:g}")
            sc = ttk.Scale(row, from_=lo, to=hi, variable=v, command=_move)
            sc.pack(side="left", fill="x", expand=True)
            val_lbl.pack(side="left")
            if command:
                sc.bind("<ButtonRelease-1>", lambda e: command())   # 놓을 때 카메라에 적용
        elif kind == "combo":
            v = tk.StringVar(value=str(cfg[key]))
            ttk.Combobox(row, textvariable=v, values=values, width=12, state="readonly").pack(
                side="left", fill="x", expand=True)
        else:
            v = tk.StringVar(value=str(cfg[key]))
            ttk.Entry(row, textvariable=v, width=12).pack(side="left", fill="x", expand=True)
        self.vars_[key] = v

    # ── 동작
    def apply_cfg(self, quiet=False):
        num = {"marker_mm": float, "min_markers": int, "server_port": int, "axis_rot_deg": int,
               "avg_frames": int, "max_shift_mm": float, "max_rot_deg": float,
               "cam_width": int, "cam_height": int,
               "exposure": lambda x: int(round(float(x))), "focus": lambda x: int(round(float(x)))}
        try:
            for k, v in self.vars_.items():
                val = v.get()
                self.cfg[k] = num[k](val) if k in num else val
        except (ValueError, tk.TclError) as e:
            if not quiet:
                messagebox.showerror("설정 오류", str(e), parent=self)
            return False
        try:
            save_settings(self.cfg)
        except OSError as e:
            self.log(f"설정 저장 실패: {e}")
        self.eng.reset_detector()
        return True

    @staticmethod
    def _cam_index(src):
        s = str(src).strip()
        return int(s) if s.isdigit() else None

    def cam_index_in_use(self):
        """지금 이 탭이 열고 있는 USB 카메라 번호 (없거나 RTSP 면 None). 다른 탭이 같은 카메라를 열지 않게."""
        cam = self.eng.cam
        return cam.src if (cam is not None and isinstance(cam.src, int)) else None

    def on_connect(self):
        if not self.apply_cfg():
            return
        eng = self.eng
        if eng.cam:
            self.b_cam.config(state="disabled")

            def _off():
                eng.disconnect()
                self.log("카메라 해제")
            threading.Thread(target=_off, daemon=True).start()
            self._wait_cam_off()
            return
        idx = self._cam_index(self.cfg["camera"])
        busy = self.busy_cams()
        if idx is not None and idx in busy:
            messagebox.showwarning("카메라", f"카메라 {idx}번은 탭 1(이격 검사)에서 쓰고 있습니다.\n"
                                             "다른 번호를 입력하거나 탭 1에서 해제하세요.", parent=self)
            return
        self.log(f"카메라 연결 시도: {self.cfg['camera']}")
        eng.connect(self.cfg["camera"])
        self.b_cam.config(text="카메라 해제")

    def _wait_cam_off(self):
        if self.eng.cam is not None:
            self.after(100, self._wait_cam_off)
            return
        self.b_cam.config(text="카메라 연결", state="normal")

    def on_probe(self):
        cur = self.cam_index_in_use()
        skip = set(self.busy_cams()) | ({cur} if cur is not None else set())
        self.log("카메라 찾는 중... (0~5번)" + (f", 사용 중인 {sorted(skip)}번 제외" if skip else ""))

        def _p():
            found = probe_cameras(6, self.log, skip=tuple(skip))
            self.log(f"찾은 카메라: {found if found else '없음'}" + (f"  (사용 중 {sorted(skip)})" if skip else ""))
        threading.Thread(target=_p, daemon=True).start()

    def on_teach(self):
        eng = self.eng
        if not eng.cam or not eng.cam.ok:
            messagebox.showwarning("티칭", "카메라 영상이 없습니다.", parent=self)
            return
        if eng.teach and not messagebox.askyesno("티칭", "기존 기준(teach 폴더)을 덮어쓸까요?", parent=self):
            return
        self.apply_cfg()
        eng.start_teach()
        self.log(f"티칭 중... ({self.cfg['teach_frames']}프레임 평균, 대상을 움직이지 마세요)")

    def on_reload_teach(self):
        """teach 폴더를 넣거나 바꾼 뒤 프로그램을 다시 켜지 않고 읽기."""
        try:
            t = load_teach()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("기준", f"teach.json 읽기 실패: {e}", parent=self)
            return
        if t is None:
            messagebox.showwarning("기준", f"기준 파일이 없습니다.\n{TEACH_JSON}", parent=self)
            return
        self.eng.teach = t
        self.eng.results.clear()
        self._log_teach_state()

    def on_ref(self):
        if not self.eng.teach:
            messagebox.showwarning("기준점", "먼저 기준 티칭을 하세요.", parent=self)
            return
        self.click_on = True
        self.log("화면에서 로봇 작업점(기준점)을 클릭하세요")

    def _on_click(self, ev):
        if not self.click_on:
            return
        self.click_on = False
        d = self.disp
        x = (ev.x - d["ox"]) / d["scale"]
        y = (ev.y - d["oy"]) / d["scale"]
        if self.eng.set_ref((x, y)):
            self.log(f"기준점 설정: ({x:.0f}, {y:.0f}) px")

    def on_server(self):
        if self.server:
            self.server.stop_flag = True
            self.server = None
            self.b_srv.config(text="로봇 서버 시작")
            self.log("로봇 서버 중지")
            return
        if not self.apply_cfg():
            return
        self.server = RobotServer(int(self.cfg["server_port"]), self.eng.handle_request, self.log)
        self.server.start()
        self.b_srv.config(text="로봇 서버 중지")

    def on_test(self):
        self.apply_cfg()
        self.log("테스트 요청 중... (로봇 REQ와 같은 처리)")

        def _t():
            reply, why = self.eng.handle_request()
            self.log(f"테스트 요청 → {reply}  [{why}]")
        threading.Thread(target=_t, daemon=True).start()

    def on_cam_apply(self):
        if not self.apply_cfg():
            return
        if self.eng.cam:
            self.eng.cam.set_props(cam_props(self.cfg))

    def on_cam_dialog(self):
        if not self.eng.cam:
            messagebox.showwarning("카메라", "카메라를 먼저 연결하세요.", parent=self)
            return
        self.eng.cam.open_dialog()

    # ── 화면 갱신
    def _refresh_loop(self):
        if self._closed:
            return
        try:
            self._refresh()
        except Exception as e:  # noqa: BLE001
            msg = f"화면 표시 오류: {type(e).__name__}: {e}"
            if msg != self.disp.get("err"):
                self.disp["err"] = msg
                self.log(msg)
        self.after(40, self._refresh_loop)

    def _refresh(self):
        self._flush_log()
        eng = self.eng
        with eng.lock:
            view, r, msg = eng.view, eng.last, eng.last_msg
        canvas = self.canvas
        if canvas.winfo_viewable():                 # 다른 탭을 보고 있으면 영상 그리기는 건너뜀 (계산·서버는 계속)
            cw, ch = max(canvas.winfo_width(), 50), max(canvas.winfo_height(), 50)
            if view is not None and eng.cam is not None:
                h, w = view.shape[:2]
                s = min(cw / w, ch / h)
                img = cv2.resize(view, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_AREA)
                d = self.disp
                d["img"] = _to_photo(img)
                d.update(scale=s, ox=(cw - img.shape[1]) // 2, oy=(ch - img.shape[0]) // 2, drawn=True)
                canvas.delete("all")
                canvas.create_image(d["ox"], d["oy"], anchor="nw", image=d["img"])
            else:
                canvas.delete("all")
                t = "카메라 연결 안 됨" if eng.cam is None else "카메라 영상 기다리는 중... (로그 확인)"
                canvas.create_text(cw // 2, ch // 2, text=t, fill="#aaaaaa", font=("", 11))
        lbl = self.lbl
        if r:
            lbl["dx"].config(text=f"{r['dx']:+8.2f}")
            lbl["dy"].config(text=f"{r['dy']:+8.2f}")
            lbl["dth"].config(text=f"{r['dth']:+8.3f}")
            lbl["n"].config(text=f"{r['n']} {r['ids']}")
            lbl["st"].config(text="OK" if r.get("ng", 0) == 0 else f"NG ({msg})",
                             foreground="green" if r.get("ng", 0) == 0 else "red")
        else:
            for k in ("dx", "dy", "dth", "n"):
                lbl[k].config(text="-")
            lbl["st"].config(text=msg or "-", foreground="red")
        th = self.server
        lbl["robot"].config(text="접속됨" if th and th.connected else ("대기" if th else "꺼짐"))
        t = eng.teach
        self.lbl_teach.config(text=(f"기준: {t.get('time', '-')}  ID {sorted(t['markers'])}" if t else "기준: 없음"))

    # ── 종료
    def close(self):
        if self._closed:
            return
        self._closed = True
        self.apply_cfg(quiet=True)
        if self.server:
            self.server.stop_flag = True
        self.eng.stop_flag = True
        if self.eng.cam:
            self.eng.cam.close()                    # 장치를 놓을 때까지 기다림 (최대 3초)


def run_gui():
    """단독 실행: 탭 3 과 같은 화면만 띄움."""
    root = tk.Tk()
    root.title("ArUco 위치 보정 → ABB IRB 1200")
    root.geometry("1100x620")
    root.minsize(560, 360)
    tab = ArucoTab(root)
    tab.pack(fill="both", expand=True)

    def on_close():
        tab.close()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    run_gui()