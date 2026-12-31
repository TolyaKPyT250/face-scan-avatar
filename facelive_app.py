# -*- coding: utf-8 -*-
"""Face Rig Live — настольное тестовое приложение.
Камера (OpenCV) → MediaPipe Face Landmarker (468 точек, 52 блендшейпа, поза) →
→ применяется к ригу (43 морфа + 2 глаза) → отрисовка 3D-превью + полоски весов + камера.
Клавиши: q — выход, v — источник (camera / clip1 / clip2 / static), r — сброс поворота.
Запуск: python facelive_app.py [camera_index]   (по умолчанию 0)
"""
import os, sys, time
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
if not os.path.isdir(DATA_DIR):
    DATA_DIR = ROOT
os.environ["FACE_DATA_DIR"] = DATA_DIR  # чтобы train_refs загрузил данные того же профиля
sys.path.insert(0, ROOT)
from softrender import vertex_normals, look_rotation, rasterize

# ---------------- загрузка рига
S = np.load(os.path.join(DATA_DIR, "shape_sub.npz"))
V_base = S["V"].astype(np.float64)          # см
tris = S["tris"].astype(np.int64)
UVd = np.load(os.path.join(DATA_DIR, "uv_data.npz"))
uv_face = UVd["uv"].astype(np.float32)
R = np.load(os.path.join(DATA_DIR, "rig_data.npz"), allow_pickle=False)
names = [str(x) for x in R["names"]]
deltas = R["deltas"].astype(np.float64)     # (43,N,3) см
w_jaw = R["w_jaw"].astype(np.float64)
_eyeL_v = R["eyeL_v"].astype(np.float64); _eyeL_uv = R["eyeL_uv"].astype(np.float32); _eyeL_f = R["eyeL_f"].astype(np.int64)
_eyeR_v = R["eyeR_v"].astype(np.float64); _eyeR_uv = R["eyeR_uv"].astype(np.float32); _eyeR_f = R["eyeR_f"].astype(np.int64)
eye_cL = R["eye_centerL"].astype(np.float64); eye_cR = R["eye_centerR"].astype(np.float64); eye_r = float(R["eye_r"])

def load_tex(path, size=None):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA) if size else img

_f_albedo = os.path.join(DATA_DIR, "face_albedo_v2.png")
if not os.path.exists(_f_albedo):
    _f_albedo = os.path.join(DATA_DIR, "face_albedo.png")
tex_face = load_tex(_f_albedo, (512, 512))
tex_eye = load_tex(os.path.join(DATA_DIR, "eye_albedo.png"), (256, 128))

# ---------------- фиксы из train_refs: челюсть, брови/глаза, веки, складки
try:
    import train_refs as _tr
    deltas = _tr.deltas.astype(np.float64)   # дельты с фиксом челюсти и бровей
    _rf_fixed = _tr.render_face               # рендер с веками по проёму и складками
except Exception as _e:
    _tr = None
    _rf_fixed = None
    print("[warn] train_refs not loaded:", _e)

GAINS_PATH = os.path.join(DATA_DIR, "gains.npy")
try:
    gains = np.load(GAINS_PATH).astype(np.float32) if os.path.exists(GAINS_PATH) else np.ones(44, np.float32)
    if gains.shape != (44,):
        gains = np.ones(44, np.float32)
except Exception:
    gains = np.ones(44, np.float32)

# ---------------- живая калибровка весов
# Умолчания и переопределение из settings.json профиля (FACE_DATA_DIR).
try:
    from face_settings import load_live_settings as _load_live
    LIVE_CAL, LIVE_AMP, LIVE_CAP = _load_live(DATA_DIR)
except Exception as _e:
    print("[warn] face_settings not loaded:", _e)
    LIVE_CAL, LIVE_AMP, LIVE_CAP = {}, {}, {}

def live_weights(raw):
    """Сырые blendshape-веса (44) -> веса морфов для живого режима."""
    w = np.zeros(44, np.float32)
    for j, n in enumerate(names):
        v = float(raw[j])
        if n in LIVE_CAL:
            off, span = LIVE_CAL[n]
            v = max(0.0, min(1.0, (v - off) / span))
        elif n in LIVE_AMP:
            v = float(np.clip(v * LIVE_AMP[n], 0.0, 4.5))
        else:
            v = float(np.clip(v * gains[j], 0.0, 1.0))
        if n in LIVE_CAP:
            v = min(v, LIVE_CAP[n])
        w[j] = v
    # симметрия L/R только для губ: MediaPipe на чуть повёрнутой голове даёт перекос
    # (mouthLowerDownRight 0.77 против Left 0.35) — из-за этого улыбка выглядит кривой.
    # Брови НЕ усредняем: иначе поднятая одна бровь поднимает обе.
    for a, b in (('mouthSmileLeft', 'mouthSmileRight'), ('mouthFrownLeft', 'mouthFrownRight'),
                 ('mouthUpperUpLeft', 'mouthUpperUpRight'), ('mouthLowerDownLeft', 'mouthLowerDownRight'),
                 ('mouthStretchLeft', 'mouthStretchRight'), ('mouthPressLeft', 'mouthPressRight'),
                 ('mouthDimpleLeft', 'mouthDimpleRight'), ('cheekSquintLeft', 'cheekSquintRight')):
        if a in names and b in names:
            ia, ib = names.index(a), names.index(b)
            m = 0.5 * (w[ia] + w[ib])
            w[ia] = m; w[ib] = m
    # щёки и ямочки от улыбки (MediaPipe cheekSquint в живом режиме всегда 0)
    for side in ('Left', 'Right'):
        s_i = names.index('mouthSmile' + side) if ('mouthSmile' + side) in names else None
        c_i = names.index('cheekSquint' + side) if ('cheekSquint' + side) in names else None
        d_i = names.index('mouthDimple' + side) if ('mouthDimple' + side) in names else None
        if s_i is not None:
            sm = w[s_i]
            if c_i is not None:
                w[c_i] = max(w[c_i], min(1.0, 0.30 * sm))
            if d_i is not None:
                w[d_i] = max(w[d_i], min(1.0, 0.20 * sm))
    # широко открытый рот: jawOpen ×3.2 (до 3.6); при «трубочке» приглушаем,
    # но только когда pucker действительно высокий (а не 0.6 на широком «О»)
    jp = names.index('mouthPucker') if 'mouthPucker' in names else None
    jf = names.index('mouthFunnel') if 'mouthFunnel' in names else None
    jj = names.index('jawOpen') if 'jawOpen' in names else None
    if jj is not None:
        w[jj] = min(3.6, w[jj] * 3.2)
        puck = max(w[jp] if jp is not None else 0.0, 0.7 * (w[jf] if jf is not None else 0.0))
        decay = min(1.0, max(0.0, (puck - 0.5) * 2.0))
        w[jj] *= (1.0 - 0.65 * decay)
    return w

# ---------------- медиапайп
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

MODEL = os.path.join(ROOT, "models", "face_landmarker.task")
if not os.path.exists(MODEL):
    MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
opts = vision.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3,
)
detector = vision.FaceLandmarker.create_from_options(opts)

def get_bs_map(bs_list):
    """face_landmarker result -> массив 52 (с NaN) и связка имён."""
    if not bs_list:
        return np.full(52, np.nan, np.float32)
    return np.array([float(b.score) for b in bs_list], np.float32)

def apply_morphs(Vbase, weights, mlist):
    V = Vbase.copy()
    total = np.zeros_like(V)
    for j, v in enumerate(weights):
        if v > 0.001 and j < len(mlist):
            total += mlist[j] * v
    return V + total

def yaw_pitch_from_matrix(M):
    Rm = M[:3, :3]
    yaw = np.degrees(np.arctan2(Rm[2, 0], np.hypot(Rm[2, 1], Rm[2, 2])))
    pitch = np.degrees(np.arctan2(-Rm[2, 1], Rm[2, 2]))
    return yaw, pitch

# ---------------- рендер
def render_face(V, tris, uv, tex, yaw=0.0, pitch=0.0, W=480, H=360, eyeV=None, eyeF=None, eyeUv=None, internal=None, anchor=None, eye_m=None):
    W0, H0 = int(W*(internal or 1.0)), int(H*(internal or 1.0))
    if anchor is not None:
        center, scale = anchor
    else:
        center = (V.min(0) + V.max(0)) / 2
        ext = (V.max(0) - V.min(0))
        scale = 0.86 * min(W0, H0) / ext.max()
    Rm = look_rotation(yaw, pitch)
    Vc = (V - center) @ Rm.T
    xy = np.stack([W0 / 2 + scale * Vc[:, 0], H0 / 2 - scale * Vc[:, 1]], 1)
    depth = -Vc[:, 2]
    vn = vertex_normals(V, tris)
    abuf, zbuf, mask = rasterize(xy, depth, vn, tris, W0, H0)
    L = np.array([0.3, 0.35, 0.9], float); L /= np.linalg.norm(L)
    shade = 0.55 + 0.45 * np.clip(np.clip(abuf @ L, -1, 1) * 0.5 + 0.5, 0, 1)
    th, tw = tex.shape[:2]
    uvpix = uv * np.array([tw, th], np.float32)
    uvbuf, _, _ = rasterize(xy, depth, uvpix, tris, W0, H0)
    mapx = np.clip(uvbuf[..., 0] - 0.5, 0, tw - 1).astype(np.float32)
    mapy = np.clip(uvbuf[..., 1] - 0.5, 0, th - 1).astype(np.float32)
    col = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR)
    col = col.astype(np.float32) / 255.0
    img = np.clip(col * shade[..., None], 0, 1)
    # глаза
    if eyeV is not None:
        for k, (ve, vf, vu) in enumerate(zip(eyeV, eyeF, eyeUv)):
            side = 'L' if k == 0 else 'R'
            blink = squint = wide = 0.0
            if eye_m is not None:
                blink = float(eye_m.get('blink' + side, 0.0))
                squint = float(eye_m.get('squint' + side, 0.0))
                wide = float(eye_m.get('wide' + side, 0.0))
            xc = (ve.min(0) + ve.max(0)) / 2
            sx = (1.0 - 0.55 * squint) * (1.0 + 0.12 * wide)
            sy = (1.0 - 0.58 * squint) * (1.0 + 0.22 * wide)
            sz = (1.0 - 0.25 * squint)
            rel = ve - xc
            ve = xc + rel * np.array([sx, sy, sz])
            Vc2 = (ve - center) @ Rm.T
            xy2 = np.stack([W0 / 2 + scale * Vc2[:, 0], H0 / 2 - scale * Vc2[:, 1]], 1)
            d2 = -Vc2[:, 2]
            n2 = vertex_normals(ve, vf)
            ab2, zb2, m2 = rasterize(xy2, d2, n2, vf, W0, H0)
            sh2 = 0.55 + 0.45 * np.clip(np.clip(ab2 @ L, -1, 1) * 0.5 + 0.5, 0, 1)
            uv2 = vu * np.array([256, 128], np.float32)
            ub2, _, _ = rasterize(xy2, d2, uv2, vf, W0, H0)
            mx2 = np.clip(ub2[..., 0] - 0.5, 0, 255).astype(np.float32)
            my2 = np.clip(ub2[..., 1] - 0.5, 0, 127).astype(np.float32)
            ec = cv2.remap(tex_eye, mx2, my2, cv2.INTER_LINEAR).astype(np.float32) / 255.0
            # глаза рисуются поверх лица (как наклейка) — именно так они должны быть видны;
            # иначе по z-буферу глубже лица и не видны вообще
            closer = m2
            img[closer] = np.clip(ec[closer] * sh2[closer, None], 0, 1)
            zbuf[closer] = zb2[closer]
            # Век: закрывает глаз сверху вниз, как настоящая крышка.
            # Масштабирование глаза по Z не делает этого — только век.
            if blink > 0.01:
                ex0 = max(0, int(np.floor(xy2[:, 0].min())) - 2)
                ex1 = min(W0 - 1, int(np.ceil(xy2[:, 0].max())) + 2)
                ey0 = max(0, int(np.floor(xy2[:, 1].min())) - 1)
                ey1 = min(H0 - 1, int(np.ceil(xy2[:, 1].max())) + 1)
                eye_h = ey1 - ey0 + 1
                lid_frac = min(1.0, blink * 1.08)
                # цвет века — тон кожи с лба/над бровью
                above = img[max(0, ey0 - 5):ey0, ex0:ex1 + 1]
                if above.size and above.shape[0] > 0 and above.shape[1] > 0:
                    lid_col = above.reshape(-1, 3).mean(axis=0)
                else:
                    lid_col = np.array([0.78, 0.68, 0.55], np.float32)
                lid_col = np.clip(lid_col * 0.95, 0, 1)
                cx = (ex0 + ex1) / 2.0
                half = max(1.0, (ex1 - ex0) / 2.0)
                for x in range(ex0, ex1 + 1):
                    nx = (x - cx) / half
                    arc = max(0.0, 1.0 - nx * nx)  # 1 в центре, 0 по краям
                    depth = lid_frac * eye_h * (0.55 + 0.45 * arc)
                    lid_bottom = int(ey0 + depth)
                    if lid_bottom > ey0 and lid_bottom <= ey1:
                        img[ey0:lid_bottom + 1, x] = lid_col
                        # складка по нижней кромке века — тонкая тёмная линия
                        img[lid_bottom, x] = np.clip(lid_col * 0.68, 0, 1)
    out = (img[..., ::-1] * 255).astype(np.uint8)
    if (internal or 1.0) < 1.0 and (W0, H0) != (W, H):
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
    return out, mask

def draw_bars(img, weights, names_midi, x0=10, y0=10, h=14, wmax=150):
    cv2.putText(img, "Face Rig Live", (x0, y0 + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
    y = y0 + 18
    for j, n in enumerate(names_midi):
        v = weights[j] if j < len(weights) else 0.0
        v = float(v)
        cv2.rectangle(img, (x0, y), (x0 + wmax, y + h - 2), (60, 60, 60), -1)
        cv2.rectangle(img, (x0, y), (x0 + int(wmax * max(0, min(1, v))), y + h - 2), (0, 210, 200), -1)
        cv2.putText(img, n, (x0 + wmax + 6, y + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)
        y += h + 3
        if y > img.shape[0] - 18:
            break
    return img

# ---------------- запись + разбиение
def split_video_into_frames(video_path, out_root, max_frames=None):
    base = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(out_root, base)
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[split] cannot open", video_path); return 0
    n = 0
    ok_write = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        dest = os.path.join(out_dir, "frame_%05d.png" % n)
        # Cyrillic in path: cv2.imwrite silently fails on Windows, so encode and write bytes
        enc, buf = cv2.imencode(".png", frame)
        if enc:
            with open(dest, "wb") as f:
                f.write(buf.tobytes())
            ok_write += 1
        n += 1
        if max_frames and n >= max_frames: break
    cap.release()
    print("[split] %d frames -> %s (%d written)" % (n, out_dir, ok_write))
    return ok_write

def main():
    argv = sys.argv[1:]
    auto_sec = 0.0
    cam = 0
    ref_mode = False
    for i in range(len(argv) - 1, -1, -1):
        a = argv[i]
        if a == '--ref':
            ref_mode = True
            argv = argv[:i] + argv[i + 1:]
        elif a.startswith('--auto'):
            try:
                auto_sec = float(argv[i + 1]) if i + 1 < len(argv) else 15.0
                argv = argv[:i] + argv[i + 2:]
            except Exception:
                auto_sec = 15.0
                argv = argv[:i] + argv[i + 1:]
    for a in argv:
        if a.isdigit() and cam == 0:
            cam = int(a)
    cam = int(argv[0]) if argv and argv[0].isdigit() else cam
    cap = None
    for idx in (cam, 0, 1, 2):
        c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if c.isOpened():
            cap = c; break
    if cap is None:
        print("camera not found"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    source = "camera"
    _lm1 = os.path.join(DATA_DIR, "landmarks_2fps.npz")
    _lm2 = os.path.join(DATA_DIR, "landmarks_vid2.npz")
    if not os.path.exists(_lm1) and os.path.exists(os.path.join(ROOT, "landmarks_2fps.npz")):
        _lm1 = os.path.join(ROOT, "landmarks_2fps.npz")
    clip1 = np.load(_lm1, allow_pickle=False) if os.path.exists(_lm1) else None
    clip2 = np.load(_lm2, allow_pickle=False) if os.path.exists(_lm2) else clip1
    bs_names_all = [str(x) for x in (clip1["bs_names"] if clip1 is not None else clip2["bs_names"])] if (clip1 is not None or clip2 is not None) else []
    idx_map = {n: bs_names_all.index(n) for n in names if n in bs_names_all}
    clip1_ws = clip1["bs"][clip1["ok"].astype(bool)].astype(np.float32) if clip1 is not None else np.zeros((0, 52), np.float32)
    clip2_ws = clip2["bs"][clip2["ok"].astype(bool)].astype(np.float32) if clip2 is not None else np.zeros((0, 52), np.float32)
    t1 = [0.0]; t2 = [0.0]
    i1 = i2 = 0
    frame = 0
    ptime = time.time()
    yaw = 0.0; pitch = 0.0
    static_w = np.zeros(44, np.float32)
    vertical_flip = False

    # якорь рамочного стиля: центр и масштаб считаются один раз от rest-pose,
    # чтобы лицо не "дышалось" (не масштабировалось/сдвигалось) при мимике
    _ext0 = (V_base.max(0) - V_base.min(0)).max()
    _center0 = (V_base.min(0) + V_base.max(0)) / 2
    _W0, _H0 = int(480 * 0.6), int(360 * 0.6)
    _anchor = (_center0, 0.86 * min(_W0, _H0) / _ext0)

    # --- запись ---
    rec_dir = os.path.join(ROOT, "recordings")
    frames_dir = os.path.join(ROOT, "frames")
    os.makedirs(rec_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)
    if ref_mode:
        canvas_w, canvas_h = 640, 360   # референс: только камера, без модели и полосок
    else:
        canvas_w, canvas_h = 640 + 480, 360
    state = {"writer": None, "rec_path": None, "rec_fps": 20.0}

    def start_recording(fps_guess):
        fg = float(fps_guess) if (fps_guess and np.isfinite(fps_guess)) else 20.0
        state["rec_fps"] = max(1.0, min(60.0, fg))
        ts = time.strftime("%Y%m%d_%H%M%S")
        for ext, codec in (("mp4", "mp4v"), ("avi", "XVID")):
            rec_path = os.path.join(rec_dir, "ref_%s.%s" % (ts, ext) if ref_mode else "face_live_%s.%s" % (ts, ext))
            w = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*codec),
                                state["rec_fps"], (canvas_w, canvas_h))
            if w.isOpened():
                state["writer"] = w; state["rec_path"] = rec_path
                print("[rec] start -> %s (%.1f fps)" % (rec_path, state["rec_fps"]))
                return
        print("[rec] VideoWriter failed for mp4 and avi")

    def stop_recording():
        w = state["writer"]
        if w is not None:
            w.release(); state["writer"] = None
            print("[rec] stop  ->", state["rec_path"])

    # авто-запись (режим референса): старт после прогрева, стоп через N секунд
    auto_warmup = 2.0          # секунд прогрева камеры перед стартом записи
    auto_started = False
    auto_start_time = 0.0
    t0 = time.time()
    while True:
        ok_c, fr = cap.read()
        if not ok_c:
            break
        fr = cv2.resize(fr, (640, 360))
        bsm = np.zeros(52, np.float32)
        mat = np.eye(4, dtype=np.float32)
        vset = source == "camera"
        if vset:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.face_landmarks:
                bsm = get_bs_map(res.face_blendshapes[0]) if res.face_blendshapes else bsm
                mat = np.array(res.facial_transformation_matrixes[0], np.float32) if res.facial_transformation_matrixes else mat
                yaw, pitch = yaw_pitch_from_matrix(mat)
        else:
            if source == "clip1":
                ws = clip1_ws[min(i1, len(clip1_ws) - 1)]
                i1 = (i1 + 1) % max(1, len(clip1_ws))
            elif source == "clip2":
                ws = clip2_ws[min(i2, len(clip2_ws) - 1)]
                i2 = (i2 + 1) % max(1, len(clip2_ws))
            else:
                ws = static_w[:52] if len(static_w) >= 52 else np.zeros(52, np.float32)
            bsm[:] = 0.0
            if len(ws) >= 52:
                for n, i in idx_map.items():
                    j = names.index(n)
                    bsm[i] = ws[i]
        # веса для превью: все 44 морфа, включая jaw* — в превью нет костей, поэтому
        # челюсть двигается только морфами (в GLB animation челюсть — bone-driven, не трогаем там)
        weights_raw = np.zeros(44, np.float32)
        for n, i in idx_map.items():
            weights_raw[names.index(n)] = bsm[i]
        weights = live_weights(weights_raw)
        Vlive = apply_morphs(V_base, weights, deltas)
        eye_m = {'blinkL': float(weights[8]), 'blinkR': float(weights[9]),
                 'squintL': float(weights[10]), 'squintR': float(weights[11]),
                 'wideL': float(weights[12]), 'wideR': float(weights[13])}
        ctime = time.time()
        fps = 1.0 / max(0.001, ctime - ptime); ptime = ctime
        rec_tag = "  [REC]" if state["writer"] is not None else ""
        canvas = None
        if ref_mode:
            # референс: только камера, без модели и полосок
            fr_disp = cv2.flip(fr, 1) if (vset and vertical_flip) else fr
            canvas = fr_disp
            cv2.putText(canvas, "ref fps=%.0f" % fps, (10, canvas.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        else:
            _wr = {'smileL': float(weights[names.index('mouthSmileLeft')]),
                   'smileR': float(weights[names.index('mouthSmileRight')]),
                   'wideL': float(weights[12]), 'wideR': float(weights[13]),
                   'squintL': float(weights[10]), 'squintR': float(weights[11])}
            _rf = _rf_fixed if _rf_fixed is not None else render_face
            ren_low, _ = _rf(Vlive, tris, uv_face, tex_face, yaw=yaw, pitch=pitch,
                             eyeV=(_eyeL_v, _eyeR_v), eyeF=(_eyeL_f, _eyeR_f), eyeUv=(_eyeL_uv, _eyeR_uv),
                             internal=0.6, anchor=_anchor, eye_m=eye_m, wrin=_wr)
            ren = ren_low
            # панель: камера (зеркалим) + рендер бок о бок
            fr_disp = cv2.flip(fr, 1) if (vset and vertical_flip) else fr
            canvas = np.hstack([fr_disp, ren])
            canvas = draw_bars(canvas, weights, names, x0=20, y0=20, h=13, wmax=140)
            cv2.putText(canvas, "src=%s fps=%.0f (v=cycle r=reset s=rec q=quit)%s" % (source, fps, rec_tag),
                        (10, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # авто-запись: старт после прогрева, стоп через auto_sec секунд
        if auto_sec > 0 and source == "camera":
            now = time.time()
            if not auto_started and now - t0 >= auto_warmup:
                start_recording(fps); auto_started = True; auto_start_time = now
            elif auto_started and now - auto_start_time >= auto_sec:
                stop_recording(); break

        if state["writer"] is not None:
            if canvas.shape[1] == canvas_w and canvas.shape[0] == canvas_h:
                state["writer"].write(canvas)
            else:
                state["writer"].write(cv2.resize(canvas, (canvas_w, canvas_h)))

        cv2.imshow("Face Rig Live", canvas)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('v') and not ref_mode:
            source = {"camera": "clip1", "clip1": "clip2", "clip2": "static", "static": "camera"}[source]
            print("source ->", source)
        elif k == ord('r'):
            yaw = pitch = 0.0
        elif k == ord('s'):
            if state["writer"] is None:
                start_recording(fps)
            else:
                stop_recording()
    stop_recording()
    cap.release(); cv2.destroyAllWindows()

    rec_path = state["rec_path"]
    if rec_path and os.path.exists(rec_path):
        split_video_into_frames(rec_path, frames_dir)
    print("done")

if __name__ == "__main__":
    main()