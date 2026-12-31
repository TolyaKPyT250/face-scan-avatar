# -*- coding: utf-8 -*-
"""Автообучение складок (носогубных дуг) по кадрам улыбок из записей Face Rig Live.

Идея: для каждого кадра улыбки из записи берём камеру, выравниваем её по
лэндмаркам MediaPipe на модель (тот же кадр, те же веса морфов), считаем
«карту тени от улыбки» = локальные впадины на улыбке минус локальные впадины
на нейтральном кадре той же сессии. Затем подбираем параметры draw_wrin
(форма кубической дуги от крыла носа вокруг уголка рта + тёмность/ширина
широкой тени и тонкой линии), минимизируя разницу между рисуемым затемнением
и этой картой. Параметры сохраняются в wrin_params.json (ROOT и профиль).

Запуск:
  python train_wrin.py --probe   # показать подобранные кадры/цели и выйти
  python train_wrin.py --dry     # обучение без окна до сходимости
  python train_wrin.py           # окно «Face Rig Wrinkle Learning» до сходимости
"""
import os, sys, time, json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import train_refs as tr
OUT = os.path.join(ROOT, "train_out")
W0, H0 = 288, 216

SESSIONS = [
    ("face_live_20270101_010335", (0.7, 1.0, 1.3, 1.6, 1.85)),
    ("face_live_20270101_005203", (0.7, 1.0, 1.3, 1.6, 1.85)),
]
# якоря только стабильные (глазные уголки, веки, переносица, кончик носа, лоб): контур лица,
# подбородок и уголки рта улыбка сдвигает по-разному в камере и в модели (усиление ×2) — их не берём
ANCH = [33, 263, 133, 362, 159, 145, 168, 6, 4, 1, 10]
PROFILE_DIR = os.path.join(ROOT, "profiles", "Толик (основное)")

BOUNDS = {
    "sm0": (0.0, 0.6), "sm1": (0.35, 2.5),
    "k0x": (0.0, 0.30), "k0y": (-0.35, 0.25),
    "k1x": (-0.20, 0.35), "k1y": (-0.30, 0.90),
    "k2x": (0.0, 0.65), "k2y": (-0.45, 0.30),
    "k3x": (-0.30, 0.35), "k3y": (-0.10, 0.60),
    "b_thick": (1.0, 8.0), "b_dark": (0.0, 0.60), "b_blur": (0.8, 3.5),
    "c_thick": (1.0, 4.0), "c_dark": (0.0, 0.90), "c_blur": (0.3, 1.6),
    "c_t0": (0.0, 0.35), "c_t1": (0.65, 1.0),
}
STEP0 = {
    "sm0": 0.04, "sm1": 0.12,
    "k0x": 0.02, "k0y": 0.02, "k1x": 0.02, "k1y": 0.05,
    "k2x": 0.03, "k2y": 0.03, "k3x": 0.03, "k3y": 0.04,
    "b_thick": 1.0, "b_dark": 0.05, "b_blur": 0.4,
    "c_thick": 0.5, "c_dark": 0.05, "c_blur": 0.3,
    "c_t0": 0.04, "c_t1": 0.04,
}


def _mp_detector():
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    model = os.path.join(ROOT, "models", "face_landmarker.task")
    if not os.path.exists(model):
        model = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
    opts = vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def detect_lm(det, img_bgr):
    """Лэндмарки MediaPipe на BGR-кадре: (468,2) в пикселях или None."""
    import mediapipe as mp
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    h, w = img_bgr.shape[:2]
    lm = res.face_landmarks[0]
    return np.array([[p.x * w, p.y * h] for p in lm], np.float64)


def model_xy(w):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    center, scale = tr._anchor
    return np.stack([W0 / 2 + scale * (V - center)[:, 0], H0 / 2 - scale * (V - center)[:, 1]], 1)


def valley(gray):
    """Карта локальных впадин (тёмные борозды) относительно локального среднего."""
    g = gray.astype(np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    big = cv2.GaussianBlur(g, (0, 0), 4.0)
    small = cv2.GaussianBlur(g, (0, 0), 0.8)
    return np.clip((big - small) / np.maximum(big, 0.08), 0.0, 1.0)


def align_to_model(cam_bgr, lm_cam, xy):
    """Подобие модель->камера по якорным лэндмаркам; возвращает выровненный BGR (W0xH0)."""
    A = np.asarray(ANCH)
    P = xy[A].astype(np.float64)
    Q = lm_cam[A].astype(np.float64)
    M, inl = cv2.estimateAffinePartial2D(P, Q, method=cv2.LMEDS)
    if M is None:
        return None, 1e9
    pred = (P @ M[:, :2].T) + M[:, 2]
    err = float(np.sqrt(((pred - Q) ** 2).sum(1).mean()))
    al = cv2.warpAffine(cam_bgr, M, (W0, H0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return al, err


def _eval_frame(cap, det, f, flip, w):
    """Читает кадр f, ищет лицо (с учётом зеркала), выравнивает на модель.
    Возвращает (al, err, lm, io) или None."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    okf, fr = cap.read()
    if not okf:
        return None
    cam = fr[:360, :640]
    cimg = cv2.flip(cam, 1) if flip else cam
    lm = detect_lm(det, cimg)
    if lm is None:
        return None
    xy = model_xy(w)
    al, err = align_to_model(cimg, lm, xy)
    if al is None:
        return None
    io = float(np.linalg.norm(lm[33] - lm[263]))
    return al, err, lm, io


def load_session(det, name, levels):
    bs_path = os.path.join(OUT, name + "_bs.npz")
    vid_path = os.path.join(ROOT, "recordings", name + ".mp4")
    if not (os.path.exists(bs_path) and os.path.exists(vid_path)):
        print("[wrin] нет данных для", name)
        return []
    D = np.load(bs_path)
    idx = D["idx"]; BS = D["bs"]; bn = [str(x) for x in D["bs_names"]]
    names = tr.names

    def raw44(k):
        w = np.zeros(44, np.float32)
        for n in names:
            if n in bn:
                w[names.index(n)] = float(BS[k, bn.index(n)])
        return w

    import facelive_app as fa
    W = np.stack([fa.live_weights(raw44(k)) for k in range(len(idx))])
    sm = 0.5 * (W[:, names.index("mouthSmileLeft")] + W[:, names.index("mouthSmileRight")])
    blink = 0.5 * (W[:, 8] + W[:, 9])
    sq = 0.5 * (W[:, 10] + W[:, 11])
    jaw = W[:, names.index("jawOpen")]
    act = np.abs(W).sum(1)
    good_n = (sm < 0.04) & (blink < 0.06) & (sq < 0.10) & (jaw < 0.08) & (W[:, 12] < 0.1) & (W[:, 13] < 0.1)

    # кадры улыбки по уровням силы улыбки
    picks = []
    used = []
    for lv in levels:
        ok = (np.abs(sm - lv) < 0.22) & (blink < 0.22) & (jaw < 0.35)
        if not ok.any():
            continue
        order = [int(k) for k in np.argsort(np.where(ok, np.abs(sm - lv) - 0.3 * sm, 1e9))
                 if ok[k]]
        for k in order:
            if all(abs(int(idx[k]) - u) >= 10 for u in used):
                picks.append(k); used.append(int(idx[k]))
                print("   lv=%.2f -> f%d sm=%.2f blink=%.2f sq=%.2f" % (lv, int(idx[k]), sm[k], blink[k], sq[k]))
                break

    cap = cv2.VideoCapture(vid_path)
    flip = False  # у почти симметричного лица зеркало не отличить; берём как есть
    # кадры улыбки: читаем и выравниваем
    smo = []
    for k in picks:
        res = _eval_frame(cap, det, int(idx[k]), flip, W[k])
        if res is None:
            print("   f%d: лицо не найдено/не выровнялось" % int(idx[k]))
            continue
        al, err, lm, io = res
        g = cv2.cvtColor(al, cv2.COLOR_BGR2GRAY)
        w = W[k]
        wrin = {"smileL": float(w[names.index("mouthSmileLeft")]),
                "smileR": float(w[names.index("mouthSmileRight")]),
                "wideL": float(w[12]), "wideR": float(w[13]),
                "squintL": float(w[10]), "squintR": float(w[11])}
        smo.append({"name": name, "f": int(idx[k]), "k": k, "w": w, "xy": model_xy(w),
                    "wrin": wrin, "al": al, "gray": g, "val": valley(g), "err": err, "io": io})
    if not smo:
        cap.release(); return []
    io_sm = float(np.median([x["io"] for x in smo]))
    # нейтральный кадр: из спокойных кадров берём тот, что ближе по масштабу лица к улыбке
    neut = None
    cand = [int(k) for k in np.argsort(np.where(good_n, act, 1e9)) if good_n[k]][:36]
    parents = []
    for k in cand:
        res = _eval_frame(cap, det, int(idx[k]), flip, W[k])
        if res is None:
            continue
        al, err, lm, io = res
        parents.append((abs(io - io_sm) + 60.0 * float(act[k]), k, al, err, io))
        if len(parents) >= 8:
            break
    parents.sort(key=lambda t: t[0])
    if parents:
        _, k, al, err, io = parents[0]
        g = cv2.cvtColor(al, cv2.COLOR_BGR2GRAY)
        neut = {"f": int(idx[k]), "al": al, "gray": g, "val": valley(g), "err": err, "io": io}
        print("[wrin] %s: нейтраль f%d (io=%.0f vs улыбки io=%.0f, err=%.2f)" % (
            name, neut["f"], io, io_sm, err))
    cap.release()
    frames = []
    if neut is None:
        print("[wrin] %s: нейтральный кадр не найден" % name)
        return []
    vn = cv2.GaussianBlur(neut["val"], (0, 0), 1.0)
    for x in smo:
        vs = cv2.GaussianBlur(x["val"], (0, 0), 1.0)
        T = np.clip(vs - vn, 0.0, 0.6)
        frames.append({**x, "T": T.astype(np.float32), "neut_val": vn})
    return frames


def fold_mask(xy):
    """Область носогубных складок (без рта)."""
    m = np.zeros((H0, W0), np.float32)
    names = tr.names
    for pn, pm in ((129, 61), (358, 291)):
        a = xy[pn]; b = xy[pm]
        span = max(1e-6, float(np.hypot(*(b - a))))
        x0 = int(max(0, min(a[0], b[0]) - 0.42 * span)); x1 = int(min(W0, max(a[0], b[0]) + 0.18 * span))
        y0 = int(max(0, min(a[1], b[1]) - 0.18 * span)); y1 = int(min(H0, max(a[1], b[1]) + 0.36 * span))
        m[y0:y1, x0:x1] = 1.0
    # вырезаем овал рта
    c61 = xy[61].astype(np.float64); c291 = xy[291].astype(np.float64)
    cx = 0.5 * (c61[0] + c291[0]); cy = 0.5 * (c61[1] + c291[1]) + 0.05 * abs(c291[0] - c61[0])
    rx = 0.47 * abs(c291[0] - c61[0]); ry = 0.22 * abs(c291[0] - c61[0])
    Y, X = np.mgrid[0:H0, 0:W0]
    mouth = ((X - cx) / max(rx, 1)) ** 2 + ((Y - cy) / max(ry, 1)) ** 2 < 1.0
    m[mouth] = 0.0
    return m


def darkening(xy, wr, par):
    img = np.ones((H0, W0, 3), np.float32)
    tr.draw_wrin(img, xy, W0, H0, wr, par)
    return 1.0 - img.mean(axis=2)


def loss(par, frames, with_maps=False):
    """Взвешенная сумма по кадрам: relMSE (амплитуда+форма) + (1−cos) (совпадение формы).
    Вес кадра — сила сигнала T в маске (слабые улыбки почти не влияют на обучение)."""
    tot = 0.0
    wsum = 0.0
    maps = []
    for fr in frames:
        D = darkening(fr["xy"], fr["wrin"], par)
        m = fr["mask"]; T = fr["T"]
        den = float((m * T * T).sum()) + 1e-8
        rel = float((m * (D - T) ** 2).sum()) / den
        a = (m * D).ravel(); b = (m * T).ravel()
        cos = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
        w = float(fr.get("sig", 1.0))
        tot += w * (rel + (1.0 - cos))
        wsum += w
        if with_maps:
            maps.append(D)
    return (tot / max(wsum, 1e-9)), maps


def prepare_probe(par=None):
    det = _mp_detector()
    frames = []
    for name, levels in SESSIONS:
        frames += load_session(det, name, levels)
    for fr in frames:
        fr["mask"] = fold_mask(fr["xy"])
        m = fr["mask"] > 0.5
        fr["sig"] = float(fr["T"][m].mean()) * 1000.0 if m.any() else 0.0  # сила сигнала
    return frames


def show_probe(frames):
    rows = []
    for fr in frames[:8]:
        T = fr["T"]; m = fr["mask"]
        t_vis = np.zeros((H0, W0), np.float32)
        t_vis[:] = T
        t_vis = np.clip(t_vis / max(0.08, float(np.percentile(t_vis[m > 0.5], 95)) if (m > .5).any() else 0.08), 0, 1)
        tv = (cv2.applyColorMap((t_vis * 255).astype(np.uint8), cv2.COLORMAP_INFERNO) * (m[..., None] > 0.5)).astype(np.uint8)
        al = fr["al"].copy()
        mm = (m[..., None] > 0.5)
        al = np.where(mm, al, (al * 0.35).astype(np.uint8))
        row = np.hstack([al, tv])
        cv2.putText(row, "%s f%d sm=%.2f err=%.1f Tmean=%.4f Tmax=%.3f" % (
            fr["name"][-6:], fr["f"], fr["wrin"]["smileL"], fr["err"],
            float(T[m > 0.5].mean()), float(T[m > 0.5].max())), (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        rows.append(row)
    if not rows:
        return
    mont = np.vstack(rows)
    cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(os.path.join(OUT, "wrin_probe.jpg"))
    print("saved train_out/wrin_probe.jpg", mont.shape)


def _panel(fr, par, D, L, it, hist, mode):
    """Панель окна обучения: камера (выровнено) | модель | цель T | что рисуем D."""
    Wp, Hp = W0 * 2, H0 * 2
    cam = cv2.resize(fr["al"], (Wp, Hp), interpolation=cv2.INTER_NEAREST)
    T = fr["T"]; m = fr["mask"] > 0.5
    mx = max(0.08, float(np.percentile(T[m], 95)) if m.any() else 0.08)
    tv = (cv2.applyColorMap((np.clip(T / mx, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
          * m[..., None]).astype(np.uint8)
    dv = (cv2.applyColorMap((np.clip(D / mx, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
          * m[..., None]).astype(np.uint8)
    tv = cv2.resize(tv, (Wp, Hp), interpolation=cv2.INTER_NEAREST)
    dv = cv2.resize(dv, (Wp, Hp), interpolation=cv2.INTER_NEAREST)
    row = np.hstack([cam, tv, dv])
    panel = np.zeros((Hp + 60, row.shape[1], 3), np.uint8)
    panel[:Hp] = row
    cv2.putText(panel, mode + "  loss %.5f  iter %d" % (L, it), (8, Hp + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(panel, "%s f%d sm=%.2f  (cam | target T | drawn D)" % (fr["name"][-6:], fr["f"], fr["wrin"]["smileL"]),
                (8, Hp + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 230, 180), 1)
    if len(hist) > 1:
        hh = hist[-240:]
        mxh = max(hh) + 1e-9; mnh = min(hh)
        pts = [(panel.shape[1] - 220 + i, Hp + 46 - int(36 * (v - mnh) / max(1e-9, mxh - mnh)))
               for i, v in enumerate(hh)]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(panel, a, b, (0, 220, 120), 1)
    return panel


def main():
    args = sys.argv[1:]
    par = dict(tr.WRIN_DEFAULTS) if "--fresh" in args else dict(tr.WRIN_PARAMS)
    frames = prepare_probe()
    print("[wrin] кадров-референсов: %d" % len(frames))
    for fr in frames:
        print("   %s f%d sm=%.2f sig=%.1f" % (fr["name"][-6:], fr["f"], fr["wrin"]["smileL"], fr["sig"]))
    if "--probe" in args:
        show_probe(frames)
        return
    if not frames:
        print("[wrin] нет данных для обучения"); return
    dry = "--dry" in args
    gui = not dry
    rng = np.random.default_rng(7)
    keys = list(par.keys())
    L, _ = loss(par, frames)
    print("[wrin] старт loss=%.5f" % L, flush=True)
    cur = dict(par); best = dict(par); bestL = L
    steps = dict(STEP0)
    hist = [L]
    it = 0; stale = 0; t0 = time.time()
    win = "Face Rig Wrinkle Learning"
    if gui:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1730, 500)
    try:
        while True:
            # 1) предложение параметров: 1-2 случайных параметра с текущим шагом
            cand = dict(cur)
            npert = 1 if rng.random() < 0.65 else 2
            for _ in range(npert):
                k = keys[int(rng.integers(0, len(keys)))]
                lo, hi = BOUNDS[k]
                cand[k] = float(np.clip(cand[k] + float(rng.normal(0.0, steps[k])), lo, hi))
            L2, _ = loss(cand, frames)
            it += 1
            if L2 < L:
                cur, L = cand, L2
                stale = 0
            else:
                stale += 1
            hist.append(L)
            if L < bestL - 1e-7:
                bestL, best = L, dict(cur)
                saved = tr.save_wrin_params(best, dirs=(ROOT, PROFILE_DIR))
                if dry and it % 100 == 0:
                    print("[wrin] iter %d loss %.5f (best) saved %s" % (it, bestL, [os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p) for p in saved]), flush=True)
            # 2) уменьшаем шаг, если долго нет улучшения
            if stale >= 60:
                steps = {k: v * 0.72 for k, v in steps.items()}
                stale = 0
            maxrel = max(steps[k] / STEP0[k] for k in keys)
            if maxrel < 0.02 or it >= 20000:
                print("[wrin] сошлось: loss %.5f (лучший %.5f), iter %d, %.0f s" % (L, bestL, it, time.time() - t0), flush=True)
                break
            if dry:
                if it % 200 == 0:
                    print("[wrin] iter %d loss %.5f best %.5f maxstep %.3f (%.0f s)" % (
                        it, L, bestL, maxrel, time.time() - t0), flush=True)
            else:
                if it % 3 == 0:
                    fr = frames[(it // 3) % len(frames)]
                    D = darkening(fr["xy"], fr["wrin"], cur)
                    panel = _panel(fr, cur, D, L, it, hist, "LEARNING...")
                    cv2.imshow(win, panel)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    finally:
        tr.save_wrin_params(best, dirs=(ROOT, PROFILE_DIR))
        print("[wrin] сохранено: %s" % os.path.join(PROFILE_DIR, "wrin_params.json"), flush=True)
        if gui:
            try:
                cv2.destroyWindow(win)
            except Exception:
                pass
    print("[wrin] итог loss %.5f" % bestL)
    for k in keys:
        print("  %-8s %.4f" % (k, best[k]))


if __name__ == "__main__":
    main()
