# -*- coding: utf-8 -*-
"""Ускоренное обучение: подгонка гейнов морфов под геометрию референсов.

Анализ: для каждого кадра обоих референсов считаются геометрические признаки
по лэндмаркам MediaPipe (раскрытие рта, ширина рта, раскрытие глаз).
Модель: те же признаки по вершинам меша при текущих весах морфов.
Обучение: численный градиент по 44 гейнам, несколько шагов на кадр окна.
"""
import os, sys, time
import numpy as np
import cv2
import train_refs as tr

ROOT = tr.ROOT
GAINS_PATH = os.path.join(ROOT, "gains.npy")

SUB = [13, 14, 78, 308, 61, 291, 33, 133, 159, 145, 263, 362, 386, 374]
POS = {v: i for i, v in enumerate(SUB)}


def feats(P):
    """P: (F,K,2) -> (F,4): [mouth_open, mouth_wide, eyeR_open, eyeL_open]"""
    def d(a, b):
        return np.linalg.norm(P[:, POS[a]] - P[:, POS[b]], axis=-1)
    return np.stack([
        d(14, 13) / np.maximum(d(78, 308), 1e-9),
        d(61, 291) / np.maximum(d(33, 263), 1e-9),
        d(159, 145) / np.maximum(d(33, 133), 1e-9),
        d(386, 374) / np.maximum(d(263, 362), 1e-9),
    ], -1)


def collect():
    Ws, Rs = [], []
    for ref, npz in zip(tr.refs, ["landmarks_video2_2fps.npz", "landmarks_video_ref.npz"]):
        d = np.load(os.path.join(ROOT, npz), allow_pickle=False)
        ok = d["ok"].astype(bool)
        lm = d["lm"][ok]
        wh = d["wh"][ok].astype(np.float64)
        n = len(ref["frames"])
        W = np.zeros((n, 44), np.float32)
        for nm, idx in ref["idx_map"].items():
            W[:, tr.names.index(nm)] = ref["bs"][:, idx]
        P = np.zeros((n, len(SUB), 2), np.float64)
        for k, v in enumerate(SUB):
            P[:, k, 0] = lm[:, v, 0] * wh[:, 0]
            P[:, k, 1] = lm[:, v, 1] * wh[:, 1]
        Ws.append(W)
        Rs.append(feats(P))
    return np.concatenate(Ws), np.concatenate(Rs)


W_ALL, R_ALL = collect()
SCALE = np.sqrt((R_ALL ** 2).mean(0)) + 1e-9
D_SUB = tr.deltas[:, SUB, :2].astype(np.float64)   # (44,14,2)
V_SUB = tr.V_base[SUB][:, :2].astype(np.float64)   # (14,2)


def model_feats(g):
    P = V_SUB[None] + np.tensordot(W_ALL * g[None, :], D_SUB, axes=(1, 0))
    return feats(P)


def loss_and_grad(g):
    M = model_feats(g)
    e = (M - R_ALL) / SCALE
    L = float((e ** 2).mean()) + 0.01 * float(((g - 1.0) ** 2).mean())
    eps = 1e-4
    grad = np.zeros(44)
    for j in range(44):
        g2 = g.copy()
        g2[j] += eps
        M2 = model_feats(g2)
        e2 = (M2 - R_ALL) / SCALE
        L2 = float((e2 ** 2).mean()) + 0.01 * float(((g2 - 1.0) ** 2).mean())
        grad[j] = (L2 - L) / eps
    return L, grad


SAMPLES = [(0, 0), (0, 60), (0, 77), (0, 40), (1, 33), (0, 20)]


def render_with_gains(ref_i, fi, g):
    ref = tr.refs[ref_i]
    w = np.zeros(44, np.float32)
    for n, idx in ref["idx_map"].items():
        w[tr.names.index(n)] = ref["bs"][fi][idx]
    w = w * g.astype(np.float32)
    Vlive = tr.apply_morphs(tr.V_base, w, tr.deltas)
    yaw, pitch = tr.yaw_pitch_from_matrix(ref["mat"][fi])
    em = {
        "blinkL": float(w[tr.names.index("eyeBlinkLeft")]),
        "blinkR": float(w[tr.names.index("eyeBlinkRight")]),
        "squintL": float(w[tr.names.index("eyeSquintLeft")]),
        "squintR": float(w[tr.names.index("eyeSquintRight")]),
        "wideL": float(w[tr.names.index("eyeWideLeft")]),
        "wideR": float(w[tr.names.index("eyeWideRight")]),
    }
    ren, _ = tr.render_face(
        Vlive, tr.tris, tr.uv_face, tr.tex_face, yaw=yaw, pitch=pitch,
        eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f), eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
        internal=0.6, anchor=tr._anchor, eye_m=em,
        wrin={
            "smileL": float(w[tr.names.index("mouthSmileLeft")]),
            "smileR": float(w[tr.names.index("mouthSmileRight")]),
            "wideL": float(w[tr.names.index("eyeWideLeft")]),
            "wideR": float(w[tr.names.index("eyeWideRight")]),
            "squintL": float(w[tr.names.index("eyeSquintLeft")]),
            "squintR": float(w[tr.names.index("eyeSquintRight")]),
        },
    )
    return ren, w


def make_panel(ren, ref_i, fi, g, L, it, lr, hist, mode):
    ref = tr.refs[ref_i]
    fp = ref["frames"][fi]
    try:
        src = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
        src = cv2.resize(src, (380, 280))
    except Exception:
        src = np.full((280, 380, 3), 40, np.uint8)
    panel = np.zeros((500, 940, 3), np.uint8)
    panel[30:390, 0:480] = cv2.resize(ren, (480, 360))
    panel[30:310, 500:880] = src
    cv2.putText(panel, mode, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(panel, "iter %d   loss %.5f   lr %.4f" % (it, L, lr), (10, 410),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)
    key = ["jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight",
           "eyeWideLeft", "eyeWideRight", "eyeSquintLeft", "eyeSquintRight", "mouthClose"]
    s = "  ".join("%s=%.2f" % (k, g[tr.names.index(k)]) for k in key[:5])
    s2 = "  ".join("%s=%.2f" % (k, g[tr.names.index(k)]) for k in key[5:])
    cv2.putText(panel, s, (10, 432), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 230, 180), 1)
    cv2.putText(panel, s2, (10, 452), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 230, 180), 1)
    # спарклайн loss
    if len(hist) > 1:
        hh = hist[-200:]
        mx = max(hh) + 1e-9
        pts = [(700 + i, 480 - int(50 * v / mx)) for i, v in enumerate(hh)]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(panel, a, b, (0, 220, 120), 1)
        cv2.putText(panel, "loss", (640, 485), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 120), 1)
    cv2.putText(panel, "%s  frame %d/%d" % (ref["name"], fi + 1, len(ref["frames"])),
                (500, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return panel


def main():
    dry = "--dry" in sys.argv
    g = np.ones(44)
    if os.path.exists(GAINS_PATH):
        try:
            g0 = np.load(GAINS_PATH)
            if g0.shape == (44,):
                g = g0.astype(np.float64)
                print("[learn] загружены сейвнутые gains")
        except Exception:
            pass

    if dry:
        t0 = time.time()
        L, grad = loss_and_grad(g)
        print("loss0 = %.6f  (%.3f s)" % (L, time.time() - t0))
        lr = 0.5
        for it in range(120):
            gg = np.clip(g - lr * grad / (np.abs(grad).max() + 1e-12), 0.25, 3.0)
            L2, grad2 = loss_and_grad(gg)
            if L2 < L:
                g, L, grad = gg, L2, grad2
                lr = min(2.0, lr * 1.05)
            else:
                lr *= 0.5
                if lr < 1e-5:
                    break
            if it % 10 == 0:
                print("iter %3d loss %.6f lr %.4f" % (it, L, lr))
        print("final loss %.6f" % L)
        for k in ["jawOpen", "mouthSmileLeft", "eyeBlinkLeft", "eyeWideLeft", "eyeSquintLeft", "mouthClose"]:
            print("  %-16s %.3f" % (k, g[tr.names.index(k)]))
        np.save(GAINS_PATH, g.astype(np.float32))
        print("saved gains.npy")
        return

    win = "Face Rig Learning"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 940, 500)
    hist = []
    t0 = time.time()
    L, grad = loss_and_grad(g)
    hist.append(L)
    print("[learn] start loss %.6f" % L)
    lr = 0.5
    it = 0
    si = 0
    replay = False
    last_print = 0
    fail = 0
    while True:
        if not replay:
            for _ in range(4):  # несколько градиентных шагов на кадр окна
                gg = np.clip(g - lr * grad / (np.abs(grad).max() + 1e-12), 0.25, 3.0)
                L2, grad2 = loss_and_grad(gg)
                if L2 < L:
                    g, L, grad = gg, L2, grad2
                    lr = min(2.0, lr * 1.05)
                    fail = 0
                else:
                    lr *= 0.5
                    fail += 1
                    if lr < 1e-5 or fail > 6:
                        replay = True
                        np.save(GAINS_PATH, g.astype(np.float32))
                        print("[learn] converged loss %.6f iter %d (%.1fs) — gains saved" % (L, it, time.time() - t0))
                        break
                it += 1
                hist.append(L)
                if it - last_print >= 20:
                    print("[learn] iter %d loss %.6f lr %.4f" % (it, L, lr))
                    last_print = it
                    np.save(GAINS_PATH, g.astype(np.float32))
        # рендер сэмпла с текущими гейнами
        ref_i, fi = SAMPLES[si % len(SAMPLES)]
        ren, _ = render_with_gains(ref_i, fi, g)
        mode = "LEARNED - replay" if replay else "LEARNING..."
        panel = make_panel(ren, ref_i, fi, g, L, it, lr, hist, mode)
        cv2.imshow(win, panel)
        k = cv2.waitKey(1) & 0xFF
        si += 1
        if k == ord("q"):
            break
        if replay:
            time.sleep(0.03)
    np.save(GAINS_PATH, g.astype(np.float32))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
