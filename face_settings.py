# -*- coding: utf-8 -*-
"""Настройки живого режима (живая калибровка, усиление, потолки) и работа с профилями лиц.

Профиль — папка в profiles/<slug>/ с файлами лица:
  shape.npz, shape_sub.npz, uv_data.npz, rig_data.npz,
  face_albedo_v2.png (или face_albedo.png), eye_albedo.png, gains.npy,
  landmarks_2fps.npz, settings.json (имя, дата, настройки LIVE_*),
  preview.jpg, face_head_rigged.glb / face_head_animated.glb (если собраны).
"""
import os, json, shutil
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PROFILES_DIR = os.path.join(ROOT, "profiles")

# ---------------- значения по умолчанию (отлажены на лице из 5307957069591130222.mp4)
LIVE_CAL = {
    'eyeBlinkLeft': (0.19, 0.60),
    'eyeBlinkRight': (0.19, 0.60),
    'eyeSquintLeft': (0.50, 0.50),
    'eyeSquintRight': (0.34, 0.45),
    'eyeWideLeft': (0.0, 1.0),
    'eyeWideRight': (0.0, 1.0),
    'jawOpen': (0.10, 0.75),
    'mouthPucker': (0.05, 0.90),
    'mouthFunnel': (0.0, 0.55),
    'mouthClose': (0.0, 0.50),
}

LIVE_AMP = {
    'browInnerUp': 3.6,
    'browOuterUpLeft': 2.8, 'browOuterUpRight': 2.8,
    'browDownLeft': 2.4, 'browDownRight': 2.4,
    'mouthSmileLeft': 2.0, 'mouthSmileRight': 2.0,
    'mouthFrownLeft': 1.8, 'mouthFrownRight': 1.8,
    'mouthDimpleLeft': 2.0, 'mouthDimpleRight': 2.0,
    'mouthUpperUpLeft': 1.5, 'mouthUpperUpRight': 1.5,
    'mouthLowerDownLeft': 1.8, 'mouthLowerDownRight': 1.8,
    'mouthPressLeft': 2.0, 'mouthPressRight': 2.0,
    'mouthShrugLower': 2.0,
}

LIVE_CAP = {'mouthFrownLeft': 1.6, 'mouthFrownRight': 1.6,
            'mouthSmileLeft': 1.8, 'mouthSmileRight': 1.8}


def default_live():
    """Копия умолчаний LIVE_CAL / LIVE_AMP / LIVE_CAP."""
    return (dict(LIVE_CAL), dict(LIVE_AMP), dict(LIVE_CAP))


def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_live_settings(data_dir):
    """LIVE_CAL, LIVE_AMP, LIVE_CAP из settings.json папки профиля (или умолчания)."""
    cal, amp, cap = default_live()
    st = _load_json(os.path.join(data_dir, "settings.json"))
    if isinstance(st, dict):
        try:
            lc = st.get("live_cal", {})
            for k, v in lc.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    cal[k] = (float(v[0]), float(v[1]))
            la = st.get("live_amp", {})
            for k, v in la.items():
                amp[k] = float(v)
            lp = st.get("live_cap", {})
            for k, v in lp.items():
                cap[k] = float(v)
        except Exception:
            pass
    return cal, amp, cap


def save_live_settings(data_dir, cal=None, amp=None, cap=None):
    path = os.path.join(data_dir, "settings.json")
    st = _load_json(path) or {}
    if cal is not None:
        st["live_cal"] = {k: [float(v[0]), float(v[1])] for k, v in cal.items()}
    if amp is not None:
        st["live_amp"] = {k: float(v) for k, v in amp.items()}
    if cap is not None:
        st["live_cap"] = {k: float(v) for k, v in cap.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    return path


# ---------------- профили
DATA_FILES = [
    "shape.npz", "shape_sub.npz", "uv_data.npz", "rig_data.npz",
    "face_albedo_v2.png", "face_albedo.png", "eye_albedo.png", "gains.npy",
    "landmarks_2fps.npz", "landmarks_vid2.npz",
]
EXTRA_FILES = ["preview.jpg", "face_head_rigged.glb", "face_head_animated.glb"]


def profiles_dir():
    os.makedirs(PROFILES_DIR, exist_ok=True)
    return PROFILES_DIR


def list_profiles():
    """Список профилей: [{'slug', 'dir', 'name', 'created'}]."""
    pd = profiles_dir()
    out = []
    for name in sorted(os.listdir(pd)):
        d = os.path.join(pd, name)
        if not os.path.isdir(d):
            continue
        if not os.path.exists(os.path.join(d, "shape_sub.npz")):
            continue
        st = _load_json(os.path.join(d, "settings.json")) or {}
        out.append({
            "slug": name,
            "dir": d,
            "name": st.get("name") or name,
            "created": st.get("created") or "",
        })
    return out


def _safe_slug(name):
    bad = '<>:"/\\|?*'
    s = "".join("_" if c in bad else c for c in name.strip())
    return s or "profile"


def new_profile_dir(name):
    pd = profiles_dir()
    slug = _safe_slug(name)
    d = os.path.join(pd, slug)
    i = 2
    while os.path.exists(d):
        d = os.path.join(pd, "%s_%d" % (slug, i))
        i += 1
    os.makedirs(d, exist_ok=True)
    return d


def create_profile_from_current(name, src_dir=ROOT, live=None):
    """Сохраняет текущее лицо (файлы из корня face-scan) как профиль вместе с настройками."""
    import time as _time
    d = new_profile_dir(name)
    for fn in DATA_FILES:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(d, fn))
    # кадры для переобучения/пересборки (если есть) — необязательно
    for fn in EXTRA_FILES:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(d, fn))
    cal, amp, cap = live if live is not None else default_live()
    save_live_settings(d, cal, amp, cap)
    st = _load_json(os.path.join(d, "settings.json")) or {}
    st["name"] = name
    st["created"] = st.get("created") or _time.strftime("%Y-%m-%d %H:%M")
    with open(os.path.join(d, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    return d
