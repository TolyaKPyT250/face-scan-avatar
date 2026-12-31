# -*- coding: utf-8 -*-
"""«Создание персонажа» — отдельное окно-приложение (в духе MetaHuman / Elden Ring).

Берёт базовое лицо из профиля (скан), даёт ползунки:
  • Лицо: ширина/высота лица, челюсть, подбородок, скулы, брови, нос, рот, губы
  • Тело: плечи, грудь, талия, бёдра, руки, ноги, мускулатура, полнота
  • Внешность: тон волос
Живое 3D-превью лица, случайный персонаж, сохранение/загрузка персонажа (JSON),
экспорт: GLB (для движков), .blend (Blender), .fbx (Unity) — с запечёнными параметрами.

Запуск: python face_creator.py [профиль]
"""
import os, sys, json, time, base64, threading, subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import face_settings
import character_params as cp

PROFILE_DIR = (len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) and sys.argv[1]) or os.path.join(ROOT, "profiles", "Толик (основное)")
if not os.path.isdir(PROFILE_DIR):
    _pl = face_settings.list_profiles()
    if _pl:
        PROFILE_DIR = _pl[0]["dir"]
os.environ["FACE_DATA_DIR"] = PROFILE_DIR
CHAR_DIR = os.path.join(ROOT, "characters")
os.makedirs(CHAR_DIR, exist_ok=True)

import train_refs as tr

_center0, _scale0 = tr._anchor
ANCHOR = (_center0, _scale0 * (1.0 / 0.6))


def render_preview(values):
    """Рендер лица с параметрами (480x360 BGR)."""
    w = tr.W_JAW_FIXED
    V2 = cp.deform(tr.V_base, values, w=w)
    eye_m = {'blinkL': 0.0, 'blinkR': 0.0, 'squintL': 0.0, 'squintR': 0.0, 'wideL': 0.0, 'wideR': 0.0}
    ren, _ = tr.render_face(V2, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=1.0, anchor=ANCHOR, eye_m=eye_m)
    return ren


class CreatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Создание персонажа — Multitool Avatar Creator")
        self.geometry("1060x720")
        self.minsize(960, 640)
        self.values = dict(cp.DEFAULTS)
        self.sliders = {}
        self.value_labels = {}
        self.name = "персонаж"
        self._img = None
        self._job = None
        self._busy = False
        self._build_ui()
        self._render_now()

    # ---------------- UI ----------------
    def _build_ui(self):
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text="Создание персонажа", font=("Segoe UI", 14, "bold")).pack(side=tk.LEFT)
        ttk.Label(top, text="  профиль: " + os.path.basename(PROFILE_DIR), foreground="#678").pack(side=tk.LEFT, padx=8)

        body = ttk.Frame(self, padding=(8, 0, 8, 8))
        body.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.Y)
        self.nb = ttk.Notebook(left, width=350)
        self.nb.pack(fill=tk.BOTH, expand=True)
        self._add_tab("Лицо", [p for p in cp.FACE_PARAMS], -1.0, 1.0)
        self._add_tab("Тело", [p for p in cp.BODY_PARAMS], -1.0, 1.0)
        ext = ttk.Frame(self.nb, padding=8)
        self.nb.add(ext, text="Внешность")
        self._add_slider(ext, "hair_tone", "Тон волос", 0.0, 1.0)
        ttk.Label(ext, text="(0 — чёрные, 1 — светло-русые)").pack(anchor=tk.W, pady=(20, 0))

        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        self.preview = tk.Label(right, text="Рендер…", background="#1c1f24", foreground="#aab")
        self.preview.pack(fill=tk.BOTH, expand=True)

        btns = ttk.Frame(right)
        btns.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btns, text="Случайный персонаж", command=self.randomize).pack(side=tk.LEFT)
        ttk.Button(btns, text="Сброс", command=self.reset).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="Превью тела", command=self.preview_body).pack(side=tk.LEFT)

        btns2 = ttk.Frame(right)
        btns2.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btns2, text="Сохранить персонажа…", command=self.save_character).pack(side=tk.LEFT)
        ttk.Button(btns2, text="Загрузить персонажа…", command=self.load_character).pack(side=tk.LEFT, padx=6)

        btns3 = ttk.Frame(right)
        btns3.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btns3, text="Экспорт GLB (игры / движки)", command=lambda: self.export("glb")).pack(side=tk.LEFT)
        ttk.Button(btns3, text="Экспорт для Blender (.blend)", command=lambda: self.export("blend")).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns3, text="Экспорт для Unity (.fbx)", command=lambda: self.export("fbx")).pack(side=tk.LEFT)

        self.status = ttk.Label(self, text="Готово", padding=(8, 4), foreground="#557")
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _add_tab(self, title, params, lo, hi):
        tab = ttk.Frame(self.nb, padding=(8, 6))
        self.nb.add(tab, text=title)
        for key, label, _grp in params:
            self._add_slider(tab, key, label, lo, hi)

    def _add_slider(self, parent, key, label, lo, hi):
        row = ttk.Frame(parent); row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=18).pack(side=tk.LEFT)
        var = tk.DoubleVar(value=self.values.get(key, 0.0))
        sc = ttk.Scale(row, from_=lo, to=hi, variable=var, orient=tk.HORIZONTAL, length=180,
                       command=lambda v, k=key: self._on_slider(k, v))
        sc.pack(side=tk.LEFT, fill=tk.X, expand=True)
        vl = ttk.Label(row, text="%+.2f" % var.get(), width=6)
        vl.pack(side=tk.LEFT)
        self.sliders[key] = (sc, var, lo, hi)
        self.value_labels[key] = vl

    # ---------------- изменения ----------------
    def _on_slider(self, key, v):
        self.values[key] = float(v)
        self.value_labels[key].config(text=("%+.2f" if self.sliders[key][2] < 0 else "%.2f") % float(v))
        if key != "hair_tone":
            self._schedule_render()

    def _schedule_render(self):
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.after(120, self._render_now)

    def _render_now(self):
        self._job = None
        try:
            img = render_preview(self.values)
            ok, buf = cv2.imencode(".png", img)
            self._img = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
            self.preview.config(image=self._img, text="")
        except Exception as e:
            self.status.config(text="Ошибка рендера: %s" % e)

    def _set_slider(self, key, val):
        if key not in self.sliders:
            return
        sc, var, lo, hi = self.sliders[key]
        val = max(lo, min(hi, float(val)))
        var.set(val)
        self.values[key] = val
        self.value_labels[key].config(text=("%+.2f" if lo < 0 else "%.2f") % val)

    def randomize(self):
        rng = np.random.default_rng()
        for key, _, _ in cp.ALL_PARAMS:
            self._set_slider(key, float(np.clip(rng.normal(0, 0.45), -0.9, 0.9)))
        self._set_slider("hair_tone", float(rng.uniform(0.05, 0.9)))
        self._schedule_render()
        self.status.config(text="Случайный персонаж")

    def reset(self):
        for k, v in cp.DEFAULTS.items():
            self._set_slider(k, v)
        self._schedule_render()
        self.status.config(text="Сброс к базовому лицу")

    # ---------------- персонажи ----------------
    def save_character(self):
        name = simpledialog.askstring("Сохранить персонажа", "Имя персонажа:", initialvalue=self.name, parent=self)
        if not name:
            return
        self.name = name
        data = dict(self.values)
        data["name"] = name
        data["created"] = time.strftime("%Y-%m-%d %H:%M")
        data["base_profile"] = os.path.basename(PROFILE_DIR)
        path = os.path.join(CHAR_DIR, "".join(c if c not in '<>:"/\\|?*' else "_" for c in name) + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        self.status.config(text="Персонаж сохранён: %s" % path)
        messagebox.showinfo("Сохранено", path, parent=self)

    def load_character(self):
        path = filedialog.askopenfilename(title="Загрузить персонажа", initialdir=CHAR_DIR,
                                          filetypes=[("Персонаж", "*.json")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e), parent=self); return
        for k, v in cp.DEFAULTS.items():
            self._set_slider(k, data.get(k, v))
        self.name = data.get("name", os.path.splitext(os.path.basename(path))[0])
        self._schedule_render()
        self.status.config(text="Загружен персонаж: %s" % self.name)

    # ---------------- экспорт ----------------
    def export(self, kind):
        if self._busy:
            messagebox.showinfo("Экспорт", "Идёт экспорт, подождите", parent=self)
            return
        data = dict(self.values); data["name"] = self.name
        pjson = os.path.join(CHAR_DIR, "_export_params.json")
        with open(pjson, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        out_dir = os.path.join(CHAR_DIR, "exports")
        os.makedirs(out_dir, exist_ok=True)
        self._busy = True
        self.status.config(text="Экспорт (%s)… сборка аватара" % kind)

        def worker():
            try:
                env = os.environ.copy()
                env["FACE_DATA_DIR"] = PROFILE_DIR
                env["AVATAR_PARAMS"] = pjson
                env["AVATAR_OUT_DIR"] = out_dir
                env["PYTHONIOENCODING"] = "utf-8"
                py = sys.executable
                r = subprocess.run([py, "-X", "utf8", os.path.join(ROOT, "build_avatar.py")],
                                   cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
                tail = [l for l in (r.stdout or "").strip().splitlines() if l][-3:]
                if r.returncode != 0:
                    raise RuntimeError("\n".join(tail) or "ошибка build_avatar")
                if kind in ("blend", "fbx"):
                    self.after(0, lambda: self.status.config(text="Экспорт %s… Blender" % kind))
                    r2 = subprocess.run([py, "-X", "utf8", os.path.join(ROOT, "export_blender.py"), "--",
                                         os.path.join(out_dir, "avatar_rigged.glb"), out_dir],
                                        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace")
                    if r2.returncode != 0:
                        raise RuntimeError("export_blender: код %d" % r2.returncode)
                    msg = "Готово: %s (%s, .blend)" % (out_dir, kind)
                else:
                    msg = "Готово: %s (avatar_rigged.glb / avatar_animated.glb)" % out_dir
                self.after(0, lambda m=msg: self._done(m))
            except Exception as e:
                self.after(0, lambda err=str(e): self._done("Ошибка экспорта: " + err))

        threading.Thread(target=worker, daemon=True).start()

    def _done(self, msg):
        self._busy = False
        self.status.config(text=msg)
        messagebox.showinfo("Экспорт", msg, parent=self)

    # ---------------- превью тела ----------------
    def preview_body(self):
        try:
            import render_glb as rg
            import gen_body2 as gb
            from softrender import vertex_normals
            params = cp.body_kwargs(self.values)
            body = gb.build_body(params=params, step=1.0)
            V = body["V"].astype(np.float64); F = body["F"].astype(np.int64); Fm = body["Fmat"].astype(np.int64)
            parts = []
            for mi in range(4):
                fm = F[Fm == mi]
                if not len(fm):
                    continue
                used = np.unique(fm); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
                P = V[used]; tris = remap[fm]
                parts.append(dict(name=gb.MAT_NAMES[mi], P=P, tris=tris, Nrm=vertex_normals(P, tris),
                                  uv=None, tex=None, color=np.array(gb.MAT_COLORS[mi], np.float32)))
            allp = np.vstack([p["P"] for p in parts])
            center = (allp.min(0) + allp.max(0)) / 2
            scale = 0.95 * 700 / (allp.max(0) - allp.min(0)).max()
            imgs = [rg.render_parts(parts, 260, 700, yaw, 0, center=center, scale=scale) for yaw in (0, 90, 180)]
            sheet = np.hstack(imgs)
            ok, buf = cv2.imencode(".png", sheet)
            win = tk.Toplevel(self)
            win.title("Превью тела — %s" % self.name)
            ph = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
            lbl = tk.Label(win, image=ph, background="#1c1f24")
            lbl.image = ph
            lbl.pack()
            self.status.config(text="Превью тела готово")
        except Exception as e:
            self.status.config(text="Ошибка превью тела: %s" % e)


if __name__ == "__main__":
    app = CreatorApp()
    app.mainloop()
