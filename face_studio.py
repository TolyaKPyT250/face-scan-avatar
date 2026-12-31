# -*- coding: utf-8 -*-
"""Face Studio — приложение для работы с профилями 3D-лица.

Возможности:
  • «Новое лицо из видео…» — выбираете видео, приложение собирает 3D-модель лица
    (кадры → ландмарки → форма → текстура → риг → GLB → превью) и сохраняет новый профиль.
  • «Загрузить в Face Rig Live» — открывает живое приложение с выбранным профилем
    (его лицо + его настройки из settings.json).
  • Профиль «Толик (основное)» уже сохранён из текущего лица вместе с настройками.
"""
import os, sys, time, queue, threading, subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import face_settings

try:
    from PIL import Image, ImageTk
except Exception:
    Image = ImageTk = None


class FaceStudio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Studio — 3D-модель лица из видео")
        self.geometry("1040x640")
        self.minsize(920, 560)
        self.profiles = []
        self.current = None
        self._img = None
        self._log_q = queue.Queue()
        self._building = False
        self._build_win = None
        self._build_text = None

        self._build_ui()
        self.refresh_profiles()
        self.after(100, self._poll_log)

    # ---------------- UI
    def _build_ui(self):
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text="Face Studio — 3D-модель лица из видео",
                  font=("Segoe UI", 14, "bold")).pack(side=tk.LEFT)
        ttk.Button(top, text="Новое лицо из видео…", command=self.new_profile).pack(side=tk.RIGHT)
        ttk.Button(top, text="Обновить", command=self.refresh_profiles).pack(side=tk.RIGHT, padx=6)

        body = ttk.Frame(self, padding=(8, 0, 8, 8))
        body.pack(fill=tk.BOTH, expand=True)

        # --- список профилей
        left = ttk.LabelFrame(body, text="Сохранённые лица (профили)", padding=6)
        left.pack(side=tk.LEFT, fill=tk.Y)
        self.listbox = tk.Listbox(left, width=32, height=20, exportselection=False)
        self.listbox.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        btns = ttk.Frame(left)
        btns.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))
        ttk.Button(btns, text="Удалить профиль", command=self.delete_profile).pack(side=tk.LEFT)

        # --- правая часть
        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))

        self.preview_lbl = ttk.Label(right, text="Выберите профиль слева",
                                     anchor=tk.CENTER, background="#20242c", foreground="#cfd6e0")
        self.preview_lbl.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.info_lbl = ttk.Label(right, text="", justify=tk.LEFT, anchor=tk.W,
                                  font=("Consolas", 10))
        self.info_lbl.pack(side=tk.TOP, fill=tk.X, pady=4)

        act = ttk.Frame(right)
        act.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(act, text="▶ Загрузить в Face Rig Live",
                   command=self.launch_live).pack(side=tk.LEFT)
        ttk.Button(act, text="Открыть папку профиля",
                   command=self.open_folder).pack(side=tk.LEFT, padx=6)
        ttk.Button(act, text="Сохранить текущее лицо как профиль…",
                   command=self.save_current_as_profile).pack(side=tk.RIGHT)

        self.status = ttk.Label(self, text="Готово", padding=(8, 4), foreground="#88a")
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    # ---------------- профили
    def refresh_profiles(self, select_dir=None):
        self.profiles = face_settings.list_profiles()
        self.listbox.delete(0, tk.END)
        for p in self.profiles:
            dt = ("  · " + p["created"]) if p["created"] else ""
            self.listbox.insert(tk.END, p["name"] + dt)
        if not self.profiles:
            self.current = None
            self.preview_lbl.config(image="", text="Профилей пока нет — нажмите «Новое лицо из видео…»")
            self.info_lbl.config(text="")
            return
        idx = 0
        if select_dir:
            for i, p in enumerate(self.profiles):
                if os.path.normcase(p["dir"]) == os.path.normcase(select_dir):
                    idx = i
                    break
        elif self.current:
            for i, p in enumerate(self.profiles):
                if os.path.normcase(p["dir"]) == os.path.normcase(self.current["dir"]):
                    idx = i
                    break
        self.listbox.selection_set(idx)
        self._show_profile(self.profiles[idx])

    def _on_select(self, _evt=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        self._show_profile(self.profiles[sel[0]])

    def _show_profile(self, p):
        self.current = p
        prev = os.path.join(p["dir"], "preview.jpg")
        if ImageTk is not None and os.path.exists(prev):
            try:
                img = Image.open(prev).convert("RGB")
                w = max(480, self.preview_lbl.winfo_width() - 4)
                h = max(360, self.preview_lbl.winfo_height() - 4)
                sc = min(w / img.width, h / img.height)
                img = img.resize((int(img.width * sc), int(img.height * sc)))
                self._img = ImageTk.PhotoImage(img)
                self.preview_lbl.config(image=self._img, text="")
            except Exception:
                self.preview_lbl.config(image="", text=p["name"])
        else:
            self.preview_lbl.config(image="", text=p["name"])
        st = face_settings._load_json(os.path.join(p["dir"], "settings.json")) or {}
        files = [f for f in ("face_head_rigged.glb", "face_head_animated.glb", "face_albedo_v2.png",
                             "rig_data.npz", "shape_sub.npz", "landmarks_2fps.npz") if os.path.exists(os.path.join(p["dir"], f))]
        info = "Имя: %s\nПапка: %s\nСоздан: %s\nВидео: %s\nФайлы: %s" % (
            p["name"], p["dir"], p.get("created") or "—", st.get("source_video", "—"), ", ".join(files))
        self.info_lbl.config(text=info)
        self.status.config(text="Выбран профиль: %s" % p["name"])

    def open_folder(self):
        if not self.current:
            return
        try:
            os.startfile(self.current["dir"])
        except Exception:
            pass

    def delete_profile(self):
        if not self.current:
            return
        if not messagebox.askyesno("Удалить профиль",
                                   "Удалить профиль «%s»? Файлы будут стёрты." % self.current["name"]):
            return
        import shutil
        d = self.current["dir"]
        self.current = None
        shutil.rmtree(d, ignore_errors=True)
        self.refresh_profiles()

    def save_current_as_profile(self):
        name = simpledialog.askstring("Сохранить текущее лицо",
                                      "Название нового профиля:", parent=self)
        if not name:
            return
        try:
            d = face_settings.create_profile_from_current(name)
            self.refresh_profiles(select_dir=d)
            self.status.config(text="Профиль сохранён: %s" % d)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    # ---------------- запуск живого приложения
    def launch_live(self):
        if not self.current:
            messagebox.showinfo("Профиль", "Сначала выберите профиль")
            return
        env = os.environ.copy()
        env["FACE_DATA_DIR"] = self.current["dir"]
        try:
            subprocess.Popen([sys.executable, os.path.join(ROOT, "facelive_app.py")],
                             cwd=ROOT, env=env)
            self.status.config(text="Запущен Face Rig Live с профилем: %s" % self.current["name"])
        except Exception as e:
            messagebox.showerror("Ошибка запуска", str(e))

    # ---------------- новое лицо из видео
    def new_profile(self):
        if self._building:
            messagebox.showinfo("Сборка", "Идёт сборка, подождите")
            return
        video = filedialog.askopenfilename(
            title="Выберите видео с лицом",
            filetypes=[("Видео", "*.mp4 *.mov *.avi *.mkv *.webm"), ("Все файлы", "*.*")])
        if not video:
            return
        base = os.path.splitext(os.path.basename(video))[0]
        name = simpledialog.askstring("Новый профиль",
                                      "Название профиля:", initialvalue=base[:30], parent=self)
        if not name:
            return
        self._open_progress(name)
        self._building = True
        self.status.config(text="Сборка профиля «%s»…" % name)

        def worker():
            import traceback
            try:
                import facebuild
                d = facebuild.build_profile(video, name, log=lambda s: self._log_q.put(s))
                self._log_q.put(("__DONE__", d))
            except Exception as e:
                self._log_q.put("ОШИБКА: %s" % e)
                self._log_q.put(traceback.format_exc())
                self._log_q.put(("__FAIL__", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _open_progress(self, name):
        if self._build_win is not None:
            try:
                self._build_win.destroy()
            except Exception:
                pass
        w = tk.Toplevel(self)
        w.title("Сборка профиля: %s" % name)
        w.geometry("820x480")
        w.transient(self)
        self._build_win = w
        frame = ttk.Frame(w, padding=8)
        frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frame, text="Лог сборки (кадры → ландмарки → форма → текстура → риг → GLB):").pack(anchor=tk.W)
        txt = tk.Text(frame, height=20, wrap=tk.WORD, font=("Consolas", 9))
        txt.pack(fill=tk.BOTH, expand=True, pady=4)
        self._build_text = txt
        ttk.Button(frame, text="Скрыть окно (сборка продолжится)",
                   command=lambda: w.withdraw()).pack(anchor=tk.E)

    def _poll_log(self):
        try:
            while True:
                self._handle_log(self._log_q.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._poll_log)

    def _handle_log(self, item):
        if isinstance(item, tuple) and item and item[0] == "__DONE__":
            self._building = False
            self.status.config(text="Профиль создан: %s" % item[1])
            self._build_text = None
            self.refresh_profiles(select_dir=item[1])
            messagebox.showinfo("Готово", "Профиль сохранён:\n%s" % item[1], parent=self)
            if self._build_win is not None:
                try:
                    self._build_win.destroy()
                except Exception:
                    pass
                self._build_win = None
            return
        if isinstance(item, tuple) and item and item[0] == "__FAIL__":
            self._building = False
            self.status.config(text="Ошибка сборки")
            self._build_text = None
            self.refresh_profiles()
            messagebox.showerror("Ошибка сборки", item[1] if len(item) > 1 else "Ошибка", parent=self)
            return
        if self._build_text is not None:
            try:
                self._build_text.insert(tk.END, str(item) + "\n")
                self._build_text.see(tk.END)
            except Exception:
                pass


if __name__ == "__main__":
    app = FaceStudio()
    app.mainloop()
