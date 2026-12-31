# -*- coding: utf-8 -*-
"""Сборка профиля 3D-лица из видео: пайплайн шагов как отдельные процессы с FACE_DATA_DIR=папка профиля.

Шаги: кадры -> ландмарки -> форма лица -> сабдив -> ориентация -> текстура -> риг -> GLB -> превью.
"""
import os, sys, json, time, subprocess
import face_settings

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

STEPS = [
    ("extract_frames.py", "Кадры из видео"),
    ("extract_landmarks.py", "Ландмарки и blendshapes"),
    ("fit_shape.py", "Подгонка формы лица"),
    ("subdivide.py", "Сабдивизия сетки"),
    ("fix_orientation.py", "Ориентация граней"),
    ("bake_face_v2.py", "Запекание текстуры"),
    ("make_rig.py", "Риг и глаза"),
    ("build_glb.py", "Сборка GLB"),
    ("make_preview.py", "Превью"),
]


def build_profile(video_path, name, log=print, fps=2.0):
    """Полный цикл: видео -> профиль. Возвращает путь к папке профиля."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    data_dir = face_settings.new_profile_dir(name)
    env = os.environ.copy()
    env["FACE_DATA_DIR"] = data_dir
    env["PYTHONIOENCODING"] = "utf-8"
    log("Профиль: %s" % data_dir)
    for script, label in STEPS:
        args = [PY, "-u", os.path.join(ROOT, script)]
        if script == "extract_frames.py":
            args += [video_path, str(fps)]
        log("\n=== %s ===" % label)
        p = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            log(line.rstrip("\n"))
        rc = p.wait()
        if rc != 0:
            raise RuntimeError("Шаг «%s» завершился с кодом %d" % (label, rc))
    # метаданные и настройки
    cal, amp, cap = face_settings.default_live()
    face_settings.save_live_settings(data_dir, cal, amp, cap)
    st_path = os.path.join(data_dir, "settings.json")
    with open(st_path, "r", encoding="utf-8") as f:
        st = json.load(f)
    st["name"] = name
    st["created"] = time.strftime("%Y-%m-%d %H:%M")
    st["source_video"] = os.path.abspath(video_path)
    with open(st_path, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    log("\nПрофиль сохранён: %s" % data_dir)
    return data_dir


def main():
    if len(sys.argv) < 3:
        print("Использование: python facebuild.py <видео> <имя профиля>")
        return 1
    video = sys.argv[1]
    name = sys.argv[2]
    try:
        build_profile(video, name)
    except Exception as e:
        print("ОШИБКА:", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
