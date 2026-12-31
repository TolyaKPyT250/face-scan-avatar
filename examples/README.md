# Примеры: как это делается и что выходит

## 1. Сборка профиля лица из видео — Face Studio

![Face Studio](previews/ui_face_studio.png)

`python face_studio.py` → «Новое лицо из видео…» → выбрать видео и имя профиля → приложение делает шаги:
кадры → ландмарки/блендшейпы MediaPipe → форма лица → сабдив → текстура → риг → GLB → превью.
Готовый профиль сохраняется в `profiles/<имя>/`. Слева — список профилей, справа — превью лица.

## 2. Живой аватар — Face Rig Live

![Face Rig Live](previews/ui_face_rig_live.png)

`python facelive_app.py` (или кнопка «Загрузить в Face Rig Live» в Face Studio) — камера → MediaPipe
Face Landmarker → морфы/кости → программный 3D-рендер лица. Клавиши: `q` — выход, `v` — источник
(camera/clip/static), `r` — сброс поворота, `s` — запись видео.

## 3. Создание персонажа — отдельное окно

![Создание персонажа](previews/ui_character_creator.png)

`python face_creator.py` — вкладки «Лицо» (11 ползунков), «Тело» (8), «Внешность» (тон волос),
живое 3D-превью, «Случайный персонаж», «Сброс», «Превью тела», сохранение/загрузка JSON
персонажа и экспорт GLB / .blend / .fbx с запечёнными параметрами.
Пример сохранённого персонажа: [`character_example.json`](character_example.json).

## 4. Что получается

### Аватар целиком (из `avatar_rigged.glb`)

![Ракурсы аватара](previews/avatar_views.jpg)

### Полость рта: закрытый рот и `jawOpen = 1.0`

![Рот закрыт/открыт](previews/mouth_open_close.jpg)

### Скульптинг тела (SDF + marching cubes, пропорции по референсам)

![Тело](previews/body_sculpt.jpg)

### Пример другого персонажа (параметры из `character_example.json`)

![Пример персонажа](previews/character_param_example.jpg)

### Как это выглядит в Blender (`.blend`)

![Blender, нейтраль](previews/blender_neutral.png)
![Blender: слева нейтраль, справа jawOpen](previews/blender_mouth_open_cmp.png)

## 5. Готовые файлы модели — `examples/model/`

| Файл | Что это |
|---|---|
| `avatar_rigged.glb` | Аватар: лицо (44 морфа, скелет `neck → head → jaw, eyeLeft, eyeRight`), глаза, полость рта, верхние/нижние зубы, язык, волосы, затылок, шея, тело (футболка/штаны/обувь) |
| `avatar_animated.glb` | То же + клипы `FaceClip_v1` / `FaceClip_v2` (морфы + кость челюсти + повороты глаз) |
| `avatar_rigged.blend` | Тот же аватар для Blender: `FaceMesh` (44 shape key), `Body`, арматура `FaceSkeleton` |
| `avatar_rigged.fbx` | Для Unity: меши + скелет + 44 blendshape |

## Как повторить

```powershell
$env:FACE_DATA_DIR = "D:\face-scan\profiles\<профиль>"

# 1. Собрать аватар из профиля (лицо + полость рта + шея + тело)
python build_avatar.py                        # → avatar_rigged.glb, avatar_animated.glb

# 2. Экспорт в Blender и Unity
python export_blender.py -- avatar_rigged.glb .   # → .blend, .fbx

# 3. С параметрами персонажа
$env:AVATAR_PARAMS = "examples\character_example.json"
python build_avatar.py

# 4. Редактор персонажа
python face_creator.py
```
