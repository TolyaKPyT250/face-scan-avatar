# Face Scan → 3D-аватар

Настольный набор инструментов: **видео с лицом → 3D-модель лица с ригом (44 blendshape-морфа, скелет, фототекстура) → живой аватар с камерой (Face Rig Live) → полноценный персонаж** с полостью рта, зубами, языком, затылком, шеей и телом — плюс отдельный редактор персонажа в духе MetaHuman / Elden Ring и экспорт в GLB, Blender и Unity.

Проект написан на Python 3.11 (numpy, OpenCV, MediaPipe Face Landmarker). Вся 3D-обработка (растеризация, риг, GLB-сборка, скульптинг тела) — собственный код без тяжёлых движков.

## Что умеет

- **Сборка профиля лица из видео**: кадры → 478 ландмарков и 52 blendshape-веса MediaPipe → форма лица (1790 вершин, 3416 треугольников после Loop-сабдивида) → фототекстура 2048² → риг (43 ARKit-морфа + кости `head`, `jaw`, `eyeLeft`, `eyeRight`) → GLB → превью.
- **Face Rig Live** — настольное приложение: камера → MediaPipe Face Landmarker → морфы и повороты глаз → программный 3D-рендер лица (софтверный растеризатор на numpy/numba). Запись видео и разбиение на кадры.
- **Аватар**: полость рта (мешок от петли губ, верхние и нижние зубные дуги, язык), замыкание затылка, шея с костью `neck`, объём волос, скульптинг тела по SDF-примитивам и marching cubes (футболка, штаны, обувь, кожа) + конвертация в `.blend` и `.fbx`.
- **Создание персонажа** (`face_creator.py`) — отдельное окно: ползунки лица (11), тела (8), тона волос, живое превью, «случайный персонаж», сохранение/загрузка JSON, экспорт GLB / .blend / .fbx.
- **Автоморщины**: `train_wrin.py` обучает параметры носогубных складок по записям камеры (hill-climbing по картам затемнения).

## Требования

- Windows, Python 3.11 (`C:\Users\...\Python311\python.exe` или любой venv).
- Пакеты: `pip install -r requirements.txt`
- Для экспорта `.blend`/`.fbx` — модуль `bpy` (`pip install bpy`, Blender 4.5+ как Python-модуль) либо установленный Blender.
- Модель MediaPipe Face Landmarker: `models/face_landmarker.task` (в репозиторий не входит; положить файл в папку `models/`).
- Для исходного скана нужно видео одного человека (фронт/профили).

## Запуск

```powershell
# 1. Сборка нового профиля из видео (через GUI)
python face_studio.py            # «Новое лицо из видео…»

# или вручную: папка профиля и шаги
$env:FACE_DATA_DIR = "D:\face-scan\profiles\Моё лицо"
python extract_frames.py <video.mp4> 2
python extract_landmarks.py
python fit_shape.py
python subdivide.py
python fix_orientation.py
python bake_face_v2.py
python make_rig.py
python build_glb.py
python make_preview.py

# 2. Живой аватар с камеры
python facelive_app.py           # профиль из FACE_DATA_DIR

# 3. Аватар в сборке (полость рта, шея, тело) → GLB
$env:FACE_DATA_DIR = "D:\face-scan\profiles\<профиль>"
python build_avatar.py           # → avatar_rigged.glb, avatar_animated.glb

# 4. Экспорт в Blender (.blend) и Unity (.fbx)
python export_blender.py -- avatar_out\avatar_rigged.glb avatar_out

# 5. Создание персонажа (отдельное окно)
python face_creator.py
```

## Состав аватара (`build_avatar.py`)

- `FaceHead` (скиннится скелетом `FaceSkeleton`: `neck → head → jaw, eyeLeft, eyeRight`), примитивы:
  `FaceSkin` (лицо, 1790 вершин, 44 морфа), `EyeL`, `EyeR`, `MouthInner` (полость рта),
  `TeethUpper`, `TeethLower`, `Tongue`, `Hair`, `SkullBack` (затылок), `Neck` (шея).
- `Body`: `BodySkin`, `Shirt`, `Pants`, `Shoes` — SDF-скульпт (`gen_body2.py`), пропорции по референсным фото.
- Морфы челюсти и спины/глаз берутся из отлаженного live-пайплайна (`train_refs.py`).
- Анимации: `FaceClip_v1`, `FaceClip_v2` (морфы + вращение кости челюсти + повороты глаз).

## Основные файлы

| Файл | Назначение |
|---|---|
| `face_studio.py`, `facebuild.py`, `face_settings.py` | GUI и пайплайн сборки профиля из видео |
| `facelive_app.py` | Face Rig Live — живое приложение с камерой |
| `train_refs.py` | Загрузка рига, исправленные морфы (челюсть/брови/улыбка), рендер лица |
| `train_learn.py`, `train_wrin.py` | Подбор усилений морфов и обучение морщин |
| `avatar_geo.py` | Геометрия аватара: затылок, шея, полость рта, зубы, язык, волосы |
| `gen_body2.py` | Скульптинг тела (SDF + marching cubes), материалы одежды |
| `character_params.py` | Параметры «Создания персонажа» (лицо/тело/волосы) |
| `build_avatar.py` | Сборка GLB-аватара (риг, морфы, клипы, материалы) |
| `export_blender.py` | GLB → `.blend` + `.fbx` через `bpy` (проверка импортом) |
| `face_creator.py` | Отдельное окно «Создание персонажа» (ползунки, превью, экспорт) |
| `render_glb.py`, `preview_body2.py` | Быстрый просмотр GLB / скульпта тела |
| `softrender.py`, `fast_rasterize.py` | Софтверный z-buffer рендер (numpy / numba) |
| `make_rig.py`, `bake_face_v2.py`, `subdivide.py`, `fit_shape.py`, `fix_orientation.py` | Шаги сборки профиля |
| `extract_frames.py`, `extract_landmarks.py` | Извлечение кадров и ландмарков/блендшейпов |
| `verify_glb.py`, `blender_check.py`, `blender_check_sk.py` | Проверки GLB и `.blend` |
| `topology.json` | Топология FaceMesh (нужна `make_rig.py`) |
| остальные `*.py` | Диагностические/разовые скрипты, использованные при отладке |

## Документы и задачи

- [`docs/audit-ps2-character-a7757c8.md`](docs/audit-ps2-character-a7757c8.md) — аудит персонажа ветки `feature/ps2-character-rework` (`a7757c8`): приоритизированные проблемы, файлы/функции, архитектурные причины, варианты исправлений.
- [`docs/task-02-ps2-rework.md`](docs/task-02-ps2-rework.md) — задача 02: разбор референсов (только стиль, не копирование), план спринтов 1–2, тесты и приёмка.
- [`docs/review-sprint-01.md`](docs/review-sprint-01.md) — ревью спринта 1 (ветка `4ebcc95`): результаты локальной сборки, замеры весов/волос/границ, рендеры и замечания к спринту 2.
- [`docs/review-sprint-02.md`](docs/review-sprint-02.md) — ревью спринта 2 (ветка `592a0eb`, лофт-тело/кисти/волосы): что подтверждено, дефекты плечевого шва/ворота/кистей/волос и задача 03 на исправление.
- [`docs/review-head-pass.md`](docs/review-head-pass.md) — ревью head-only прохода (ветка `33d2f9d`): 4 ракурса головы, баг правого уха (потерян offset граней), z-fighting конхи, тон HeadSkin, волосы на ушах; задача 04.
- [`docs/review-task-04.md`](docs/review-task-04.md) — ревью задачи 04 (ветка `498a387`): уши/конха/тон/шея подтверждены, обновлённые рендеры; замечания (пряди-полосы, шов на щеке, форма уха, сужение/AO шеи) и задача 05.

## Примеры

Папка [`examples/`](examples/README.md) — «как это делается и что выходит»: скриншоты
интерфейса (Face Studio, Face Rig Live, «Создание персонажа»), рендеры готового аватара
(ракурсы, рот закрыт/открыт, тело, пример персонажа, вид в Blender), пример параметров
персонажа `character_example.json` и готовые модели в `examples/model/` (GLB ×2, `.blend`, `.fbx`).

## Что НЕ хранится в репозитории

См. `.gitignore`: личные данные и тяжёлые артефакты — `profiles/`, `frames*/`, `recordings/`, `train_out/`, `characters/`, `avatar_out/`, `models/`, а также `*.npz`, `*.glb`, `*.blend`, `*.fbx`, `*.png/jpg`, логи. Всё это генерируется локально шагами выше. Исключение — папка `examples/` (превью и примеры моделей), она хранится намеренно.

## Ограничения

- Это не MetaHuman: форма лица подогнана по 2D-ландмаркам, текстура — проекция кадров, возможны швы на щеках.
- Тело — стилизованный процедурный SDF-скульпт (без пальцев, ступенчатые края одежды), волосы — гладкий купол; затылок и шея залиты плоским тоном кожи.
- Экспорт проверен импортом в Blender (`bpy`/Blender 5.3, обратный импорт FBX); импорт в сам Unity не выполнялся.
- `face_creator.py`: живое превью показывает только лицо; тело — по кнопке «Превью тела»; полный экспорт с параметрами ~15–20 с.
