# Face Scan → 3D-аватар

Настольный набор инструментов: **видео с лицом → 3D-модель лица с ригом (44 blendshape-морфа, скелет, фототекстура) → живой аватар с камерой (Face Rig Live) → полноценный персонаж** с полостью рта, зубами, языком, затылком, шеей и телом — плюс отдельный редактор персонажа в духе MetaHuman / Elden Ring и экспорт в GLB, Blender и Unity.

Проект написан на Python 3.11 (numpy, OpenCV, MediaPipe Face Landmarker). Вся 3D-обработка (растеризация, риг, GLB-сборка, скульптинг тела) — собственный код без тяжёлых движков.

## Что умеет

- **Сборка профиля лица из видео**: кадры → 478 ландмарков и 52 blendshape-веса MediaPipe → форма лица (1790 вершин, 3416 треугольников после Loop-сабдивида) → фототекстура 2048² → риг (43 ARKit-морфа + кости `head`, `jaw`, `eyeLeft`, `eyeRight`) → GLB → превью.
- **Face Rig Live** — настольное приложение: камера → MediaPipe Face Landmarker → морфы и повороты глаз → программный 3D-рендер лица (софтверный растеризатор на numpy/numba). Запись видео и разбиение на кадры.
- **Аватар**: полость рта, зубы, язык, затылок, шея и процедурное тело на SDF + marching cubes. В теле есть кисти с пальцами, материалы кожи/футболки/брюк/обуви и общий skin с плавными четырёхвесовыми привязками к humanoid-скелету. Экспорт в GLB, `.blend` и `.fbx`.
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
$env:AVATAR_OUT_DIR = "D:\\face-scan\\avatar_out"
python build_avatar.py           # → avatar_rigged.glb, avatar_animated.glb
python verify_glb.py --animated "$env:AVATAR_OUT_DIR\\avatar_animated.glb" --rigged "$env:AVATAR_OUT_DIR\\avatar_rigged.glb"

# 4. Экспорт в Blender (.blend) и Unity (.fbx)
python export_blender.py -- avatar_out\avatar_rigged.glb avatar_out

# 5. Создание персонажа (отдельное окно)
python face_creator.py
```

## Состав аватара (`build_avatar.py`)

- `FaceHead` (44 морф-цели; кости `Neck → Head → Jaw/LeftEye/RightEye`), примитивы:
  `FaceSkin` (лицо, 1790 вершин, 44 морфа), `EyeL`, `EyeR`, `MouthInner` (полость рта),
  `TeethUpper`, `TeethLower`, `Tongue`, `Hair`, `SkullBack` (затылок), `Neck` (шея).
- `Body`: `BodySkin`, `Shirt`, `Pants`, `Shoes` — SDF-скульпт (`gen_body2.py`), с пальцами и Unity-friendly humanoid-ригом (`body_rig.py`).
- Морфы челюсти и спины/глаз берутся из отлаженного live-пайплайна (`train_refs.py`).
- Анимации: `FaceClip_v1`, `FaceClip_v2` (мимика + челюсть + глаза). Тело имеет скелетные узлы и skin weights для дальнейшего ретаргетинга, но текущий захват с камеры отслеживает только лицо — full-body motion capture в проекте пока нет.

## Основные файлы

| Файл | Назначение |
|---|---|
| `face_studio.py`, `facebuild.py`, `face_settings.py` | GUI и пайплайн сборки профиля из видео |
| `facelive_app.py` | Face Rig Live — живое приложение с камерой |
| `train_refs.py` | Загрузка рига, исправленные морфы (челюсть/брови/улыбка), рендер лица |
| `train_learn.py`, `train_wrin.py` | Подбор усилений морфов и обучение морщин |
| `avatar_geo.py` | Геометрия аватара: затылок, шея, полость рта, зубы, язык, волосы |
| `gen_body2.py` | SDF + marching cubes, общая спецификация кистей, точные границы материалов одежды |
| `character_spec.py` | Единые мировые позиции суставов и раскладка пальцев для геометрии/рига |
| `body_rig.py` | Humanoid-скелет, анатомические маски, локальные веса и сглаживание по рёбрам |
| `test_body_rig.py` | Структурные тесты humanoid-скелета и проверка влияния костей пальцев |
| `test_body_mesh.py` | Smoke-тесты геометрии, точных границ одежды и low-poly волос |
| `.github/workflows/character-rig-tests.yml` | GitHub Actions: запуск тестов тела и рига |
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

## Проверки

```powershell
python -m unittest -v test_body_rig test_body_mesh
```

Тесты проверяют иерархию костей, нормализацию skin weights, влияние костей пальцев
и базовую целостность процедурного меша. Тесты не заменяют просмотр деформаций в Blender/Unity.

## Примеры

Папка [`examples/`](examples/README.md) — «как это делается и что выходит»: скриншоты
интерфейса (Face Studio, Face Rig Live, «Создание персонажа»), рендеры готового аватара
(ракурсы, рот закрыт/открыт, тело, пример персонажа, вид в Blender), пример параметров
персонажа `character_example.json` и готовые модели в `examples/model/` (GLB ×2, `.blend`, `.fbx`).

## Что НЕ хранится в репозитории

См. `.gitignore`: личные данные и тяжёлые артефакты — `profiles/`, `frames*/`, `recordings/`, `train_out/`, `characters/`, `avatar_out/`, `models/`, а также `*.npz`, `*.glb`, `*.blend`, `*.fbx`, `*.png/jpg`, логи. Всё это генерируется локально шагами выше. Исключение — папка `examples/` (превью и примеры моделей), она хранится намеренно.

## Спринт 1 — текущие изменения ветки

- `body_rig.py`: региональные маски, локальные радиусы, изоляция пальцев и сторон, 12 проходов сглаживания весов по рёбрам полного меша.
- `character_spec.py`: одна спецификация кисти/суставов для SDF-геометрии и humanoid-скелета; большой палец теперь на стороне указательного и направлен вперёд через ладонь.
- `avatar_geo.py`: периодическая гладкая линия роста, видимая толщина нижнего края и гранёные пряди волос.
- `build_avatar.py`: `connected_cleanup()` до skinning, общие веса рассчитываются до разбиения меша по материалам; шея без нижнего раструба.
- `gen_body2.py`: рукав/подол/обувь разделяются на точных плоскостях, а не по центрам случайных треугольников; добавлен трапециевидный скат.
- `verify_glb.py`: проверяется неизменность FaceSkin (54 joint, 44 морфа, 1790 вершин, 3416 треугольников).

## Ограничения

- Это не MetaHuman: форма лица подогнана по 2D-ландмаркам, текстура — проекция кадров, возможны швы на щеках.
- Тело остаётся процедурным SDF-скульптом с треугольной сеткой marching cubes, а не вручную ретопологизированной quad-сеткой. В этой ветке добавлены пальцы и humanoid-совместимый скелет с четырёхвесовым skinning; качество деформаций нужно проверить на конкретном персонаже и позах. Края одежды всё ещё задаются границами материалов по высоте и могут выглядеть ступенчато.
- Face Rig Live захватывает мимику и движения глаз, но full-body motion capture и автоматический retargeting движений тела пока не реализованы.
- GLB/FBX экспорт в этой ветке требует локальных файлов профиля из `profiles/`; фактическая сборка и импорт в Blender/Unity должны быть проверены на машине с профилем. Unity Humanoid mapping можно выполнить по стандартным именам костей (`Hips`, `Spine`, `Chest`, `LeftUpperArm`, `LeftIndexProximal` и т. д.).
- `face_creator.py`: живое превью показывает только лицо; тело — по кнопке «Превью тела»; полный экспорт с параметрами ~15–20 с.
