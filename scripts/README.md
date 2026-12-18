# Запуск и данные

## Docker

Из корня проекта выполните `bash scripts/docker.sh smoke`. Если видите семь строк с ATE и RPE и файл `results/smoke/rgb/timing.csv`, короткая проверка прошла. Для метрик проекта запустите `bash scripts/docker.sh gpu`. Проверка на 30 кадрах служит только для отладки.

| Режим | Конфиг | Результаты |
|---|---|---|
| `gpu` | [10 поездок по 200 кадров](../configs/kitti.yaml) | `results/kitti/rgb/` |
| `smoke` | [00 и 07 по 30 кадров](../configs/smoke.yaml) | `results/smoke/rgb/` |
| `cpu` | [Та же выборка KITTI](../configs/kitti.yaml) и [сохранённые наблюдения](../examples/kitti/) | `results/kitti/replay/` |
| `download` | [Полная выборка проекта](../configs/kitti.yaml) и веса CUT3R | `data/kitti/` и `weights/` |

Для GPU нужен Docker с поддержкой `--gpus`. Сборка использует PyTorch 2.9.1 с CUDA 12.8. На машине достаточно драйвера и настроенного [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Системные Python, PyTorch и CUDA Toolkit для запуска через Docker не требуются. Для первой сборки и загрузки нужен доступ к Docker Hub, PyPI, GitHub, Hugging Face и хранилищу KITTI на Amazon S3.

Скрипт собирает `adaptive-reconstruction:gpu` или `adaptive-reconstruction:cpu` из [Dockerfile](../Dockerfile). Для GPU выберите индекс через `GPU=1`, по умолчанию используется 0. Переменная `NO_CACHE=1` отключает кэш сборки. Чтобы собрать только образ GPU, выполните

```bash
docker build --no-cache --target gpu -t adaptive-reconstruction:gpu .
```

Данные и веса хранятся на хосте. Во время эксперимента они подключены только для чтения, сеть отключена. Выходные файлы принадлежат пользователю, запустившему команду. Повторный запуск в том же режиме обновляет его результаты. Для отдельного опыта измените `output` на новый путь внутри `results/`.

После `smoke` можно сразу запускать `gpu`. Скрипт использует те же веса, проверит уже загруженные 60 изображений и скачает остальные 1 940. Папки результатов у этих режимов разные.

## Как проверить результат

В [контрольном запуске](../reports/docker/README.md) сохранены три таблицы для сравнения. В `trajectory.csv` есть семь методов, в `trajectory_by_clip.csv` по десять поездок на метод, в `timing.csv` замеры для двух потоковых режимов. Для `cpu` замеров времени нет, поскольку CUT3R повторно не вызывается.

Для поездки 07 файл `07.npz` содержит измерения и признаки, `poses_07.npz` содержит 200 поз каждого метода, а `ridge_07.npz` хранит коэффициенты и номера обучающих поездок. В `gap_errors.csv` у метода `current` должно быть 1 400 строк по всем поездкам.

## Источники данных

Используем [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) из работы A. Geiger, P. Lenz и R. Urtasun, *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012. [Условия авторов](https://www.cvlibs.net/datasets/kitti/) распространяются на данные KITTI, лицензия [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).

Загрузчик читает индекс ZIP64 из публичного хранилища KITTI и запрашивает только нужные изображения `image_2` через HTTP Range. Для калибровки, поз и индекса проверяется SHA-256, для каждого PNG — размер и CRC из проверенного индекса. Если сервер или прокси игнорирует диапазон, загрузка останавливается до чтения большого архива. После обрыва повторите команду. Сохранённые целые кадры используются повторно, а для повреждённого файла выводится путь.

Код [CUT3R](https://github.com/CUT3R/CUT3R/tree/8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf) входит в образ, [веса 512 DPT](https://huggingface.co/blanchon/CUT3R/blob/main/cut3r_512_dpt_4_64.pth) скачиваются отдельно. Для обоих файлов закреплены [контрольные суммы](../adaptive/assets.py). Учитывайте [лицензию CUT3R](https://github.com/CUT3R/CUT3R/blob/8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf/LICENSE).

## Уже есть KITTI

Для использования подготовленных данных задайте `KITTI_ROOT`. В таком режиме загрузка KITTI пропускается. В каждой папке поездки нужны `image_2/000000.png` и следующие по порядку кадры, `calib.txt`, `times.txt`, `poses.txt`. Эталонные позы должны соответствовать камере 0 в формате KITTI. Код учитывает смещение до камеры 2.

```bash
KITTI_ROOT=/path/to/kitti GPU=1 bash scripts/docker.sh gpu
```

## Без Docker

Используйте Python 3.11 или 3.12. Для пересчёта с CPU достаточно трёх зависимостей.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m adaptive.run --config configs/kitti.yaml
python -m unittest discover -s tests
```

Для GPU в том же окружении на Linux выполните

```bash
python -m pip install -r requirements-gpu.txt -c requirements-docker.txt
python -m adaptive.download all --config configs/kitti.yaml
python -m adaptive.run --config configs/kitti.yaml --rgb
```

У `adaptive.download` есть отдельные режимы `kitti`, `source`, `weights` и `model` (исходники и веса). Для существующего набора данных скачайте только `model` и укажите `KITTI_ROOT` при запуске.
