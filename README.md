# CE-VAE: Capsule Enhanced Variational AutoEncoder for Underwater Image Enhancement

![Teaser Image](assets/teaser.png)

Реализация статьи **«CE-VAE: Capsule Enhanced Variational AutoEncoder for
Underwater Image Reconstruction»** (Pucci & Martinel, WACV 2024,
[arXiv:2406.01294](https://arxiv.org/abs/2406.01294)).

> **Эта сборка** дополнена контейнеризацией Docker, воспроизводимым
> приёмочным тестом `RunCheckerTest.py`, набором pytest-тестов и готовым
> примером инференса с эталонной картинкой для визуальной проверки.

---

## Содержание

* [Системные требования](#-системные-требования)
* [Шаг 0. Скачать чекпойнт](#-шаг-0-скачать-чекпойнт-вручную)
* [Шаг 1. Собрать Docker-образ](#-шаг-1-собрать-docker-образ)
* [Шаг 2. Запустить тесты](#-шаг-2-запустить-тесты)
* [Шаг 3. Запустить инференс и сравнить с эталоном](#-шаг-3-запустить-инференс-и-сравнить-с-эталоном)
* [Что находится в репозитории](#-что-находится-в-репозитории)
* [Воспроизводимый тест: что внутри](#-воспроизводимый-тест-что-внутри)
* [Запуск без Docker (опционально)](#-запуск-без-docker-опционально)
* [Полное обучение модели](#-полное-обучение-модели-нужен-gpu)
* [Лицензия и цитирование](#-лицензия-и-цитирование)

---

## Системные требования

| Аппаратные требования                        | Аппаратные ресурсы (на которых проверено)                |
|----------------------------------------------|----------------------------------------------------------|
| **Оперативная память (RAM):** 8 ГБ (лучше 10+ ГБ) | **Оперативная память (RAM):** 32 ГБ                  |
| **Процессор (CPU):** 4+ ядра                 | **Процессор (CPU):** AMD Ryzen 9 5900X (12 ядер, 3.70 GHz) |
| **Дисковое пространство:** 15 ГБ (модели + Docker) | **Видеокарта (GPU):** NVIDIA GeForce RTX 3070 Ti (8 ГБ) — *не используется в Docker-сборке* |

| Программные требования                      | Программные ресурсы (на которых проверено)              |
|---------------------------------------------|---------------------------------------------------------|
| **Docker Desktop** (версия 4.67+ или Docker Engine 20.10+) | **Docker Desktop для Windows**                  |
| Все остальные зависимости устанавливаются внутри Docker | **Windows 10** (совместимо с Docker через WSL2) |

> **Реально измеренное потребление в Docker'е:**
> – пиковая RSS под лимитом `--memory=2g --cpus=2`: **~600 MB**
> – размер образа: **548 MB сжатый / 2.43 GB на диске**
> – время сборки: ~3–12 минут (зависит от интернета)
> – время инференса одной картинки 256×256 на CPU:
>   • смок-модель (15 M): **~0.5 с**
>   • полная модель с чекпойнтом (83 M): **~3 с**
>
> GPU **не нужен** для инференса и тестов. Он понадобится только если вы
> захотите доучивать модель сами (см. раздел «Полное обучение модели»).

---

## Шаг 0. Скачать чекпойнт вручную

Веса модели весят ~970 MB и поэтому **не лежат в git**. Их нужно
скачать вручную перед сборкой Docker'а.

1. Откройте Google Drive по ссылке:
   **<https://drive.google.com/drive/folders/1mA07gSyvtX21sb9s32RxDBVsISHpcYQ5?usp=sharing>**
2. Скачайте файл `imagenet-pre-trained-cevae.ckpt` (~970 MB).
3. Положите его в папку `data/` в корне репозитория, чтобы получилось:

```
Deep_learning_systems_2026/
├── data/
│   ├── README.md
│   └── imagenet-pre-trained-cevae.ckpt   ← вот этот файл
├── Dockerfile
├── ...
```

> **Без чекпойнта** работают только смок-тест `RunCheckerTest.py` и
> pytest-набор (они умышленно не зависят от внешних загрузок). Шаг 3
> «инференс с реальной моделью + сравнение с эталоном» **требует
> чекпойнт**.

---

## Шаг 1. Собрать Docker-образ

Из корня репозитория:

```bash
docker build -t cevae:cpu .
```

Что произойдёт:
* возьмётся `python:3.11-slim` как база (~120 MB);
* установится **CPU-сборка PyTorch 2.2** (~250 MB) — **никаких CUDA-зависимостей**;
* установятся остальные пакеты из `requirements-docker.txt`;
* код проекта скопируется в образ.

Проверка:

```bash
docker images cevae:cpu
# REPOSITORY  TAG   IMAGE ID      DISK USAGE   CONTENT SIZE
# cevae       cpu   df9b538e0679  2.43GB       548MB
```

---

## Шаг 2. Запустить тесты

### 2.1. Приёмочный тест `RunCheckerTest.py` (без чекпойнта)

```bash
docker run --rm cevae:cpu
```

Ожидаемый вывод (последние строки):

```
[RunCheckerTest] model params = 15.09M
[RunCheckerTest] forward time = 0.47 s on cpu
[RunCheckerTest] -------- comparison report --------
[RunCheckerTest] PSNR          :   83.07 dB  (threshold >= 30.0)  -> PASS
[RunCheckerTest] SSIM          :  1.0000     (threshold >= 0.970) -> PASS
[RunCheckerTest] max |Δpixel|  :       1     (threshold <= 16)    -> PASS
[RunCheckerTest] overall: PASS
```

Код возврата `0` = тест прошёл. Если `bit-exact: no`, но все три порога
PASS — это **нормально** (объясняется в разделе [«Воспроизводимый тест»](#-воспроизводимый-тест-что-внутри)).

### 2.2. Pytest-набор

```bash
docker run --rm cevae:cpu python -m pytest tests/ -v
```

Ожидаемо:

```
collected 6 items
tests/test_smoke.py ......                                     [100%]
============================== 6 passed in 6.53s ==============================
```

---

## Шаг 3. Запустить инференс и сравнить с эталоном

Это **главное доказательство** того, что в Docker'е модель работает
правильно: мы прогоняем настоящую CE-VAE с весами на встроенной
картинке и сравниваем результат с эталоном `examples/expected/enhanced_test_input_expected.png`.

### 3.1. Запустить инференс с чекпойнтом

```bash
mkdir -p output
docker run --rm \
    -v "$PWD/data:/app/data:ro" \
    -v "$PWD/output:/app/output" \
    -v "$PWD/examples:/app/examples" \
    cevae:cpu python examples/quickstart.py \
        --checkpoint /app/data/imagenet-pre-trained-cevae.ckpt \
        --output /app/output
```

Ожидаемый вывод:

```
[quickstart] checkpoint   : /app/data/imagenet-pre-trained-cevae.ckpt
Loading from checkpoint path /app/data/imagenet-pre-trained-cevae.ckpt
[quickstart] model params : 83.44M
[quickstart] test_input.png   -> enhanced_test_input.png  (2.79 s)
[quickstart] done -- 1 image(s) processed.
```

### 3.2. Сравнить визуально

Сравните две картинки:

| Что должно получиться у вас                       | Эталонная картинка                                            |
|---------------------------------------------------|---------------------------------------------------------------|
| `output/enhanced_test_input.png`                  | `examples/expected/enhanced_test_input_expected.png`          |

Они должны быть **визуально неотличимы** — бирюзовый фон с ровной
текстурой и белыми бликами, без «крестообразных» каустик исходной картинки.

### 3.3. Сравнить автоматически

```bash
docker run --rm \
    -v "$PWD/output:/app/output:ro" \
    -v "$PWD/examples:/app/examples:ro" \
    cevae:cpu python examples/verify_expected.py
```

Ожидаемый вывод:

```
[verify] -------- сравнение с эталоном --------
[verify] PSNR        :     inf dB  (порог >= 30.0)  -> PASS
[verify] SSIM        :  1.0000     (порог >= 0.970) -> PASS
[verify] max |Δpix|  :       0     (порог <= 16)    -> PASS

[verify] итог: PASS
```

Код возврата `0` = ваш Docker-инференс соответствует эталону. **Это и
есть формальное доказательство сдачи проекта.**

> На разных CPU и BLAS-библиотеках допускается небольшое отличие в
> 1–2 уровня яркости пикселя (PSNR упадёт с `inf` до 50–80 дБ), но всё
> ещё пройдёт по порогам.

### 3.4. Запуск инференса на собственных картинках

Положите свои PNG/JPG в любую папку и подмонтируйте её внутрь
контейнера:

```bash
docker run --rm \
    -v "$PWD/data:/app/data:ro" \
    -v "$PWD/my_underwater:/data/in:ro" \
    -v "$PWD/output:/app/output" \
    cevae:cpu python examples/quickstart.py \
        --checkpoint /app/data/imagenet-pre-trained-cevae.ckpt \
        --input-dir /data/in \
        --output /app/output
```

---

## Что находится в репозитории

```
Deep_learning_systems_2026/
│
├── Dockerfile                         # CPU-сборка, ~3 минуты
├── docker-compose.yml                 # удобные сервисы
├── requirements-docker.txt            # минимальные зависимости (slim)
├── requirements.txt                   # полный набор (для тренировки)
│
├── RunCheckerTest.py                  # приёмочный тест с фиксированным seed
├── pytest.ini
├── tests/
│   └── test_smoke.py                  # 6 pytest-тестов (~5 с)
│
├── examples/
│   ├── generate_sample_image.py       # генератор синтетического входа
│   ├── quickstart.py                  # демо инференса
│   ├── verify_expected.py             # сравнение с эталоном (PSNR/SSIM)
│   ├── test_input.png                 # синтетический подводный кадр 256×256
│   ├── test_reference.png             # эталон выхода смок-модели
│   └── expected/
│       └── enhanced_test_input_expected.png  # эталон выхода полной модели
│
├── data/
│   ├── README.md                      # инструкция, какие веса скачать
│   └── imagenet-pre-trained-cevae.ckpt  ← положите сюда руками (~970 MB)
│
├── main.py                            # обучение через PyTorch Lightning
├── test.py                            # официальный скрипт инференса
│
├── configs/
│   ├── cevae_E2E_lsui.yaml            # обучение без дискриминатора
│   └── cevae_GAN_lsui.yaml            # GAN-fine-tune
│
├── scripts/
│   └── generate_dataset_txt.sh
│
└── src/
    ├── models/cevae.py                # главный класс CEVAE
    ├── modules/
    │   ├── autoencoder/{encoder,decoder}.py
    │   ├── capsules/{primary,digit}.py    # PrimaryCaps + DigitCaps + dynamic routing
    │   ├── discriminator/patchgan.py
    │   └── losses/{combined,lpips}.py
    ├── data/                          # пары input / GT
    ├── metrics/                       # PSNR, SSIM, NIQE, UCIQE, UIQM
    └── build/from_config.py           # фабрика моделей из YAML
```

### Архитектура CE-VAE (кратко)

`Encoder` (256×256×3) → латент 16×16×256 → `PrimaryCaps` + `DigitCaps`
(capsule clustering, dynamic routing) → `quant_conv` (компрессия в
embed_dim=256) → `Decoder` с двумя ветвями:
* основная — свёртки + self-attention,
* `long_skip_up_decode` — high-frequency детали через 4 ConvTranspose-блока.

Полная модель — **~83 M параметров** при `ch=128` (используется в
`cevae_E2E_lsui.yaml`). Смок-модель в `RunCheckerTest.py` использует
`ch=32` → **~15 M параметров**, чтобы тест бегал за полсекунды на CPU.

---

## Воспроизводимый тест: что внутри

`RunCheckerTest.py` устроен так:

1. **Фиксирует все источники случайности** (`PYTHONHASHSEED`, `random`,
   `numpy`, `torch`, `torch.cuda`, `torch.backends.cudnn`) seed'ом `23`
   (тот же, что и в `main.py`).
2. **Собирает CE-VAE с нуля**, без чекпойнта и без LPIPS-loss
   (`lossconfig=None`) — никаких сетевых загрузок.
3. **Загружает встроенную картинку** `examples/test_input.png`. Если её
   нет — генерируется синтетический «подводный» 256×256 кадр (бирюзовый
   градиент + каустики + блики) **детерминированным** скриптом
   `examples/generate_sample_image.py` с тем же seed'ом.
4. Делает один `forward(x)` на CPU, сохраняет результат в
   `examples/_actual_output.png`.
5. **Сравнивает с эталоном** `examples/test_reference.png` сразу
   четырьмя метриками:
   * **SHA-256-хэш** uint8-байтов — строгая проверка внутри одного окружения.
   * **PSNR** — порог ≥ 30 dB (падает до 10 при сломанном forward).
   * **SSIM** — порог ≥ 0.97.
   * **max |Δpixel|** — порог ≤ 16 на шкале 0–255.

Поскольку модель CE-VAE возвращает картинку — тест **сравнивает картинки**
(а не текст / числа), как и требует задание.

> **Зачем три метрики, а не только SHA-256?**
> Чтобы тест был **переносимым** между разными BLAS-библиотеками
> (MKL vs OpenBLAS) и микроархитектурами CPU. SHA-256 ловит регрессии
> внутри одного окружения, PSNR/SSIM/max-diff — на разных машинах.

### Как обновить эталон (только для maintainer'а)

После осознанного изменения архитектуры:

```bash
docker run --rm -v "$PWD/examples:/app/examples" cevae:cpu \
    python RunCheckerTest.py --regenerate
git add examples/test_reference.png
```

---

## Запуск без Docker (опционально)

Если по каким-то причинам Docker недоступен:

```bash
# 1. Создать venv с Python 3.11.
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Установить CPU PyTorch + остальные пакеты.
pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.2.0+cpu torchvision==0.17.0+cpu
pip install -r requirements-docker.txt

# 3. Прогнать тесты.
python RunCheckerTest.py
python -m pytest tests/ -v

# 4. Прогнать инференс.
python examples/quickstart.py --checkpoint data/imagenet-pre-trained-cevae.ckpt --output output
python examples/verify_expected.py
```

---

## Полное обучение модели (нужен GPU)

Эта часть *не нужна* для сдачи / проверки — она здесь для полноты.
Подробности в оригинальной части от авторов статьи ниже.

```bash
# Сгенерировать списки файлов для DataLoader'а.
bash scripts/generate_dataset_txt.sh /home/user/data/LSUI/

# 1. Pre-train без дискриминатора (~600 эпох на 4 × A100).
python main.py --config configs/cevae_E2E_lsui.yaml

# 2. GAN-fine-tune.
python main.py --config configs/cevae_GAN_lsui.yaml
```

Для полноценного обучения нужны:
* GPU NVIDIA с **≥ 24 GB VRAM** (4 × A100 в статье),
* установленный `wandb` (см. `requirements.txt`, **не** в `requirements-docker.txt`),
* предобученный ImageNet-чекпойнт в `data/imagenet-pre-trained-cevae.ckpt`.

---

## Результаты статьи (LSUI-L400)

| Метод                  | PSNR ↑    | SSIM ↑   | LPIPS ↓  |
|------------------------|-----------|----------|----------|
| RGHS                   | 18.44     | 0.80     | 0.31     |
| UDCP                   | 13.24     | 0.56     | 0.39     |
| UIBLA                  | 17.75     | 0.72     | 0.36     |
| UGAN                   | 19.40     | 0.77     | 0.37     |
| Cluie-Net              | 18.71     | 0.78     | 0.33     |
| TWIN                   | 19.84     | 0.79     | 0.33     |
| UShape-Transformer     | 23.02     | 0.82     | 0.29     |
| Spectroformer          | 20.09     | 0.79     | 0.32     |
| **CE-VAE (статья)**    | **24.49** | **0.84** | **0.26** |

![LSUIResults Image](assets/lsui_l400_psnr.png)

---

## Лицензия и цитирование

Лицензия указана в `License.txt`.

```bibtex
@article{pucci2024capsule,
      title={CE-VAE: Capsule Enhanced Variational AutoEncoder for Underwater Image Reconstruction},
      author={Rita Pucci and Niki Martinel},
      year={2024},
      month={Feb},
      booktitle={IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
}
```

## TL;DR;

![Pipeline Image](assets/cevae-pipeline.png)
