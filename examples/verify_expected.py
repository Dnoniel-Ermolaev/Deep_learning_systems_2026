#!/usr/bin/env python3
"""Проверка визуального соответствия результата эталону.

После запуска ``examples/quickstart.py`` с реальным чекпойнтом этот
скрипт сравнивает картинку из ``--actual`` с эталоном из ``--expected``
по PSNR / SSIM / max |dpixel| и завершается с кодом ``0`` (PASS) или
``1`` (FAIL). Это формальное доказательство того, что в Docker'е модель
с весами отработала правильно - ровно то, что должна делать модель
проекта.

Пороги намеренно оставлены не очень строгими, чтобы тест проходил между
разными BLAS-библиотеками / архитектурами CPU (в Docker'е MKL, на хосте
бывает OpenBLAS или Apple Accelerate).

Пример::

    python examples/verify_expected.py \\
        --actual   output/enhanced_test_input.png \\
        --expected examples/expected/enhanced_test_input_expected.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ACTUAL = Path(__file__).resolve().parent.parent / "output" / "enhanced_test_input.png"
DEFAULT_EXPECTED = Path(__file__).resolve().parent / "expected" / "enhanced_test_input_expected.png"

PSNR_PASS_DB = 30.0
SSIM_PASS = 0.97
MAX_ABS_DIFF_PASS = 16


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity
    except Exception:
        return float("nan")
    return float(
        structural_similarity(a, b, data_range=255, channel_axis=2, win_size=7)
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--actual", type=Path, default=DEFAULT_ACTUAL, help="Полученная картинка (по умолчанию %(default)s)")
    p.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED, help="Эталонная картинка (по умолчанию %(default)s)")
    p.add_argument("--psnr-threshold", type=float, default=PSNR_PASS_DB)
    p.add_argument("--ssim-threshold", type=float, default=SSIM_PASS)
    p.add_argument("--max-diff-threshold", type=int, default=MAX_ABS_DIFF_PASS)
    args = p.parse_args()

    if not args.actual.exists():
        print(f"[verify] FAIL: actual file not found -> {args.actual}", file=sys.stderr)
        print("[verify] hint: сначала запустите examples/quickstart.py с --checkpoint", file=sys.stderr)
        return 2
    if not args.expected.exists():
        print(f"[verify] FAIL: expected file not found -> {args.expected}", file=sys.stderr)
        return 2

    actual = np.asarray(Image.open(args.actual).convert("RGB"))
    expected = np.asarray(Image.open(args.expected).convert("RGB"))

    print(f"[verify] actual   : {args.actual}  shape={actual.shape}")
    print(f"[verify] expected : {args.expected}  shape={expected.shape}")

    if actual.shape != expected.shape:
        print(f"[verify] FAIL: shape mismatch {actual.shape} vs {expected.shape}")
        return 1

    psnr = _psnr(actual, expected)
    ssim = _ssim(actual, expected)
    max_diff = int(np.abs(actual.astype(np.int16) - expected.astype(np.int16)).max())

    psnr_ok = psnr >= args.psnr_threshold
    ssim_ok = np.isnan(ssim) or ssim >= args.ssim_threshold
    diff_ok = max_diff <= args.max_diff_threshold

    print()
    print("[verify] -------- сравнение с эталоном --------")
    print(f"[verify] PSNR        : {psnr:7.2f} dB  (порог >= {args.psnr_threshold:.1f})  -> {'PASS' if psnr_ok else 'FAIL'}")
    if not np.isnan(ssim):
        print(f"[verify] SSIM        : {ssim:7.4f}     (порог >= {args.ssim_threshold:.3f}) -> {'PASS' if ssim_ok else 'FAIL'}")
    print(f"[verify] max |dpix|  : {max_diff:7d}     (порог <= {args.max_diff_threshold})    -> {'PASS' if diff_ok else 'FAIL'}")
    print()

    overall = psnr_ok and ssim_ok and diff_ok
    print(f"[verify] итог: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
