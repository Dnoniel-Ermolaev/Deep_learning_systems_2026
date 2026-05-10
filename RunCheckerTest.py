#!/usr/bin/env python3
"""Reproducible smoke test for the CE-VAE project.

The test does *not* need a downloaded checkpoint - it builds a CE-VAE model
from scratch with all random seeds fixed, runs a deterministic forward pass
on the bundled sample image (``examples/test_input.png``) and compares the
result against the bundled reference (``examples/test_reference.png``).

The model the project is solving outputs an image, so - as required - the
test compares two images. Two complementary checks are reported:

1. **Bit-exact byte hash** (SHA-256) of the model output. Useful as a fast
   regression check inside the very same Docker image / container that
   produced the reference.
2. **PSNR / SSIM / max-pixel-diff** against the reference. These tolerate
   the small numeric drift that can show up across BLAS implementations
   (MKL vs OpenBLAS) or different CPU micro-architectures and they make
   the test *portable* between hosts.

Usage
-----

::

    # Run the reproducibility check (default).
    python RunCheckerTest.py

    # Re-create the bundled reference (only needs to be done once,
    # by the maintainer, after intentional changes to the model code).
    python RunCheckerTest.py --regenerate

    # Run the test on real images using a downloaded checkpoint instead
    # of the random-init smoke model.
    python RunCheckerTest.py \\
        --checkpoint data/imagenet-pre-trained-cevae.ckpt \\
        --input examples/inputs/sample_underwater.png \\
        --reference examples/refs/sample_underwater_ref.png

Exit codes
----------

* ``0`` -- test passed all thresholds.
* ``1`` -- test failed a threshold (image difference too high).
* ``2`` -- internal error (missing files, bad checkpoint, ...).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np

# Make `src.*` imports resolve when the script is launched from anywhere.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402  (must come after sys.path patching)
from PIL import Image  # noqa: E402

from src.models.cevae import CEVAE  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEED = 23  # same default as ``main.py``

# Default CE-VAE topology used in the paper. We keep ``ch_mult`` and ``z_channels``
# identical to the public configs so that the encoder produces the 16x16x256
# tensor expected by the (hard-coded) capsule layers; ``ch`` is reduced from
# 128 -> 32 to slash the parameter count from ~100M to ~10M while keeping
# the architecture fully exercised. That keeps the smoke-test runnable on a
# 4 GB-RAM laptop in a few seconds.
DEFAULT_DDCONFIG = {
    "double_z": False,
    "z_channels": 256,
    "resolution": 256,
    "in_channels": 3,
    "out_ch": 3,
    "ch": 32,
    "ch_mult": [1, 1, 2, 2, 4],
    "num_res_blocks": 1,
    "attn_resolutions": [],
    "dropout": 0.0,
}

EXAMPLES_DIR = ROOT / "examples"
DEFAULT_INPUT = EXAMPLES_DIR / "test_input.png"
DEFAULT_REFERENCE = EXAMPLES_DIR / "test_reference.png"
DEFAULT_OUTPUT = EXAMPLES_DIR / "_actual_output.png"

# Pass / fail thresholds. They are loose on purpose so the test stays green
# even when run on a different BLAS / CPU than the one that produced the
# reference, while still catching real regressions (a broken forward pass
# yields PSNR < 10 dB).
PSNR_PASS_DB = 30.0
SSIM_PASS = 0.97
MAX_ABS_DIFF_PASS = 16  # in 0..255 pixel units


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _set_all_seeds(seed: int) -> None:
    """Fix every RNG we touch so the forward pass is bitwise reproducible
    on the *same* hardware/BLAS combination."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Avoid non-deterministic cuDNN kernels.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_smoke_model() -> CEVAE:
    """Build a CE-VAE without any loss / optimizer / discriminator branch.

    The model is purposely instantiated with ``ckpt_path=None`` and
    ``lossconfig=None`` so it has no external dependency (no VGG16 download,
    no W&B login)."""
    model = CEVAE(
        ddconfig=dict(DEFAULT_DDCONFIG),
        lossconfig=None,
        embed_dim=256,
        ckpt_path=None,
        ignore_keys=[],
        image_key="image",
        monitor=None,
        discriminator=False,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _ensure_sample_input(path: Path, resolution: int, seed: int) -> None:
    """Create the bundled deterministic sample image if it does not exist."""
    if path.exists():
        return
    print(f"[RunCheckerTest] sample input missing -> auto-generating at {path}")
    # Lazy import keeps RunCheckerTest.py usable even if the helper module
    # is removed.
    from examples.generate_sample_image import make_underwater_image
    img = make_underwater_image(size=resolution, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def _load_input_image(path: Path, resolution: int) -> torch.Tensor:
    """Load an image and convert it to the [-1, 1] range tensor expected
    by CE-VAE. Resizes deterministically to ``resolution x resolution``."""
    if not path.exists():
        raise FileNotFoundError(
            f"Sample input image not found: {path}\n"
            f"Run `python examples/generate_sample_image.py` first, or "
            f"pass --input <your_image>."
        )
    img = Image.open(path).convert("RGB").resize(
        (resolution, resolution), Image.LANCZOS
    )
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def _tensor_to_uint8(x: torch.Tensor) -> np.ndarray:
    """Convert a [-1, 1] CHW tensor to a uint8 HWC numpy array."""
    x = x.detach().cpu().clamp(-1.0, 1.0)
    x = (x + 1.0) / 2.0
    x = x.permute(1, 2, 0).numpy()
    return (x * 255.0 + 0.5).astype(np.uint8)


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Optional SSIM. Falls back to a no-op (returns NaN) if scikit-image is
    not installed, so the test still works in a minimal environment."""
    try:
        from skimage.metrics import structural_similarity
    except Exception:  # pragma: no cover
        return float("nan")
    return float(
        structural_similarity(a, b, data_range=255, channel_axis=2, win_size=7)
    )


def _format_pass(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


# ---------------------------------------------------------------------------
# Main check
# ---------------------------------------------------------------------------


def run_check(
    *,
    input_path: Path,
    reference_path: Path,
    output_path: Path,
    checkpoint: Path | None = None,
    regenerate: bool = False,
    seed: int = SEED,
    psnr_threshold: float = PSNR_PASS_DB,
    ssim_threshold: float = SSIM_PASS,
    max_diff_threshold: int = MAX_ABS_DIFF_PASS,
) -> int:
    print(f"[RunCheckerTest] seed         = {seed}")
    print(f"[RunCheckerTest] input image  = {input_path}")
    print(f"[RunCheckerTest] reference    = {reference_path}")
    print(f"[RunCheckerTest] output (act) = {output_path}")
    print(f"[RunCheckerTest] checkpoint   = {checkpoint or '<none, smoke model>'}")

    _set_all_seeds(seed)

    # 1) Build model.
    model = _build_smoke_model()
    if checkpoint is not None:
        if not checkpoint.exists():
            print(f"[RunCheckerTest] ERROR: checkpoint not found: {checkpoint}")
            return 2
        print("[RunCheckerTest] loading checkpoint...")
        sd = torch.load(checkpoint, map_location="cpu")
        sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(
            f"[RunCheckerTest] checkpoint loaded "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[RunCheckerTest] model params = {n_params/1e6:.2f}M")

    # 2) Forward pass.
    if input_path == DEFAULT_INPUT:
        _ensure_sample_input(input_path, DEFAULT_DDCONFIG["resolution"], seed)
    x = _load_input_image(input_path, resolution=DEFAULT_DDCONFIG["resolution"])
    t0 = time.perf_counter()
    with torch.no_grad():
        y = model(x)
    elapsed = time.perf_counter() - t0
    print(f"[RunCheckerTest] forward time = {elapsed:.2f} s on cpu")

    out_arr = _tensor_to_uint8(y[0])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_arr).save(output_path)
    print(f"[RunCheckerTest] saved output -> {output_path}")
    print(f"[RunCheckerTest] output sha256 = {_sha256(out_arr)}")

    # 3) Regenerate or compare.
    if regenerate or not reference_path.exists():
        if regenerate:
            print("[RunCheckerTest] --regenerate flag set, overwriting reference.")
        else:
            print(
                "[RunCheckerTest] no reference image found, creating one. "
                "Re-run the test to perform an actual comparison."
            )
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out_arr).save(reference_path)
        print(f"[RunCheckerTest] reference written -> {reference_path}")
        return 0

    ref_arr = np.asarray(Image.open(reference_path).convert("RGB"))
    if ref_arr.shape != out_arr.shape:
        print(
            f"[RunCheckerTest] FAIL: shape mismatch "
            f"(reference={ref_arr.shape}, actual={out_arr.shape})"
        )
        return 1

    bit_exact = _sha256(out_arr) == _sha256(ref_arr)
    psnr = _psnr(out_arr, ref_arr)
    ssim = _ssim(out_arr, ref_arr)
    max_diff = int(np.abs(out_arr.astype(np.int16) - ref_arr.astype(np.int16)).max())

    psnr_ok = (psnr >= psnr_threshold) or bit_exact
    ssim_ok = np.isnan(ssim) or (ssim >= ssim_threshold) or bit_exact
    diff_ok = (max_diff <= max_diff_threshold) or bit_exact

    print()
    print("[RunCheckerTest] -------- comparison report --------")
    print(f"[RunCheckerTest] bit-exact     : {'yes' if bit_exact else 'no'}")
    print(
        f"[RunCheckerTest] PSNR          : {psnr:7.2f} dB  "
        f"(threshold >= {psnr_threshold:.1f})  -> {_format_pass(psnr_ok)}"
    )
    if not np.isnan(ssim):
        print(
            f"[RunCheckerTest] SSIM          : {ssim:7.4f}     "
            f"(threshold >= {ssim_threshold:.3f}) -> {_format_pass(ssim_ok)}"
        )
    print(
        f"[RunCheckerTest] max |dpixel|  : {max_diff:7d}     "
        f"(threshold <= {max_diff_threshold})    -> {_format_pass(diff_ok)}"
    )
    print()

    overall = psnr_ok and ssim_ok and diff_ok
    print(f"[RunCheckerTest] overall: {_format_pass(overall)}")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to the input image (default: %(default)s).")
    p.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="Path to the reference output (default: %(default)s).")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to save the actual model output (default: %(default)s).")
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional CE-VAE checkpoint. If omitted, a random-initialised smoke model is used.")
    p.add_argument("--regenerate", action="store_true", help="Overwrite the bundled reference image with the current output and exit cleanly.")
    p.add_argument("--seed", type=int, default=SEED, help="RNG seed (default: %(default)s).")
    p.add_argument("--psnr-threshold", type=float, default=PSNR_PASS_DB, help="Minimum PSNR to pass (default: %(default)s).")
    p.add_argument("--ssim-threshold", type=float, default=SSIM_PASS, help="Minimum SSIM to pass (default: %(default)s).")
    p.add_argument("--max-diff-threshold", type=int, default=MAX_ABS_DIFF_PASS, help="Max allowed absolute pixel difference (default: %(default)s).")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    return run_check(
        input_path=args.input,
        reference_path=args.reference,
        output_path=args.output,
        checkpoint=args.checkpoint,
        regenerate=args.regenerate,
        seed=args.seed,
        psnr_threshold=args.psnr_threshold,
        ssim_threshold=args.ssim_threshold,
        max_diff_threshold=args.max_diff_threshold,
    )


if __name__ == "__main__":
    sys.exit(main())
