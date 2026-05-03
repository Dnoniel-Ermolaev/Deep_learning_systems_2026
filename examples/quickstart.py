#!/usr/bin/env python3
"""End-to-end inference demo for CE-VAE.

This script enhances every image inside ``--input-dir`` and writes the
results to ``--output``. It works in three modes (in order of preference):

1. **With a pre-trained checkpoint** -- pass ``--checkpoint path/to/file.ckpt``.
   Use the LSUI checkpoint mentioned in the README to reproduce the results
   from the paper.
2. **Smoke / random model** -- when no checkpoint is given the script builds
   the same tiny model used by ``RunCheckerTest.py``. The output will be
   visually meaningless but the pipeline (preprocess -> forward -> save)
   is fully exercised. Useful for checking that PyTorch, OpenCV and Pillow
   are installed correctly inside Docker.
3. **No input directory** -- if ``--input-dir`` is missing or empty, the
   bundled deterministic sample image is used.

Usage::

    # Smoke run (no downloads required).
    python examples/quickstart.py

    # Real inference on your own folder.
    python examples/quickstart.py \\
        --input-dir path/to/underwater/images \\
        --output    path/to/enhanced/output \\
        --checkpoint data/imagenet-pre-trained-cevae.ckpt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from RunCheckerTest import (  # noqa: E402
    DEFAULT_DDCONFIG,
    DEFAULT_INPUT,
    _build_smoke_model,
    _ensure_sample_input,
    _set_all_seeds,
    _tensor_to_uint8,
    SEED,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _preprocess(path: Path, resolution: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((resolution, resolution), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _build_model(checkpoint: Path | None, device: torch.device):
    """Either restore the full CE-VAE from ``checkpoint`` or fall back to the
    smoke model. Both branches keep the model in eval mode."""
    if checkpoint is not None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        # Use the same loader as test.py for full compatibility with the paper's checkpoints.
        from test import load_cevae, load_config
        # Try to find the YAML next to the checkpoint, otherwise fall back to E2E.
        cfg_candidates = list((checkpoint.parent.parent / "configs").glob("*-project.yaml"))
        if cfg_candidates:
            cfg_path = cfg_candidates[0]
        else:
            cfg_path = ROOT / "configs" / "cevae_E2E_lsui.yaml"
        print(f"[quickstart] using config {cfg_path}")
        config = load_config(cfg_path)
        model = load_cevae(config, ckpt_path=str(checkpoint))
    else:
        print("[quickstart] no checkpoint given -> using random smoke model")
        model = _build_smoke_model()
    return model.to(device).eval()


def _resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("[quickstart] CUDA unavailable -> falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "examples" / "inputs", help="Folder with underwater images to enhance (default: %(default)s).")
    parser.add_argument("--output", type=Path, default=ROOT / "output", help="Where to save the enhanced images (default: %(default)s).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional CE-VAE checkpoint. Without it the script runs in smoke mode.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for the forward pass (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=SEED, help="RNG seed (default: %(default)s).")
    args = parser.parse_args()

    _set_all_seeds(args.seed)
    device = _resolve_device(args.device)
    print(f"[quickstart] device       : {device}")
    print(f"[quickstart] input dir    : {args.input_dir}")
    print(f"[quickstart] output dir   : {args.output}")
    print(f"[quickstart] checkpoint   : {args.checkpoint or '<smoke>'}")

    inputs = _list_images(args.input_dir)
    if not inputs:
        print("[quickstart] no input images found -> using bundled sample input")
        _ensure_sample_input(DEFAULT_INPUT, DEFAULT_DDCONFIG["resolution"], args.seed)
        inputs = [DEFAULT_INPUT]

    args.output.mkdir(parents=True, exist_ok=True)
    model = _build_model(args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[quickstart] model params : {n_params/1e6:.2f}M")

    for path in inputs:
        x = _preprocess(path, DEFAULT_DDCONFIG["resolution"]).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            y = model(x)
        elapsed = time.perf_counter() - t0
        out = _tensor_to_uint8(y[0])
        out_path = args.output / f"enhanced_{path.stem}.png"
        Image.fromarray(out).save(out_path)
        print(f"[quickstart] {path.name:30s} -> {out_path.name}  ({elapsed:.2f} s)")

    print(f"[quickstart] done -- {len(inputs)} image(s) processed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
