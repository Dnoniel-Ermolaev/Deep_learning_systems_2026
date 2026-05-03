#!/usr/bin/env python3
"""Create a deterministic synthetic underwater-style RGB image.

The image is used as the input of ``RunCheckerTest.py`` so the smoke test
does not depend on any external download. The same seed always produces the
same image, byte for byte, on any platform.

Run::

    python examples/generate_sample_image.py            # writes test_input.png
    python examples/generate_sample_image.py --size 512 --output my_input.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

# Match the seed used by RunCheckerTest.py so that everything is in sync.
DEFAULT_SEED = 23
DEFAULT_SIZE = 256
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "test_input.png"


def make_underwater_image(size: int, seed: int) -> np.ndarray:
    """Generate a 3-channel uint8 image that *looks* like an underwater
    photo: a turquoise gradient + smooth low-frequency noise + a few
    bright "fish-like" specks. Output is fully deterministic for a given
    (size, seed) pair."""
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)

    # Vertical gradient: brighter near the top (sun light).
    light = 1.0 - 0.5 * yy

    # Smooth low-frequency noise (caustics-like patterns).
    freqs = [4, 8, 16]
    caustics = np.zeros_like(yy)
    for f in freqs:
        phase = rng.uniform(0, 2 * np.pi, size=2)
        caustics += np.sin(2 * np.pi * f * xx + phase[0]) * np.cos(
            2 * np.pi * f * yy + phase[1]
        )
    caustics = (caustics - caustics.min()) / (caustics.max() - caustics.min() + 1e-8)

    base = 0.6 * light + 0.4 * caustics

    # Underwater colour cast: low red, high green/blue.
    r = (0.10 + 0.30 * base) * 255.0
    g = (0.45 + 0.45 * base) * 255.0
    b = (0.55 + 0.40 * base) * 255.0

    # Sprinkle a few bright specks (highlights).
    for _ in range(40):
        cx = int(rng.integers(0, size))
        cy = int(rng.integers(0, size))
        radius = int(rng.integers(2, 8))
        intensity = float(rng.uniform(180, 255))
        y0, y1 = max(0, cy - radius), min(size, cy + radius + 1)
        x0, x1 = max(0, cx - radius), min(size, cx + radius + 1)
        r[y0:y1, x0:x1] = intensity * 0.9
        g[y0:y1, x0:x1] = intensity
        b[y0:y1, x0:x1] = intensity

    img = np.stack([r, g, b], axis=-1)
    img = np.clip(img, 0.0, 255.0).astype(np.uint8)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Square image side in pixels (default: %(default)s).")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: %(default)s).")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to write the PNG (default: %(default)s).")
    args = p.parse_args()

    img = make_underwater_image(args.size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(args.output)
    print(f"Wrote {args.output}  ({img.shape[1]}x{img.shape[0]} px, seed={args.seed})")


if __name__ == "__main__":
    main()
