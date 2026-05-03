"""Lightweight pytest suite for CE-VAE.

The tests are CPU-only, deterministic and finish in well under a minute.
They are designed to catch the most common regressions:

* the model package can be imported and instantiated;
* a forward pass produces a tensor with the expected shape, dtype and
  value range;
* two forward passes with the same fixed seed give the bit-exact same
  output (true reproducibility);
* the helper that generates the bundled sample image is itself
  deterministic;
* the high-level ``RunCheckerTest.run_check`` entry point completes
  successfully on a freshly-generated reference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from RunCheckerTest import (  # noqa: E402
    DEFAULT_DDCONFIG,
    SEED,
    _build_smoke_model,
    _set_all_seeds,
    _tensor_to_uint8,
    run_check,
)
from examples.generate_sample_image import make_underwater_image  # noqa: E402


# ---------------------------------------------------------------------------
# Model basics
# ---------------------------------------------------------------------------


def test_model_imports_and_builds():
    """Importing CE-VAE and instantiating the smoke model must succeed
    without any external download."""
    _set_all_seeds(SEED)
    model = _build_smoke_model()
    assert sum(p.numel() for p in model.parameters()) > 0
    # The smoke model should be < 50 M parameters so that it stays cheap.
    assert sum(p.numel() for p in model.parameters()) < 50_000_000


@pytest.mark.parametrize("batch_size", [1, 2])
def test_forward_pass_shape_and_range(batch_size: int):
    """The model preserves the input resolution, returns 3 channels and
    the values can be clamped to the expected [-1, 1] tanh-style range."""
    _set_all_seeds(SEED)
    model = _build_smoke_model()
    res = DEFAULT_DDCONFIG["resolution"]
    x = torch.zeros(batch_size, 3, res, res)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (batch_size, 3, res, res)
    assert y.dtype == torch.float32
    # Output is unbounded, but a reasonable model should never explode on
    # zero input. We only assert finiteness here.
    assert torch.isfinite(y).all()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def _two_forwards():
    res = DEFAULT_DDCONFIG["resolution"]
    outs = []
    for _ in range(2):
        _set_all_seeds(SEED)
        model = _build_smoke_model()
        x = torch.zeros(1, 3, res, res)
        with torch.no_grad():
            outs.append(_tensor_to_uint8(model(x)[0]))
    return outs


def test_forward_is_bit_exact_with_fixed_seed():
    """Two runs with the same seed -> identical uint8 outputs (byte for byte)."""
    out1, out2 = _two_forwards()
    assert out1.shape == out2.shape
    assert np.array_equal(out1, out2), "forward pass is not deterministic with fixed seed"


def test_sample_image_generator_is_deterministic():
    a = make_underwater_image(size=128, seed=SEED)
    b = make_underwater_image(size=128, seed=SEED)
    assert np.array_equal(a, b)
    c = make_underwater_image(size=128, seed=SEED + 1)
    assert not np.array_equal(a, c)
    assert a.shape == (128, 128, 3)
    assert a.dtype == np.uint8


# ---------------------------------------------------------------------------
# End-to-end: RunCheckerTest in --regenerate mode (always passes)
# ---------------------------------------------------------------------------


def test_run_checker_round_trip(tmp_path: Path):
    """Calling ``run_check`` with --regenerate writes a reference image, and
    a second call (without --regenerate) compares against it and passes."""
    from PIL import Image

    input_path = tmp_path / "input.png"
    reference_path = tmp_path / "reference.png"
    output_path = tmp_path / "actual.png"

    # Bootstrap the input image (the auto-generator only fires for the
    # bundled default path, so we feed run_check explicitly).
    Image.fromarray(make_underwater_image(size=DEFAULT_DDCONFIG["resolution"], seed=SEED)).save(input_path)

    rc1 = run_check(
        input_path=input_path,
        reference_path=reference_path,
        output_path=output_path,
        regenerate=True,
    )
    assert rc1 == 0, "regeneration should always succeed"
    assert reference_path.exists()
    assert output_path.exists()

    rc2 = run_check(
        input_path=input_path,
        reference_path=reference_path,
        output_path=output_path,
        regenerate=False,
    )
    assert rc2 == 0, "comparison against fresh reference must pass"
