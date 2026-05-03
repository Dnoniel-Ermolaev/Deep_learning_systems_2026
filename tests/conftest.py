"""Common fixtures and path setup for the CE-VAE test suite."""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable so ``import src.*`` and
# ``import RunCheckerTest`` work from any cwd.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
