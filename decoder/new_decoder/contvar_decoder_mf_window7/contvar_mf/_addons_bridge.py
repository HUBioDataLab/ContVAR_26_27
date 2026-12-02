"""Bridge to import the shared `decoder/contvar_addons` package from any working directory."""
from __future__ import annotations

from pathlib import Path
import sys

_DECODER_ROOT = Path(__file__).resolve().parents[3]
if str(_DECODER_ROOT) not in sys.path:
    sys.path.insert(0, str(_DECODER_ROOT))

import contvar_addons  # noqa: E402

__all__ = ["contvar_addons"]
