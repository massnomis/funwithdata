"""Israeli aircraft knowledge lives in sky/israel.py now, shared with the planes app.

This file stays as an alias so ``import israel`` resolves to the same module object
the planes app uses (one rule for "why Israeli", one registry loader).
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sky import israel as _israel  # noqa: E402

sys.modules[__name__] = _israel
