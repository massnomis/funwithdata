"""The adsb.lol client lives in sky/adsb.py now, shared with the planes app.

This file stays as an alias so ``import adsb`` (the app and the tests) is unchanged:
it is the same module object, so patching ``adsb.QUOTA_FILE`` or ``adsb.nearby`` in a
test patches the shared module too.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sky import adsb as _adsb  # noqa: E402

sys.modules[__name__] = _adsb
