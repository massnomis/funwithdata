"""Alias of sky/world_feed.py, the OpenSky snapshot shared with the flights app."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sky import world_feed as _world_feed  # noqa: E402

sys.modules[__name__] = _world_feed

if __name__ == "__main__":
    _world_feed.main()
