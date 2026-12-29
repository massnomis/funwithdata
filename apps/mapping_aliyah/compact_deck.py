"""A pydeck Deck whose JSON spec is compact, not pretty-printed.

Streamlit sends ``deck.to_json()`` to the browser on every rerun.
pydeck's default serialises with ``indent=2``: for Mapping Aliyah's
~1,700 polygons with hover text that turns a ~4 MB layer into a
~14 MB spec, re-serialised and re-sent on every search or filter
change. The parsed spec is identical either way; only the whitespace
goes. pydeck is pinned in requirements.txt; if its private serialiser
ever moves, this falls back to the stock pretty spec rather than
breaking the map.
"""

from __future__ import annotations

import pydeck as pdk

try:  # pydeck 0.9.x; pinned in requirements.txt
    from pydeck.bindings.json_tools import serialize as _serialize
except Exception:  # pragma: no cover - fallback if pydeck moves it
    _serialize = None


class CompactDeck(pdk.Deck):
    """Same deck, compact JSON spec (see module docstring)."""

    def to_json(self) -> str:
        if _serialize is None:
            return super().to_json()
        return _serialize(self, compact=True)
