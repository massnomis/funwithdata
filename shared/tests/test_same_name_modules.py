"""Same-name modules (cache.py / hoods.py / config.py): recorded behavioural
agreement, guarded against silent drift. See REGISTRY.md, "Duplicate
same-name modules".

These files share a name, not an implementation, and none is a drop-in
replacement for another:

- cache.py x3: supermarket2's in-process TTLCache; nadlan2_service's
  optional-Redis Cache (also rate limiting + saved searches, dormant);
  bus_map_prototype's MemoryCache/RedisCache with stale-while-revalidate
  (stale copy, not live). Different classes, different failure behaviour.
- hoods.py x3: supermarkets and supermarket2 both read the geocoded
  store_points.json / neighbourhoods.geojson pair, but expose different
  functions (polygons() vs hood_names/hood_outlines/hood_features/
  store_positions) and resolve the cache folder differently (config
  import vs bridge config). nadlan_prices' hoods.py is unrelated:
  neighbourhood price polygons rendered with pydeck/streamlit.
- config.py x3: buses (places, speed bands, colours), supermarkets
  (VAT-free cities, city-name normalisation, paths), nadlan2_service
  (Settings/load_settings, dormant). No shared constants contract.

Agreement: per-app code that happens to share a name. Do not unify, copy
one over another, or "fix drift" between them without a behavioural
comparison first and a REGISTRY.md update. This test is AST-only (it
imports nothing from the apps, so no side effects) and fails when a copy
appears, disappears, changes its top-level public API, or becomes
byte-identical to a same-name sibling -- each of those means the recorded
agreement above needs re-checking, not that the code is wrong.
"""

import ast
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# path -> sorted top-level public definitions (classes/functions not
# starting with "_"). Update only together with the agreement above and
# REGISTRY.md.
RECORDED = {
    "apps/bus_map_prototype/cache.py": ["MemoryCache", "RedisCache", "make_cache"],
    "apps/nadlan2_service/api/cache.py": ["Cache"],
    "apps/supermarket2/api/app/cache.py": ["TTLCache", "key_for"],
    "apps/nadlan_prices/hoods.py": ["by_town", "load", "path_for", "render", "table", "tooltip_props"],
    "apps/supermarket2/api/app/logic/hoods.py": [
        "hood_features",
        "hood_names",
        "hood_outlines",
        "store_hoods",
        "store_positions",
    ],
    "apps/supermarkets/hoods.py": ["polygons", "store_hoods"],
    "apps/buses/config.py": ["Place", "SpeedBand", "hex_to_rgb"],
    "apps/nadlan2_service/api/config.py": ["Settings", "load_settings"],
    "apps/supermarkets/config.py": ["is_vat_free_city", "norm_city"],
}
NAMES = ("cache.py", "hoods.py", "config.py")


def _found():
    return {
        str(p.relative_to(ROOT))
        for name in NAMES
        for p in ROOT.rglob(name)
        if ".git" not in p.parts and "__pycache__" not in p.parts
    }


def test_no_unrecorded_same_name_copy():
    assert _found() == set(RECORDED), (
        "same-name module set changed; record the new/removed copy's "
        "behaviour in this file and REGISTRY.md before shipping"
    )


@pytest.mark.parametrize("rel", sorted(RECORDED))
def test_public_api_matches_recorded_agreement(rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    public = sorted(
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and not node.name.startswith("_")
    )
    assert public == RECORDED[rel], f"{rel} public API drifted from the recorded agreement"


@pytest.mark.parametrize("name", NAMES)
def test_same_name_copies_are_not_silently_identical(name):
    digests = {
        hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        for rel in RECORDED
        if rel.endswith("/" + name)
    }
    assert len(digests) == sum(1 for rel in RECORDED if rel.endswith("/" + name)), (
        f"two {name} copies became byte-identical; if that is deliberate, "
        "record the unification in REGISTRY.md and here"
    )
