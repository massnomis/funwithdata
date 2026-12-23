"""config._norm_city_local is the copy the supermarkets container runs, because its image cannot
see shared/. It must agree with shared/names.city_form on every name the site meets."""

import importlib.util
import json
import sys
from pathlib import Path

from shared.names import city_form

ROOT = Path(__file__).resolve().parents[2]


def _load_config():
    path = ROOT / "apps/supermarkets/config.py"
    spec = importlib.util.spec_from_file_location("sm_config_fallback_check", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_supermarkets_local_city_key_matches_shared():
    coords = json.loads(
        (ROOT / "apps/supermarkets/assets/city_coords.json").read_text(encoding="utf-8")
    )
    samples = ["תל אביב - יפו", "קריית-שמונה", "בני ברק'", "קרית גת", "כסרא-סמיע", "", None]
    config = _load_config()
    for name in [*samples, *list(coords)]:
        assert config._norm_city_local(name) == city_form(name), name
