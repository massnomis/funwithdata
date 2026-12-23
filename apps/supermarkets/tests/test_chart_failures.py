"""A failing long-term history service must raise (so the page can say so), not return
an empty frame that looks like 'no history for this item'."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from views import price_history, wholesale  # noqa: E402


@pytest.mark.parametrize("helper", [price_history._monthly_history, price_history._yearly_history])
def test_price_history_helpers_surface_failures(monkeypatch, helper):
    def boom(*_a, **_k):
        raise RuntimeError("service down")

    monkeypatch.setattr(price_history.W, "monthly_history", boom)
    monkeypatch.setattr(price_history.W, "yearly_history", boom)
    with pytest.raises(RuntimeError):
        helper(1, 1, "2026-12-20")


@pytest.mark.parametrize("helper", [wholesale._monthly, wholesale._yearly])
def test_wholesale_helpers_surface_failures(monkeypatch, helper):
    def boom(*_a, **_k):
        raise RuntimeError("service down")

    monkeypatch.setattr(wholesale.W, "monthly_history", boom)
    monkeypatch.setattr(wholesale.W, "yearly_history", boom)
    with pytest.raises(RuntimeError):
        helper(1, 1, "2026-12-20")
