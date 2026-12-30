"""Hub empty and error states: an empty catalog is not a blank page, and the
error copy follows the language toggle."""

from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "index.html").read_text(encoding="utf-8")


def _between(start, end):
    head = INDEX.index(start)
    return INDEX[head:INDEX.index(end, head)]


def test_empty_catalog_reaches_the_try_again_state():
    init = _between("async function init()", "function start()")
    assert "!Array.isArray(cfg.sites) || !cfg.sites.length" in init
    assert "throw new Error('empty site list')" in init


def test_language_toggle_retranslates_both_error_states():
    apply = _between("function applyLanguage()", "$('lang-toggle').addEventListener")
    assert "if (listFailed) renderFailed();" in apply
    assert "renderWarn();" in apply


def test_failed_list_is_not_announced_as_still_checking():
    update = _between("function updateStatus()", "const down = live.filter")
    assert "if (listFailed) return;" in update
    assert update.index("if (listFailed) return;") < update.index("announce(t('checkingSites'))")
