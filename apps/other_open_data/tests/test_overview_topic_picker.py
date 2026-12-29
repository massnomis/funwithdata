"""other_open_data: Overview is a grouped one-tap topic picker.

The tab rail is one swipeable row on a phone, so topics past the edge
are clipped. Overview must list every live tab exactly once, grouped,
as buttons that switch tabs in-session (session verdicts survive).
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _app() -> str:
    return (ROOT / "app.py").read_text(encoding="utf-8")


def _literal(name: str):
    tree = ast.parse(_app())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found as a literal assignment")


def test_picker_covers_every_live_tab_exactly_once():
    tabs = _literal("TABS")
    groups = _literal("OVERVIEW_GROUPS")
    picked = [tab_id for _group, tab_ids in groups for tab_id in tab_ids]
    assert sorted(picked) == sorted(
        k for k in tabs if k not in ("overview", "verdicts")
    )
    assert len(picked) == len(set(picked))
    assert all(group and tab_ids for group, tab_ids in groups)


def test_overview_buttons_switch_tabs_in_session():
    app = _app()
    assert "st.subheader(\"Pick a topic\")" in app
    assert "on_click=_go_to_tab, args=(label,)" in app
    assert 'st.session_state["nav"] = label' in app
    # The old non-tappable overview table is gone.
    assert "st.dataframe(pd.DataFrame(rows)" not in app
