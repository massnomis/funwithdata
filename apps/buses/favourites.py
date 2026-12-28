"""Local favourites: no account, nothing leaves the browser.

A visitor can keep a short list of lines and stops. It lives in the browser's
``localStorage`` under :data:`FAVS_KEY`; the server never sees it and there is
no sign-in, no sync and no analytics. Entries the visitor pinned come first,
then the rest in the order they were saved.

The list is drawn by a small HTML component so it can read and write
``localStorage`` directly. Lines link to the existing Lines page
(``/lines?line=<number>``) — the route, direction, stops, departures and live
vehicles all come from the data that page already shows.
"""

from __future__ import annotations

import json

import streamlit as st

FAVS_KEY = "zion-buses-favourites-v1"
KINDS = ("line", "stop")
LINES_PATH = "/lines"

# ---------------------------------------------------------------------------
# Pure helpers (mirrored in the component script below)
# ---------------------------------------------------------------------------


def entry_href(kind: str, key: str) -> str:
    """Where a favourite goes: the Lines page for a line number."""
    if kind == "line":
        return f"{LINES_PATH}?line={key}"
    return LINES_PATH


def normalise(items: object) -> list[dict]:
    """Keep only well-formed, unique entries; drop anything else."""
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    if not isinstance(items, list):
        return out
    for raw in items:
        if not isinstance(raw, dict):
            continue
        kind = raw.get("kind")
        key = str(raw.get("key", "")).strip()
        label = str(raw.get("label", "")).strip()
        if kind not in KINDS or not key or not label:
            continue
        ident = (kind, key)
        if ident in seen:
            continue
        seen.add(ident)
        out.append(
            {
                "kind": kind,
                "key": key,
                "label": label,
                "pinned": bool(raw.get("pinned", False)),
            }
        )
    return out


def pinned_first(items: list[dict]) -> list[dict]:
    """Pinned entries first; the saved order is kept inside each group."""
    return sorted(items, key=lambda item: 0 if item.get("pinned") else 1)


def to_json(items: list[dict]) -> str:
    return json.dumps(normalise(items), ensure_ascii=False)


def from_json(text: str) -> list[dict]:
    try:
        return normalise(json.loads(text or "[]"))
    except (TypeError, ValueError):
        return []


# ---------------------------------------------------------------------------
# Component
# ---------------------------------------------------------------------------

_COMPONENT = r"""
<div id="fav" dir="ltr"></div>
<style>
  body { margin: 0; font: 14px/1.45 "Source Sans Pro", system-ui, sans-serif; color: #31333f; }
  .row { display: flex; align-items: center; gap: 6px; padding: 3px 0; }
  .row.pinned .label { font-weight: 600; }
  .label { flex: 1 1 auto; overflow-wrap: anywhere; }
  a { color: #0068c9; text-decoration: none; }
  a:hover { text-decoration: underline; }
  button { font: inherit; border: 1px solid #d5d9e0; background: #fff; border-radius: 6px;
           padding: 2px 8px; cursor: pointer; }
  button:hover { background: #f0f2f6; }
  .hint { color: #6b7280; font-size: 12px; margin-top: 6px; }
  .empty { color: #6b7280; }
</style>
<script>
(function () {
  var KEY = __KEY__;
  var LINES_PATH = __LINES_PATH__;
  var KINDS = ["line", "stop"];
  var root = document.getElementById("fav");

  function href(kind, key) {
    return kind === "line" ? LINES_PATH + "?line=" + encodeURIComponent(key) : LINES_PATH;
  }
  function normalise(items) {
    var out = [], seen = {}, i, raw, kind, key, label, ident;
    if (!Array.isArray(items)) return out;
    for (i = 0; i < items.length; i++) {
      raw = items[i];
      if (!raw || typeof raw !== "object") continue;
      kind = raw.kind;
      key = String(raw.key == null ? "" : raw.key).trim();
      label = String(raw.label == null ? "" : raw.label).trim();
      if (KINDS.indexOf(kind) < 0 || !key || !label) continue;
      ident = kind + "|" + key;
      if (seen[ident]) continue;
      seen[ident] = true;
      out.push({ kind: kind, key: key, label: label, pinned: !!raw.pinned });
    }
    return out;
  }
  function pinnedFirst(items) {
    return items.map(function (it, i) { return [it, i]; }).sort(function (a, b) {
      var pa = a[0].pinned ? 0 : 1, pb = b[0].pinned ? 0 : 1;
      return pa - pb || a[1] - b[1];
    }).map(function (pair) { return pair[0]; });
  }
  function load() {
    try { return normalise(JSON.parse(localStorage.getItem(KEY) || "[]")); }
    catch (e) { return []; }
  }
  function save(items) {
    try { localStorage.setItem(KEY, JSON.stringify(normalise(items))); } catch (e) {}
  }
  var CURRENT = __CURRENT__;
  function currentLine() {
    if (CURRENT) return CURRENT;
    try {
      var q = new URLSearchParams(window.parent.location.search).get("line");
      return (q || "").trim();
    } catch (e) { return ""; }
  }
  function addLine(num) {
    num = (num || "").trim();
    if (!num) return;
    var items = load();
    if (!items.some(function (it) { return it.kind === "line" && it.key === num; })) {
      items.unshift({ kind: "line", key: num, label: "Line " + num, pinned: false });
      save(items);
    }
    draw();
  }
  function togglePin(kind, key) {
    var items = load();
    items.forEach(function (it) {
      if (it.kind === kind && it.key === key) it.pinned = !it.pinned;
    });
    save(items);
    draw();
  }
  function remove(kind, key) {
    save(load().filter(function (it) { return !(it.kind === kind && it.key === key); }));
    draw();
  }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function draw() {
    var items = pinnedFirst(load());
    root.textContent = "";
    var head = el("div", "row");
    head.appendChild(el("strong", "", "★ Favourites"));
    var cur = currentLine();
    var add = el("button", "", cur ? ("Pin line " + cur) : "Pin a line");
    add.disabled = !cur;
    add.title = cur ? "Save this line in this browser" : "Open a line first";
    add.addEventListener("click", function () { addLine(cur); });
    head.appendChild(add);
    root.appendChild(head);
    if (!items.length) {
      root.appendChild(el("div", "empty",
        "Nothing saved yet. Open a line and press the pin button."));
    }
    items.forEach(function (it) {
      var row = el("div", "row" + (it.pinned ? " pinned" : ""));
      var link = el("a", "label", it.label);
      link.href = href(it.kind, it.key);
      link.target = "_top";
      row.appendChild(link);
      var pin = el("button", "", it.pinned ? "Unpin" : "Pin");
      pin.addEventListener("click", function () { togglePin(it.kind, it.key); });
      row.appendChild(pin);
      var del = el("button", "", "Remove");
      del.addEventListener("click", function () { remove(it.kind, it.key); });
      row.appendChild(del);
      root.appendChild(row);
    });
    root.appendChild(el("div", "hint",
      "Saved in this browser only (localStorage). No account, nothing sent to us."));
  }
  if (window.addEventListener) {
    window.addEventListener("message", function (ev) {
      if (ev && ev.data && ev.data.type === "streamlit:render") draw();
    }, false);
  }
  draw();
})();
</script>
"""


def component_html(current_line: str = "") -> str:
    return (
        _COMPONENT.replace("__KEY__", json.dumps(FAVS_KEY))
        .replace("__LINES_PATH__", json.dumps(LINES_PATH))
        .replace("__CURRENT__", json.dumps(str(current_line or "").strip()))
    )


def render_favourites(current_line: str = "") -> None:
    """Draw the local favourites list at the top of the Lines page.

    The current line comes from Python (session/query param): the iframe
    cannot rely on reading the parent URL or on render messages, so a
    line typed in the search box enables the pin button on the rerun.
    """
    import streamlit.components.v1 as components

    components.html(component_html(current_line), height=170, scrolling=True)
