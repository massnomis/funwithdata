"""Build the crawlable static dataset index for other.ziondata.link.

Reads catalogue.json (name, category, description, url only) and writes
static/dataset-index.html. No network, no dependencies.

The catalogue records only these four fields. Publisher, licence, last-modified
and Hebrew names are NOT in the catalogue, so the page says so rather than
inventing them. Place/town pages are parked: the catalogue has no place keys.
"""
from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATALOGUE = ROOT / "catalogue.json"
OUT = ROOT / "static" / "dataset-index.html"


def load():
    return json.loads(CATALOGUE.read_text(encoding="utf-8"))


def build() -> str:
    items = load()
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it.get("category") or "Uncategorised"].append(it)
    e = html.escape
    out = []
    out.append('<!doctype html>')
    out.append('<html lang="en" dir="ltr">')
    out.append('<head>')
    out.append('<meta charset="utf-8">')
    out.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
    out.append('<title>Dataset index — Other (other.ziondata.link)</title>')
    out.append('<style>'
               'body{margin:0;padding:28px 18px;background:#0b0b0b;color:#efefef;'
               'font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;'
               'max-width:52rem;margin-inline:auto}'
               'h1{font-size:1.4rem;line-height:1.25;margin:0 0 .6rem}'
               'h2{font-size:1.1rem;margin:1.6rem 0 .4rem}'
               'a{color:#7ddba0}'
               '.trust{border:1px solid #303030;border-radius:10px;padding:10px 14px;'
               'margin:1rem 0;color:#c9c9c9;font-size:14px}'
               '.note{color:#c9c9c9;font-size:14px}'
               'li{margin:0 0 .6rem}'
               '.badge{display:inline-block;border:1px solid #303030;border-radius:6px;'
               'padding:0 6px;font-size:12px;color:#c9c9c9;margin-inline-start:6px}'
               '</style>')
    out.append('</head>')
    out.append('<body>')
    out.append('<h1>Dataset index — Other (other.ziondata.link)</h1>')
    out.append('<p>All %d catalogue entries, each a link-out to the project\'s own page. '
               'This page works without JavaScript.</p>' % len(items))
    out.append('<div class="trust"><strong>Source:</strong> this app\'s <code>catalogue.json</code> '
               '(an index of Israeli open-data resources) &middot; '
               '<strong>Data as of:</strong> not recorded — the catalogue carries no date &middot; '
               '<strong>Coverage:</strong> %d entries, fields: name, category, description, url &middot; '
               '<strong>Caveat:</strong> publisher, licence, last-modified and Hebrew names are '
               'not recorded in the catalogue; check each project\'s own page before reuse.</div>'
               % len(items))
    out.append('<p class="note">Honesty notes: no publisher field, no licence field, no '
               'last-modified field, no Hebrew name field in the catalogue — so none are shown. '
               'No place/town breakdown exists in this catalogue; a place page is parked.</p>')
    for cat in sorted(by_cat):
        out.append('<h2>%s <span class="badge">%d</span></h2>' % (e(cat), len(by_cat[cat])))
        out.append('<ul>')
        for it in sorted(by_cat[cat], key=lambda x: (x.get("name") or "").lower()):
            out.append('<li><a href="%s" rel="noopener noreferrer">%s</a> — %s</li>'
                       % (e(it.get("url") or "#"), e(it.get("name") or ""),
                          e(it.get("description") or "")))
        out.append('</ul>')
    out.append('<p class="note">Licence terms belong to each source; nothing here is '
               'republished in bulk. Plain-text guide for agents: '
               '<a href="/app/static/llms.txt">/app/static/llms.txt</a>. '
               'Interactive playground: <a href="/">open the playground</a>.</p>')
    out.append('</body>')
    out.append('</html>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = build()
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text)} bytes)")
