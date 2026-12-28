"""Popular = most widely stocked. No sales-volume data exists, so never
call this best-selling: rank by stores carrying the product, then chains."""

from __future__ import annotations

import re


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def popular_rows(rows: list[dict], limit: int = 100, category: str | None = None) -> list[dict]:
    out = []
    for r in rows:
        if category and str(r.get("category") or "") != category:
            continue
        stores = int(_num(r.get("stores")) or 0)
        if stores <= 0 or not r.get("barcode"):
            continue
        lo, typ, hi = _num(r.get("min")), _num(r.get("typical")), _num(r.get("max"))
        out.append({
            "barcode": str(r["barcode"]), "name": r.get("name") or "",
            "category": r.get("category"), "term": r.get("term"),
            "stores": stores, "banners": int(_num(r.get("banners")) or 0),
            "typical": typ, "min": lo, "max": hi,
            "spread_pct": round((hi / lo - 1) * 100, 1) if lo and hi and lo > 0 else None,
            "cheapest_banner": r.get("cheapest_banner"),
            "cheapest_store": r.get("cheapest_store"),
            "cheapest_city": r.get("cheapest_city"),
        })
    out.sort(key=lambda r: (-r["stores"], -r["banners"], r["name"]))
    for i, r in enumerate(out[:limit], 1):
        r["rank"] = i
    return out[:limit]


def _norm(text) -> str:
    s = re.sub(r"['\"׳״`]", "", str(text or ""))
    return " ".join(s.lower().split())


def rank_search(results: list[dict], catalogue: list[dict], term: str) -> list[dict]:
    """Enrich full-search hits with catalogue store counts/prices and rank:
    name relevance first (starts-with, then all words), then most stores.
    Hits with no catalogue row keep feeds as the popularity signal."""
    by_bc = {str(r.get("barcode")): r for r in catalogue}
    wanted = _norm(term)
    words = wanted.split()
    enriched = []
    for r in results:
        row = dict(r)
        cat = by_bc.get(str(r.get("barcode")))
        if cat:
            for k in ("stores", "banners", "typical", "min", "max", "category"):
                if cat.get(k) is not None:
                    row[k] = cat[k]
        name = _norm(row.get("name"))
        relevance = 2 if name.startswith(wanted) else 1 if words and all(w in name for w in words) else 0
        # Feeds are chain listings, stores are stores: scale feeds by a rough
        # stores-per-chain so uncollected hits are not buried by unit mismatch.
        popularity = int(_num(row.get("stores")) or 0) or int(_num(row.get("feeds")) or 0) * 50
        enriched.append((relevance, popularity, row))
    enriched.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [r for _, _, r in enriched]
