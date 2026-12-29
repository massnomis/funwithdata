"""Basket: build a shopping list and find where it costs least.

Items can be single products, "any of these" groups (each store is charged
for the cheapest one it lists), or fresh produce by the kilo. Lists can be
started from ready-made baskets, browsed by aisle, imported from CSV and
shared as a link."""

from __future__ import annotations

import io
import math
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import alerts as AL
import altair as alt
import catalog as C
import data as D
import hoods
import nav
import numpy as np
import pandas as pd
import produce as P
import weekday as W
import streamlit as st
import ui
from categories import CATEGORIES, CATEGORY_LABEL, PRODUCE_BY_KEY, categorize, category_name
from config import ENGLISH_TERMS, DIV_HIGH, DIV_LOW, DIV_MID, STAPLE_EMOJI, STAPLE_LABELS
from osm_client import OSMError

# ---------------------------------------------------------------------------
# Ready-made baskets. Packaged goods are given as search words; each resolves
# to the most widely sold matching product. Produce is (key, kilos or units).
# ---------------------------------------------------------------------------
PRESETS: dict[str, dict] = {
    "staples": {
        "title": "🧺 The 16 staples",
        "about": "The everyday items behind the staples index.",
    },
    "breakfast": {
        "title": "🍳 Breakfast for the week",
        "about": "Milk, bread, eggs, cheese, coffee, cereal, and salad vegetables.",
        "terms": [
            (7290004131074, "🥛"),
            ("לחם אחיד", "🍞"),
            ("ביצים", "🥚"),
            (7290000052311, "🧀"),
            (7290000041445, "🧀"),
            (7290116932033, "🧈"),
            (8801055724284, "☕"),
            ("קורנפלקס", "🥣"),
            ("לבנה", "🥛"),
        ],
        "produce": [("tomato", 1.0), ("cucumber", 1.0), ("pepper", 0.5)],
    },
    "shabbat": {
        "title": "🕯️ Friday-night dinner",
        "about": "Challah, wine, chicken, rice, dips, and vegetables to roast.",
        "terms": [
            ("חלה", "🍞"),
            ("יין", "🍷"),
            ("חזה עוף", "🍗"),
            ("אורז", "🍚"),
            (7290104061417, "🥣"),
            ("טחינה", "🥣"),
            ("שמן קנולה", "🫒"),
            ("מים מינרליים", "💧"),
        ],
        "produce": [
            ("potato", 2.0),
            ("carrot", 1.0),
            ("onion", 1.0),
            ("sweet_potato", 1.0),
            ("lemon", 0.5),
        ],
    },
    "bbq": {
        "title": "🔥 Mangal (BBQ)",
        "about": "Meat, pitas, dips, drinks and salad for a barbecue.",
        "terms": [
            ("כרעיים", "🍗"),
            ("נקניקיות", "🌭"),
            ("בשר טחון", "🥩"),
            ("פיתות", "🫓"),
            (7290104061417, "🥣"),
            ("טחינה", "🥣"),
            (7290110115364, "🥤"),
            ("בירה", "🍺"),
            ("תפוצ'יפס", "🥔"),
        ],
        "produce": [
            ("tomato", 1.5),
            ("cucumber", 1.5),
            ("onion", 1.0),
            ("pepper", 1.0),
            ("watermelon", 5.0),
        ],
    },
    "fruitveg": {
        "title": "🥕 Weekly fruit & veg box",
        "about": "A family's fresh produce for a week, by the kilo.",
        "produce": [
            ("tomato", 2.0),
            ("cucumber", 2.0),
            ("onion", 1.0),
            ("potato", 2.0),
            ("carrot", 1.0),
            ("pepper", 1.0),
            ("banana", 1.5),
            ("apple", 1.5),
            ("orange", 2.0),
            ("avocado", 1.0),
            ("lemon", 0.5),
            ("clementine", 1.5),
        ],
    },
    "baby": {
        "title": "🍼 Baby supplies",
        "about": "Nappies, formula, wipes, and some bananas.",
        "terms": [("חיתולים", "🧷"), ("מטרנה", "🍼"), ("מגבונים", "🧻"), ("סימילאק", "🍼")],
        "produce": [("banana", 1.0)],
    },
    "cleaning": {
        "title": "🧽 Cleaning cupboard",
        "about": "Laundry, dishes, paper goods and bin bags.",
        "terms": [
            ("אבקת כביסה", "🧺"),
            ("מרכך כביסה", "🧺"),
            ("נוזל כלים", "🍽️"),
            ("טבליות למדיח", "🍽️"),
            ("נייר טואלט", "🧻"),
            ("מגבות נייר", "🧻"),
            ("שקיות אשפה", "🗑️"),
            ("אקונומיקה", "🧴"),
        ],
    },
    "party": {
        "title": "🎉 Snacks for a party",
        "about": "Crisps, Bamba, chocolate, cookies and drinks.",
        "terms": [
            (7290000066318, "🥜"),
            ("ביסלי", "🥨"),
            ("תפוצ'יפס", "🥔"),
            ("שוקולד", "🍫"),
            ("עוגיות", "🍪"),
            ("וופל", "🧇"),
            (7290110115364, "🥤"),
            ("מיץ", "🧃"),
            ("מים מינרליים", "💧"),
        ],
    },
}


_TERM_CATEGORY = {t: cat for cat, terms in C.TERMS.items() for t in terms}


def _best_match(df: pd.DataFrame, term: str, name_col: str, rank_col: str) -> pd.Series | None:
    """Prefer products in the term's aisle whose name starts with the term."""
    if df.empty:
        return None
    word = term.split()[0]
    expected = _TERM_CATEGORY.get(term) or _TERM_CATEGORY.get(word)
    if expected:
        df = df[df[name_col].map(categorize) == expected]
    starts = df[df[name_col].str.strip().str.startswith(term)]
    pool = starts if not starts.empty else df
    return pool.sort_values(rank_col, ascending=False).iloc[0] if not pool.empty else None


@D.cached(3 * 3600, maxsize=256)
def _resolve_term(term: str | int) -> tuple[int, str] | None:
    """A barcode as given, or the most widely sold product for a search word."""
    if isinstance(term, int):
        if term in STAPLE_LABELS:
            return term, STAPLE_LABELS[term]
        info = D.product_info(term) or {}
        return term, str(info.get("productName") or term)
    prods = C.products()
    if not prods.empty:
        hit = _best_match(prods[prods["term"] == term], term, "name", "stores")
        if hit is not None and str(hit["name"]).strip().startswith(term):
            return int(hit["barcode"]), str(hit["name"])
    try:
        res = D.search_products(term)
    except OSMError:
        return None
    hit = _best_match(res, term, "name", "feeds")
    return (int(hit["barcode"]), str(hit["name"])) if hit is not None else None


def _preset_items(key: str) -> list[dict]:
    if key == "staples":
        return [
            {"barcodes": [bc], "label": f"{STAPLE_EMOJI[bc]} {STAPLE_LABELS[bc]}", "qty": 1}
            for bc in STAPLE_LABELS
        ]
    spec = PRESETS[key]
    terms = spec.get("terms", [])
    with ThreadPoolExecutor(4) as ex:
        hits = list(ex.map(lambda t: _resolve_term(t[0]), terms))
    items = []
    for (_, emoji), hit in zip(terms, hits, strict=False):
        if hit:
            items.append({"barcodes": [hit[0]], "label": f"{emoji} {hit[1]}", "qty": 1})
    for pkey, qty in spec.get("produce", []):
        p = PRODUCE_BY_KEY[pkey]
        items.append({"kind": "produce", "key": pkey, "label": p.label, "qty": qty})
    return items


# ---------------------------------------------------------------------------
#  Adding items
# ---------------------------------------------------------------------------


def _tab_search() -> None:
    q = st.text_input(
        "Product",
        key="bk_query",
        label_visibility="collapsed",
        icon=":material/search:",
        placeholder="milk, \u2067במבה\u2069 or a barcode",
    )
    q = q.strip()
    if not q:
        return
    q = ENGLISH_TERMS.get(q.lower(), q)
    try:
        with st.spinner("Searching…"):
            res = D.search_products(q).head(40).copy()
    except OSMError as err:
        ui.report_error(err, "the search")
        return
    if res.empty:
        st.caption("No match. Try a shorter word.")
        return
    res["aisle"] = res["name"].map(lambda n: category_name(categorize(n)))
    event = st.dataframe(
        res[["name", "aisle", "feeds", "barcode"]],
        hide_index=True,
        height=260,
        key=f"bk_res_{q}",
        on_select="rerun",
        selection_mode="multi-row",
        column_config={
            "name": st.column_config.TextColumn("Product", width="large"),
            "aisle": "Aisle",
            "feeds": st.column_config.NumberColumn("Chains", help="Chain price feeds listing it"),
            "barcode": st.column_config.NumberColumn("Barcode", format="%d"),
        },
    )
    rows = event.selection.rows if event and event.selection else []
    picked = res.iloc[rows] if rows else res.iloc[0:0]
    c1, c2, c3 = st.columns([1, 2, 2], vertical_alignment="bottom")
    qty = c1.number_input("Qty", 1, 50, 1, key=f"bk_qty_{q}")
    if c2.button(
        f"Add {len(picked) or ''} separately".replace("  ", " "),
        icon=":material/add:",
        type="primary",
        disabled=picked.empty,
        width="stretch",
        key=f"bk_add_{q}",
    ):
        for r in picked.itertuples():
            bc = int(r.barcode)
            label = f"{STAPLE_EMOJI[bc]} {STAPLE_LABELS[bc]}" if bc in STAPLE_LABELS else r.name
            nav.basket_add(bc, label, qty)
        st.toast(
            f"Added {len(picked)} item{'s' if len(picked) != 1 else ''}",
            icon=":material/shopping_cart:",
        )
        st.rerun()
    if c3.button(
        "Add as one: any of these",
        icon=":material/join:",
        disabled=len(picked) < 2,
        width="stretch",
        key=f"bk_any_{q}",
        help="One basket line. Each store is charged for the cheapest of these it sells.",
    ):
        label = f"Any of: {picked.iloc[0]['name']} (+{len(picked) - 1})"
        nav.basket_add_any(picked["barcode"].astype(int).tolist(), label, qty)
        st.toast("Added one 'any of' line", icon=":material/join:")
        st.rerun()
    st.caption("Tick a product to add it. Tick several to let each store use its cheapest.")


def _building_note(module, what: str) -> None:
    s = module.STATUS
    if module.is_building() and s.total:
        st.progress(s.progress, text=f"{what}: {s.step.lower()}… {s.done:,} of {s.total:,}")
    else:
        st.info(
            f"{what} isn't ready yet. It's collected in the background; check back in a few minutes.",
            icon=":material/hourglass_top:",
        )


def _tab_aisles() -> None:
    prods = C.products()
    if prods.empty:
        _building_note(C, "The aisle list")
        return
    cats = [k for k, _, _ in CATEGORIES if k in set(prods["category"])]
    aisle = st.pills(
        "Aisle",
        cats,
        default=cats[0],
        key="bk_aisle",
        format_func=category_name,
        label_visibility="collapsed",
    )
    if not aisle:
        return
    df = prods[prods["category"] == aisle][
        ["name", "typical", "min", "stores", "cheapest_banner", "barcode"]
    ]
    event = st.dataframe(
        df,
        hide_index=True,
        height=260,
        key=f"bk_aisle_tbl_{aisle}",
        on_select="rerun",
        selection_mode="multi-row",
        column_config={
            "name": st.column_config.TextColumn("Product", width="large"),
            "typical": st.column_config.NumberColumn("Typical", format="₪%.2f"),
            "min": st.column_config.NumberColumn("Lowest", format="₪%.2f"),
            "stores": st.column_config.NumberColumn("Stores", format="localized"),
            "cheapest_banner": "Cheapest at",
            "barcode": st.column_config.NumberColumn("Barcode", format="%d"),
        },
    )
    rows = event.selection.rows if event and event.selection else []
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    qty = c1.number_input("Qty", 1, 50, 1, key=f"bk_aqty_{aisle}")
    if c2.button(
        f"Add {len(rows)} selected" if rows else "Tick products to add",
        icon=":material/add:",
        type="primary",
        disabled=not rows,
        width="stretch",
        key=f"bk_aadd_{aisle}",
    ):
        for r in df.iloc[rows].itertuples():
            nav.basket_add(int(r.barcode), r.name, qty)
        st.toast(f"Added {len(rows)}", icon=":material/shopping_cart:")
        st.rerun()
    st.caption(
        f"The most widely sold products in each aisle ({len(prods):,} in all), refreshed twice a day."
    )


def _tab_produce() -> None:
    summ = P.summary()
    if summ.empty:
        _building_note(P, "Fruit & veg prices")
        return
    summ = summ.set_index("key")
    keys = summ.sort_values(["kind", "item"]).index.tolist()

    def fmt(k: str) -> str:
        r = summ.loc[k]
        unit = "kg" if r["basis"] == "kg" else "unit"
        return f"{r['label']} · ~{ui.ils(r['typical'])}/{unit}"

    c1, c2, c3 = st.columns([3, 1.2, 1.3], vertical_alignment="bottom")
    key = c1.selectbox("Fruit or vegetable", keys, format_func=fmt, key="bk_prod")
    by_kg = summ.loc[key, "basis"] == "kg"
    qty = c2.number_input(
        "Kilos" if by_kg else "Units",
        min_value=0.25 if by_kg else 1.0,
        max_value=30.0,
        value=1.0,
        step=0.25 if by_kg else 1.0,
        key=f"bk_pqty_{key}",
    )
    if c3.button(
        "Add", icon=":material/add:", type="primary", width="stretch", key=f"bk_padd_{key}"
    ):
        nav.basket_add_produce(key, summ.loc[key, "label"], float(qty))
        st.toast(f"Added {summ.loc[key, 'label']}", icon=":material/shopping_cart:")
        st.rerun()
    st.caption(
        "Priced at each store by its cheapest everyday (non-organic) variety, per kilo or per unit."
    )


def _starters() -> None:
    """What an empty basket offers: one tap to a priced list."""
    ui.section("Or start with a ready-made basket", "One tap fills your list and prices it.")
    with st.container(key="presets"):
        cols = st.columns(2, gap="large")
    for i, (key, spec) in enumerate(PRESETS.items()):
        emoji, _, title = spec["title"].partition(" ")
        with cols[i % 2], st.container(key=f"tap_preset_{key}"):
            ui.render_html(
                ui.markup(
                    f"<div class='row plain'><span class='emo'>{ui.esc(emoji)}</span>"
                    f"<span class='nm'>{ui.esc(title)}<small>{ui.esc(spec['about'])}</small></span>"
                    f"<span></span><span class='go'>›</span></div>"
                )
            )
            if st.button(f"Use {title}", key=f"bk_start_{key}"):
                with st.spinner("Picking the products…"):
                    nav.set_basket(_preset_items(key))
                st.rerun()


def _tab_presets() -> None:
    mode = st.segmented_control(
        "When loading",
        ["Replace my basket", "Add to my basket"],
        default="Replace my basket",
        key="bk_preset_mode",
        label_visibility="collapsed",
    )
    cols = st.columns(2)
    for i, (key, spec) in enumerate(PRESETS.items()):
        with cols[i % 2]:
            if st.button(
                spec["title"], key=f"bk_preset_{key}", width="stretch", help=spec["about"]
            ):
                with st.spinner("Picking the products…"):
                    items = _preset_items(key)
                if mode == "Add to my basket":
                    nav.set_basket(nav.basket() + items)
                else:
                    nav.set_basket(items)
                st.rerun()
    st.caption(
        "Packaged items are the most widely sold match for each; swap any of them by searching."
    )


_FORMULA_LEAD = ("=", "+", "-", "@", "\t", "\r")


def _csv_safe(text: object) -> str:
    """A cell a spreadsheet would run as a formula, made plain text.

    Labels are visitor-typed (rename/import), so a label like
    "=2+5+cmd|..." must not reach basket.csv verbatim. The leading
    apostrophe is the standard "this is text" marker; _csv_label takes
    it back off on import so our own files round-trip unchanged.
    """
    s = str(text)
    return "'" + s if s.lstrip(" ").startswith(_FORMULA_LEAD) else s


def _csv_label(text: object) -> str:
    """Undo _csv_safe's apostrophe when importing our own basket.csv."""
    s = str(text or "")
    if s.startswith("'") and s[1:].lstrip(" ").startswith(_FORMULA_LEAD):
        return s[1:]
    return s


def _tab_share() -> None:
    items = nav.basket()
    enc = nav.encode(items)
    base = str(getattr(st.context, "url", "") or "").split("?")[0]
    if items:
        st.markdown("**Share this basket**")
        chosen = st.session_state.get("bk_towns")
        if chosen is None:  # share tab renders before the towns picker
            chosen = D.town_default(st.query_params.get("town"), [D.DEFAULT_TOWN])
        towns_q = urllib.parse.quote("|".join(chosen), safe="|")
        st.code(
            f"{base}?b={urllib.parse.quote(enc, safe='|~,')}&town={towns_q}"
            if base
            else f"?b={enc}&town={towns_q}",
            language=None,
            wrap_lines=True,
        )
        df = pd.DataFrame(
            [
                {
                    "label": _csv_safe(it["label"]),
                    "qty": it["qty"],
                    "kind": it["kind"],
                    "barcodes": " ".join(str(b) for b in it["barcodes"]),
                    "produce": it.get("key") or "",
                }
                for it in items
            ]
        )
        st.download_button(
            "Download as CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            "basket.csv",
            "text/csv",
            icon=":material/download:",
        )
    up = st.file_uploader(
        "Import a CSV (columns: label, qty, barcodes, produce)", type=["csv"], key="bk_upload"
    )
    if up is not None and st.button("Load it", icon=":material/upload:", key="bk_upload_go"):
        try:
            df = pd.read_csv(
                io.BytesIO(up.getvalue()), dtype=str, nrows=nav.MAX_LINES
            ).fillna("")
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Couldn't read that file: {exc}")
            return
        new = []
        for r in df.to_dict("records"):
            try:
                qty = float(r.get("qty") or 1)
            except ValueError:
                qty = 1.0
            if r.get("produce") in PRODUCE_BY_KEY:
                new.append(
                    {
                        "kind": "produce",
                        "key": r["produce"],
                        "label": _csv_label(r.get("label")) or r["produce"],
                        "qty": qty,
                    }
                )
            else:
                bcs = [
                    int(b)
                    for b in str(r.get("barcodes") or r.get("barcode") or "")
                    .replace(",", " ")
                    .split()
                    # GTIN-14 is the longest real barcode; longer tokens
                    # are junk, and int() raises on thousands of digits.
                    if b.isascii() and b.isdigit() and len(b) <= 14
                ]
                if bcs:
                    new.append(
                        {"barcodes": bcs, "label": _csv_label(r.get("label")) or str(bcs[0]), "qty": qty}
                    )
        nav.set_basket(new)
        st.rerun()


def _editor() -> None:
    items = nav.basket()
    df = pd.DataFrame(
        [
            {
                "remove": False,
                "label": it["label"],
                "qty": it["qty"],
                "what": (
                    "by the kilo / unit"
                    if it["kind"] == "produce"
                    else (
                        f"any of {len(it['barcodes'])}"
                        if len(it["barcodes"]) > 1
                        else str(it["barcodes"][0])
                    )
                ),
                "id": it["id"],
            }
            for it in items
        ]
    )
    edited = st.data_editor(
        df,
        hide_index=True,
        key=f"bk_editor_{nav.encode(items).__hash__() % 999983}",
        column_order=["remove", "label", "qty", "what"],
        column_config={
            "remove": st.column_config.CheckboxColumn("✕", help="Tick to remove", width="small"),
            "label": st.column_config.TextColumn("Item", width="large", help="Click to rename"),
            "qty": st.column_config.NumberColumn(
                "Qty / kg", min_value=0.25, max_value=50, step=0.25, format="%g", width="small"
            ),
            "what": st.column_config.TextColumn("Product", disabled=True),
        },
    )
    by_id = {it["id"]: it for it in items}
    new = []
    for r in edited.itertuples():
        if r.remove:
            continue
        it = dict(by_id[r.id])
        it["label"] = str(r.label or it["label"])
        it["qty"] = float(r.qty or 1)
        new.append(it)
    if [(i["id"], i["label"], i["qty"]) for i in new] != [
        (i["id"], i["label"], i["qty"]) for i in items
    ]:
        st.session_state["basket"] = new
        st.rerun()


# ---------------------------------------------------------------------------
#  Results
# ---------------------------------------------------------------------------


def _results(res: D.BasketResult) -> None:
    n = res.n_items
    all_stores = res.stores.assign(hood=res.stores["store_id"].map(hoods.store_hoods()))
    towns = (
        all_stores[all_stores["city"] != ""]
        .groupby("city")["store_id"]
        .count()
        .sort_values(ascending=False)
    )
    brands = all_stores.groupby("brand")["store_id"].count().sort_values(ascending=False)

    ui.section("Where to shop", "Narrow to your towns and the chains you'd go to.")
    c1, c2, c3 = st.columns([2, 2, 2], vertical_alignment="bottom")
    where = c1.multiselect(
        "Towns",
        towns.index.tolist(),
        default=D.town_default(st.query_params.get("town"), towns.index),
        key="bk_towns",
        placeholder="Anywhere in Israel",
        format_func=lambda c: f"{ui.plain_bilingual(D.town_en(c), c)} · {towns[c]:,}",
    )
    chains = c2.multiselect(
        "Chains",
        brands.index.tolist(),
        key="bk_chains",
        placeholder="Any chain",
        format_func=lambda b: f"{b} · {brands[b]}",
    )
    default_min = max(1, math.ceil(n * 0.75))
    min_items = (
        c3.slider(
            "Compare stores that carry at least",
            1,
            n,
            value=min(default_min, n),
            key=f"bk_min_{n}",
            format=f"%d of {n} items",
            help="Few stores list every item of a long basket. Items a store doesn't list are "
            "counted at their national typical price, so stores stay comparable.",
        )
        if n > 1
        else 1
    )
    hood_pick = _hood_picker(all_stores, where)
    local = all_stores
    if where:
        local = local[local["city"].isin(where)]
    if chains:
        local = local[local["brand"].isin(chains)]
    if hood_pick is not None:
        local = local[local["hood"] == hood_pick]
    place = (
        "in Israel"
        if not where
        else ("in " + ", ".join(where[:3]) + ("…" if len(where) > 3 else ""))
    )
    if hood_pick is not None:
        names = hoods.polygons().set_index("hood")["name"]
        place = f"in {names.get(hood_pick, 'this neighbourhood')}, {where[0]}"
    if local.empty:
        st.info("No store matches those towns and chains.")
        return
    pool, used_min = D.comparison_pool(local, min_items, n)

    if pool.empty and where == [D.DEFAULT_TOWN] and hood_pick is None:
        wider = all_stores
        if chains:
            wider = wider[wider["brand"].isin(chains)]
        wider_pool, wider_used = D.comparison_pool(wider, min_items, n)
        if not wider_pool.empty:
            st.warning(
                f"No Tel Aviv-Yafo store carries at least {used_min} of {n} items, "
                "so the cheapest basket anywhere in Israel is shown instead. "
                "Lower the 'carry at least' setting or widen the towns to compare "
                "Tel Aviv stores."
            )
            local, pool, place = wider, wider_pool, "in Israel (widened from Tel Aviv-Yafo)"
            used_min = wider_used
    if not pool.empty and used_min < min_items:
        st.info(
            f"Fewer than 3 stores {place} carry at least {min_items} of {n} items, "
            f"so the comparison stepped down to stores carrying at least {used_min} of {n}: "
            f"{len(pool):,} stores compared. Items a store does not list are counted "
            "at their national typical price, so totals stay comparable."
        )
    if len(pool) == 1:
        st.warning(
            f"Only one store {place} carries at least {used_min} of {n} items, so there "
            "is nothing to compare it against — treat this as that store's price, "
            "not proof it is the cheapest. Widen the towns or lower the "
            "'carry at least' setting for a real comparison."
        )
    elif len(pool) == 2:
        st.info(
            f"Only 2 stores {place} carry at least {used_min} of {n} items, "
            "so this comparison is thin. Widen the towns for more choice."
        )
    if pool.empty:
        best_cov = int(local["carried"].max())
        ui.hero(
            f"{best_cov} of {n}",
            f"items is the most any store {place} carries",
            ui.markup(
                "Lower the 'carry at least' setting, remove a rarely stocked item, or widen the towns."
            ),
        )
        return
    best = pool.iloc[0]
    saving = (1 - best["est_total"] / res.typical_total) * 100 if res.typical_total else np.nan
    cover = (
        "carries everything"
        if best["carried"] == n
        else f"carries {int(best['carried'])} of {n}; the rest counted at typical prices"
    )
    sub = (
        f"at {ui.place(best['banner'], best['store_name'], best['city'], D.town_en(best['city']))}"
        + f" ({cover}) · the same basket at typical prices: <b>{ui.ils(res.typical_total)}</b>"
    )
    if np.isfinite(saving) and saving > 0.5:
        sub += (
            f" · <span class='good'>you save {ui.ils(res.typical_total - best['est_total'])} "
            f"({saving:.0f}%)</span>"
        )
    sub += f" · {len(pool):,} store{'s' if len(pool) != 1 else ''} compared"
    hero_label = f"only store compared {place}" if len(pool) == 1 else f"cheapest basket {place}"
    ui.hero(ui.ils(best["est_total"]), hero_label, ui.markup(sub))
    # Date the headline total where it stands, not only in the page footer:
    # the same honest label the Overview and Compare prices pages use, which
    # says the feed age is unknown when no feed has been seen yet.
    st.caption(D.price_age_label())
    pick = D.best_pick(res, pool)
    if pick is not None:
        ui.section(
            "Your best pick, item by item",
            "Shelf prices for pickup. Delivery fees are not in the price data, "
            "so they are not included. Items this store does not list are "
            "counted at their national typical price and marked.",
        )
        ui.render_html(ui.breakdown_table(pick["breakdown"].to_dict("records")))
        if pick["filled_total"] > 0:
            st.caption(
                f"Of the {ui.ils(pick['total'])} total, {ui.ils(pick['own_total'])} is this "
                f"store's own listed prices and {ui.ils(pick['filled_total'])} is typical-price "
                "filling for items it does not list."
            )
    from config import is_vat_free_city

    if is_vat_free_city(best.get("city") if hasattr(best, "get") else best["city"]):
        st.caption(
            "Eilat is a VAT-free zone, so its stores' shelf prices are about 15% lower. Pick your own "
            "towns above for a fair comparison."
        )

    _has_produce = "kind" in res.items and (res.items["kind"] == "produce").any()
    if _has_produce and "chain_id" in best:
        try:
            _note = W.note_for_chain(
                W.weekend_effect(W.load_chain_history()),
                best["chain_id"],
                str(best["banner"]),
            )
        except Exception:
            _note = None
        if _note:
            st.caption(_note)

    priciest = pool.iloc[-1]
    full = int((local["carried"] == n).sum())
    ui.stat_tiles(
        [
            (
                "Typical basket",
                ui.ils(res.typical_total),
                "Each item's national typical price × quantity.",
            ),
            (
                "Most expensive store" if len(pool) > 1 else "Only store compared",
                ui.ils(priciest["est_total"]),
                ui.plain_place(
                    priciest["banner"],
                    priciest["store_name"],
                    priciest["city"],
                    D.town_en(priciest["city"]),
                ),
            ),
            (
                "Cheapest vs dearest" if len(pool) > 1 else "Comparison",
                ui.ils(priciest["est_total"] - best["est_total"]) if len(pool) > 1 else "—",
                "What you'd save at the cheapest store versus the most expensive one compared."
                if len(pool) > 1
                else "Only one store qualified, so there is no rival to compare against.",
            ),
            ("Stores compared", f"{len(pool):,}", f"{full:,} {place} list every item."),
        ]
    )

    banners = D.banner_baskets(pool, res.typical_total)
    ui.section(
        "Basket total by banner",
        "Line: cheapest to dearest store of the banner; dot and label: "
        "its typical basket. Dashed: the basket at national typical prices.",
    )
    ui.range_chart(
        banners.head(30),
        x_title="Basket total (₪)",
        reference=res.typical_total,
        reference_label="typical",
        tooltip=[
            alt.Tooltip("banner:N", title="Banner"),
            alt.Tooltip("stores:Q", title="Stores", format=","),
            alt.Tooltip("carried:Q", title=f"Items listed (median, of {n})", format=".0f"),
            alt.Tooltip("min:Q", title="Cheapest store (₪)", format=",.2f"),
            alt.Tooltip("median:Q", title="Typical store (₪)", format=",.2f"),
            alt.Tooltip("max:Q", title="Dearest store (₪)", format=",.2f"),
            alt.Tooltip("vs_typical:Q", title="vs. typical (%)", format="+.1f"),
        ],
    )
    if len(banners) > 30:
        st.caption(f"The 30 cheapest of {len(banners)} banners.")

    if n >= 3:
        pairs = D.best_store_pairs(res, pool)
        ui.section(
            "Split it between two stores",
            "Buy each item at whichever of two stores in the same town "
            "sells it for less. The best pairs, and what they save over the cheapest single store there.",
        )
        if pairs.empty:
            st.caption(
                "No pair of stores in the same town beats shopping at one store for this basket."
            )
        else:
            top = pairs.iloc[0]
            ui.render_html(
                ui.markup(
                    f"<div class='note'>Best split: <b>{ui.ils(top['total'])}</b> in {ui.town(top['city'], D.town_en(top['city']))}, "
                    f"<span class='good'>{ui.ils(top['save'])} less</span> than the cheapest single store there "
                    f"({ui.ils(top['single'])}).</div>"
                )
            )
            pairs = pairs.assign(city=pairs["city"].map(ui.town_text))
            st.dataframe(
                pairs[
                    [
                        "city",
                        "total",
                        "save",
                        "store_a",
                        "items_a",
                        "store_b",
                        "items_b",
                        "list_a",
                        "list_b",
                    ]
                ],
                hide_index=True,
                column_config={
                    "city": "Town",
                    "total": st.column_config.NumberColumn("Split total", format="₪%.2f"),
                    "save": st.column_config.NumberColumn("You save", format="₪%.2f"),
                    "store_a": "Store 1",
                    "items_a": st.column_config.NumberColumn("Items", format="localized"),
                    "store_b": "Store 2",
                    "items_b": st.column_config.NumberColumn("Items", format="localized"),
                    "list_a": "Buy at store 1",
                    "list_b": "Buy at store 2",
                },
            )

    ui.section(
        "Cheapest stores",
        f"The 50 cheapest stores {place}. 'Missing' items are counted at their "
        "national typical price.",
    )
    top = pool.head(50).copy()
    top["vs_typical"] = (top["est_total"] / res.typical_total - 1) * 100
    top["city"] = top["city"].map(ui.town_text)
    st.dataframe(
        top[
            [
                "est_total",
                "vs_typical",
                "carried",
                "banner",
                "store_name",
                "address",
                "city",
                "missing",
            ]
        ],
        hide_index=True,
        column_config={
            "est_total": st.column_config.NumberColumn("Basket", format="₪%.2f"),
            "vs_typical": st.column_config.NumberColumn("vs. typical", format="%+.1f%%"),
            "carried": st.column_config.ProgressColumn(
                "Items listed", format=f"%d of {n}", min_value=0, max_value=n
            ),
            "banner": "Banner",
            "store_name": "Store",
            "address": "Address",
            "city": "Town",
            "missing": "Missing",
        },
    )
    _store_map(pool, res)
    _hood_map(pool, res, where)


NO_HOOD = -1


def _hood_picker(stores: pd.DataFrame, where: list[str]) -> int | None:
    """A neighbourhood picker for one town: the town's neighbourhoods that have compared stores."""
    if len(where) != 1 or "hood" not in stores:
        st.session_state.pop("bk_hood", None)
        return None
    town = stores[(stores["city"] == where[0]) & stores["hood"].notna()]
    if town.empty:
        return None
    counts = town.groupby(town["hood"].astype(int))["store_id"].count()
    names = hoods.polygons().set_index("hood")["name"].to_dict()
    options = [NO_HOOD] + sorted(counts.index.tolist(), key=lambda h: str(names.get(h, h)))
    if st.session_state.get("bk_hood") not in options:
        st.session_state["bk_hood"] = NO_HOOD
    choice = st.selectbox(
        "Neighbourhood",
        options,
        key="bk_hood",
        format_func=lambda h: (
            "Whole town" if h == NO_HOOD else f"{names.get(h, h)} · {int(counts[h]):,}"
        ),
    )
    return None if choice == NO_HOOD else int(choice)


def _pick_hood() -> None:
    """A click on a neighbourhood picks its town in the Towns filter and the neighbourhood in
    the Neighbourhood picker (so the list narrows to it, from anywhere in Israel)."""
    state = st.session_state.get("bk_hood_map") or {}
    objects = (state.get("selection") or {}).get("objects", {}).get("hoods") or []
    if not objects:
        return
    picked = objects[0]
    st.session_state["bk_hood"] = int(picked["hood"])
    if picked.get("city"):
        st.session_state["bk_towns"] = [picked["city"]]


def _hood_map(pool: pd.DataFrame, res: D.BasketResult, where: list[str]) -> None:
    """Neighbourhoods shaded by their cheapest basket against typical: the chosen town's, or
    every neighbourhood with a compared store when no town is picked."""
    if "hood" not in pool or pool.empty:
        return
    town = pool[pool["hood"].notna()].assign(hood=lambda d: d["hood"].astype(int))
    if town.empty:
        return
    single = len(where) == 1
    title = f"Neighbourhoods in {where[0]}" if single else "Neighbourhoods in Israel"
    with st.expander(title, icon=":material/map:", expanded=True):
        best = town.sort_values("est_total").drop_duplicates("hood")
        stores_per = town.groupby("hood")["store_id"].nunique().rename("stores")
        table = best[["hood", "city", "est_total", "banner", "store_name"]].merge(
            stores_per, left_on="hood", right_index=True
        )
        if res.typical_total:
            table["vs"] = (table["est_total"] / res.typical_total - 1) * 100
        else:
            table["vs"] = 0.0
        limit = min(30.0, max(5.0, float(table["vs"].abs().quantile(0.9))))
        table["_fill"] = table["vs"].map(lambda v: ui.diverging_rgb(v, limit))
        recs = table.to_dict("records")
        table["_basket"] = [ui.ils(r["est_total"]) for r in recs]
        table["_vs"] = [ui.pct(r["vs"], 1) for r in recs]
        table["_store"] = [
            ui.store_text(r.get("banner"), r.get("store_name"), r.get("city", "")) for r in recs
        ]
        tip = ui.tooltip_html(
            [
                ("Cheapest basket", "{_basket}"),
                ("vs. typical", "{_vs}"),
                ("Store", "{_store}"),
                ("Stores compared", "{stores}"),
            ],
            title="{name}",
        )
        polys = hoods.polygons()
        polys_here = polys[polys["hood"].isin(table["hood"])]  # the ones with a price to show
        st.caption("Click a neighbourhood to narrow the list to it.")
        ui.map_deck(
            ui.hood_choropleth(table, tooltip=tip, polygons=polys, carry=("city",)),
            height=480,
            key="bk_hood_map",
            on_select=_pick_hood,
            **ui.fit_view(polys_here),
        )


def _pick_town() -> None:
    """A click on a town on the map picks that town in the Towns filter (the next run shows it)."""
    state = st.session_state.get("bk_map") or {}
    objects = (state.get("selection") or {}).get("objects", {}).get("towns") or []
    if not objects:
        return
    cities = st.session_state.get("bk_area_cities", {}).get(objects[0].get("area_id"), [])
    if cities:
        st.session_state["bk_towns"] = list(cities)


def _store_map(pool: pd.DataFrame, res: D.BasketResult) -> None:
    """The cheapest compared town on a map, coloured by basket total against typical.
    Clicking a town picks it in the Towns filter."""
    n = res.n_items
    with st.expander("Map of the cheapest towns", icon=":material/map:", expanded=True):
        if not res.typical_total:
            st.caption("No typical basket to compare against yet.")
            return
        m = ui.with_coords(pool.head(300).copy())
        m["vs"] = (m["est_total"] / res.typical_total - 1) * 100
        m = m.dropna(subset=["area_id"])
        if m.empty:
            st.caption("None of these stores is in a mapped town.")
            return
        # Each map area's localities, so a click can pick them all in the Towns filter.
        mapped = ui.with_coords(pool[["store_id", "city"]].copy()).dropna(subset=["area_id"])
        st.session_state["bk_area_cities"] = {
            area: sorted(set(cities)) for area, cities in mapped.groupby("area_id")["city"]
        }
        limit = min(30.0, max(5.0, float(m["vs"].abs().quantile(0.9))))
        areas = (
            m.sort_values("est_total")
            .drop_duplicates("area_id")
            .merge(
                m.groupby("area_id").agg(
                    stores=("store_id", "nunique"), median_vs=("vs", "median")
                ),
                on="area_id",
            )
            .merge(D.area_meta(), on="area_id", how="left")
        )
        areas["_fill"] = areas["vs"].map(lambda v: ui.diverging_rgb(v, limit))
        recs = areas.to_dict("records")
        areas["_basket"] = [ui.ils(r["est_total"]) for r in recs]
        areas["_vs"] = [ui.pct(r["vs"], 1) for r in recs]
        areas["_med"] = [ui.pct(r["median_vs"], 1) for r in recs]
        areas["_store"] = [
            ui.store_text(r.get("banner"), r.get("store_name"), r.get("city", "")) for r in recs
        ]
        areas["_carried"] = [f"{int(r['carried'])} of {n}" for r in recs]
        tip = ui.tooltip_html(
            [
                ("Cheapest basket", "{_basket}"),
                ("vs. typical", "{_vs}"),
                ("Store", "{_store}"),
                ("Items listed", "{_carried}"),
                ("Town median", "{_med}"),
                ("Stores compared", "{stores}"),
            ],
            title="{area}",
        )
        st.caption("Click a town to narrow the list to it.")
        ui.ramp_legend(
            "Cheapest basket in the area against typical",
            f"cheaper ({ui.pct(-limit)})",
            f"pricier ({ui.pct(limit)})",
            (DIV_LOW, DIV_MID, DIV_HIGH),
            mid="the 300 cheapest stores compared · unshaded = no compared store in a mapped town",
        )
        ui.map_deck(
            ui.choropleth(areas, tooltip=tip),
            height=480,
            key="bk_map",
            on_select=_pick_town,
            **ui.fit_view(areas),
        )


def _town_label(city: str) -> str:
    """English town name for one town; a list of towns is shown as it is."""
    if not city or ", " in city:
        return city
    return D.town_en(city) or city


def _priced_groups(items: list[dict], prices: dict) -> tuple[list, dict]:
    groups = AL.groups_of(items)
    priced = {
        b: prices[b] for g in groups for b in g.barcodes if b in prices and not prices[b].empty
    }
    return groups, priced


def _is_chain_deal(s) -> bool:
    """A chain's deals on several items, merged into one sale (see alerts)."""
    return s.rule == "deal" and s.barcode == 0


def _price_text(value: float, merged: bool) -> str:
    """A price for the Sales table: ₪ with two decimals; for a merged chain deal the
    lowest of its items, as 'from ₪X'; a dash when there is no price at all."""
    if value is None or math.isnan(value):
        return "—"
    return f"{'from ' if merged else ''}₪{value:.2f}"


def _sales_rows(sales) -> list[dict]:
    """The Sales table's rows. Every price cell is text, so no None or nan shows."""
    return [
        {
            "item": s.item,
            "aisle": CATEGORY_LABEL.get(s.aisle, s.aisle),
            "why": (
                f"Chain deal ({len(s.item.split(', '))} items)"
                if _is_chain_deal(s)
                else ("Promotion" if s.rule == "deal" else "Under typical")
            ),
            "store": s.store,
            "town": _town_label(s.city),
            "price": _price_text(s.price, _is_chain_deal(s)),
            "usual": _price_text(s.was, _is_chain_deal(s)),
            "saves": s.off,
        }
        for s in sales
    ]


# Each product checked costs one upstream call per chain.
SALES_CHECK_PRODUCTS, SALES_CHECK_CHAINS = 30, 10


def _sales_panel(items: list[dict], prices: dict) -> None:
    """Sales near you: promotions and well-below-typical prices on the basket's items,
    at stores in the Towns picked above, filtered by aisle. With an empty basket and
    an aisle picked, that aisle's best sellers, read from the background snapshots so
    the page does not wait on the chains. Live for every visitor."""
    groups, priced = _priced_groups(items, prices)
    basket_aisles = sorted({AL.aisle_of(pp) for pp in priced.values()})
    ui.section(
        "Sales near you",
        "Promotions and low prices on your items. With no basket, pick an aisle.",
    )
    picked = st.multiselect(
        "Aisles",
        basket_aisles if priced else sorted(CATEGORY_LABEL),
        key="bk_sale_aisles",
        placeholder="All aisles",
        format_func=category_name,
    )
    towns = st.session_state.get("bk_towns") or []
    now = pd.Timestamp.now(tz="UTC")
    note = ""
    if priced:
        with st.spinner("Checking promotions…"):
            checked = dict(list(priced.items())[:SALES_CHECK_PRODUCTS])
            promos = AL.promos_for(checked, max_chains=SALES_CHECK_CHAINS)
        sales = AL.live_sales(groups, priced, promos, towns, frozenset(picked), now)
    else:
        if not picked:
            st.info(
                "Add products to your basket, or pick an aisle, to see its sales.",
                icon=":material/sell:",
            )
            return
        ready = {a: snap for a in picked if (snap := AL.load_aisle(a))}
        missing = [a for a in picked if a not in ready]
        for aisle in missing:
            AL.request_aisle(aisle)
        if missing:
            names = ", ".join(category_name(a) for a in missing)
            st.info(
                f"Sales for {names} are being prepared in the background. Pick the aisle "
                "again in a few minutes.",
                icon=":material/hourglass_top:",
            )
        if not ready:
            return
        sales = AL.aisle_sales(ready, towns, picked, now)
        prepared = min(str(snap.get("at", "")) for snap in ready.values())
        note = (
            f"Prepared {prepared} UTC: the {AL.SALES_PRODUCTS_MAX} best sellers of each aisle, "
            f"checked at the {AL.AISLE_CHAINS} biggest chains."
        )
    if not sales:
        st.info(
            "No sales or below-typical prices on these items in that area right now.",
            icon=":material/sell:",
        )
        return
    if note:
        st.caption(note)
    st.dataframe(
        pd.DataFrame(_sales_rows(sales[:30])),
        hide_index=True,
        column_config={
            "item": st.column_config.TextColumn("Item", width="medium"),
            "aisle": "Aisle",
            "why": "Why",
            "store": st.column_config.TextColumn("Where", width="medium"),
            "town": "Town",
            "price": st.column_config.TextColumn("Price now", width="small"),
            "usual": st.column_config.TextColumn("Usual", width="small"),
            "saves": st.column_config.NumberColumn("Saves", format="%.0f%%"),
        },
    )
    if len(sales) > 30:
        st.caption(f"Showing the 30 biggest of {len(sales):,} sales.")


def _owner_alerts() -> None:
    """Owner only: the sales the saved watches have found, newest first, with new ones
    marked, a button to mark them seen, and the watches themselves (deletable)."""
    if not AL.owner_key_ok(st.query_params.get("owner")):
        return
    ui.section(
        "Basket alerts",
        "Sales the saved watches have found, newest first. Checked hourly; shown here only.",
    )
    unseen = AL.unseen_count()
    checked = AL.load_checked() or "never"
    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    c1.caption(f"{unseen} new · last check {checked} (UTC)")
    if c2.button(
        "Mark all as seen",
        icon=":material/done_all:",
        disabled=unseen == 0,
        key="al_seen",
        width="stretch",
    ):
        AL.mark_all_seen()
        st.rerun()
    feed = AL.load_feed()
    if not feed:
        st.info("No sales found yet for your saved watches.", icon=":material/notifications:")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "new": "New" if not e.get("seen") else "",
                        "at": e.get("at", ""),
                        "watch": e.get("watch", ""),
                        "sale": e.get("line", ""),
                    }
                    for e in feed[:100]
                ]
            ),
            hide_index=True,
            column_config={
                "new": st.column_config.TextColumn("", width="small"),
                "at": "When (UTC)",
                "watch": "Watch",
                "sale": st.column_config.TextColumn("Sale", width="large"),
            },
        )
        if len(feed) > 100:
            st.caption(f"Showing the newest 100 of {len(feed):,}.")
    watches = AL.load_watches()
    if watches:
        with st.expander(f"Saved watches ({len(watches)})"):
            for w in watches:
                c1, c2 = st.columns([6, 1], vertical_alignment="center")
                area = AL.Area.from_dict(w.get("area") or {})
                c1.markdown(
                    f"**{w.get('name', 'Basket alert')}** · {area.describe()} · "
                    f"chain deals from {float(w.get('threshold') or 10):g}% off"
                )
                if c2.button("Delete", key=f"del_{w['id']}", icon=":material/delete:"):
                    AL.delete_watch(w["id"])
                    st.rerun()


def _save_alert(items: list[dict], prices: dict) -> None:
    """Owner only: save this basket as a price alert. Without the owner key in the
    address, nothing is shown here."""
    if not AL.owner_key_ok(st.query_params.get("owner")):
        return
    _groups, priced = _priced_groups(items, prices)
    if not priced:
        return
    with st.expander("Save as a price alert (owner)", icon=":material/notifications:"):
        name = st.text_input("Name", key="al_name", placeholder="Weekly shop", max_chars=60)
        mode = st.segmented_control(
            "Area",
            ["Towns", "Municipal areas", "Within km of a town"],
            default="Towns",
            key="al_mode",
        )
        area = AL.Area()
        if mode == "Municipal areas":
            meta = D.area_meta()
            options = meta["area_id"].astype(str).tolist() if not meta.empty else []
            label = (
                dict(zip(meta["area_id"].astype(str), meta["area"], strict=False))
                if not meta.empty
                else {}
            )
            picked = st.multiselect(
                "Municipal areas", options, key="al_areas", format_func=lambda a: label.get(a, a)
            )
            area = AL.Area(area_ids=tuple(picked))
        elif mode == "Within km of a town":
            towns = sorted(D.stores_df()["city"].dropna().unique().tolist())
            c1, c2 = st.columns(2)
            town = c1.selectbox("Town", towns, key="al_near", format_func=_town_label, index=None)
            km = c2.slider("Within km", 1, 30, 5, key="al_km")
            if town:
                area = AL.Area(near_town=town, near_km=float(km))
        else:
            towns = sorted(D.stores_df()["city"].dropna().unique().tolist())
            picked = st.multiselect("Towns", towns, key="al_towns", format_func=_town_label)
            area = AL.Area(towns=tuple(picked))
        aisles = st.multiselect(
            "Aisles (optional)",
            sorted({AL.aisle_of(pp) for pp in priced.values()}),
            key="al_aisles",
            placeholder="Every aisle in the basket",
            format_func=category_name,
        )
        threshold = st.slider(
            "Chain deals at least this much off (%)",
            5,
            50,
            10,
            key="al_threshold",
            help="Price-under-typical alerts need 15% and drops need 5%.",
        )
        if st.button("Save alert", type="primary", icon=":material/save:", key="al_save"):
            if area.is_everywhere:
                st.warning("Pick towns, municipal areas or a town and distance first.")
            else:
                try:
                    AL.add_watch(
                        name=name,
                        code=nav.encode(items),
                        area=area,
                        aisles=aisles,
                        threshold=threshold,
                    )
                    st.success(
                        "Saved. It is checked hourly, and new sales appear in Basket alerts above."
                    )
                except ValueError as exc:
                    st.warning(str(exc))


def render() -> None:
    nav.sync_url()
    ui.page_intro(
        "Basket",
        "Make a shopping list and see which chain, store or pair of stores is cheapest for it.",
    )

    empty = not nav.basket()
    names = ["Search", "Aisles", "Fruit & veg"]
    bodies = [_tab_search, _tab_aisles, _tab_produce]
    if not empty:  # an empty basket shows these as cards below instead
        names.append("Ready-made")
        bodies.append(_tab_presets)
    names.append("Share")
    bodies.append(_tab_share)
    for tab, body in zip(st.tabs(names), bodies, strict=True):
        with tab:
            body()

    items = nav.basket()
    if not items:
        st.markdown("Your basket is empty. Totals by chain and store appear here as you add items.")
        _starters()
        # With no basket, the sales panel still works: pick an aisle to see its best sellers.
        _sales_panel([], {})
        _owner_alerts()
        return

    head, clear = st.columns([5, 1], vertical_alignment="bottom")
    with head:
        ui.section(f"Your basket · {len(items)} item{'s' if len(items) != 1 else ''}")
    if clear.button("Clear", icon=":material/delete_sweep:", width="stretch"):
        nav.basket_clear()
        st.rerun()
    _editor()

    barcodes = sorted({b for it in items if it["kind"] == "product" for b in it["barcodes"]})
    with st.spinner(f"Pricing {len(items)} items at every store…"):
        prices = D.many_product_prices(barcodes) if barcodes else {}
        produce_std = (
            P.main_basis(P.standard()) if any(it["kind"] == "produce" for it in items) else None
        )
    res = D.compute_basket(items, prices, produce_std)
    unpriced = res.items[res.items["stores"] == 0]["label"].tolist() if not res.items.empty else []
    if unpriced:
        st.warning(
            "No current prices for: " + ", ".join(unpriced) + ". They're left out of the totals.",
            icon=":material/warning:",
        )
    if res.stores.empty:
        st.warning("No store lists any of these items right now.")
        return
    _results(res)
    _sales_panel(items, prices)
    _owner_alerts()
    _save_alert(items, prices)

    ui.section(
        "Item by item",
        "Each item's typical price, and the banner where it's cheapest (by that "
        "banner's typical price).",
    )
    # Two-column rows (same as best-pick breakdown) so a phone never
    # scrolls sideways for this table.
    ui.render_html(
        ui.breakdown_table(
            [
                {
                    "item": r.label,
                    "qty": r.qty,
                    "unit": r.unit,
                    "line": r.line_typical,
                    "typical_line": None,
                    "status": (
                        f"typical {ui.ils(r.typical)} · cheapest at {r.cheapest_banner} "
                        f"{ui.ils(r.cheapest_price)} · {int(r.stores):,} stores selling"
                    ),
                }
                for r in res.items.itertuples()
            ]
        )
    )
