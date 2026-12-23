"""Checks the deal archive against itself, against the CBS reference, and against its own
row count. Writes history_data/audit.json (for the app) and history_data/audit.md (for people).

Every number here is recomputed on each build; nothing is typed in by hand.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from . import clean as C


def _ts(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).isoformat()


def _kind_table(deals: pd.DataFrame) -> list[dict]:
    grouped = deals.groupby("deal_nature").agg(rows=("is_home", "size"), home=("is_home", "sum"))
    grouped = grouped.sort_values("rows", ascending=False)
    return [
        {"deal_nature": idx, "rows": int(r.rows), "counted_as_home": bool(idx in C.HOME_KINDS)}
        for idx, r in grouped.iterrows()
    ]


def build(
    deals: pd.DataFrame,
    stats: dict,
    cbs: pd.DataFrame,
    archive_manifest: dict,
    latest_full: int,
) -> dict:
    """Assemble every audit figure. `deals` is the classified frame from clean.load()."""
    schema_total = archive_manifest.get("schema_total_rows")

    # Settlement codes vs the CBS reference.
    blank = deals["settlement_code"].eq("")
    codes = deals.loc[~blank, "settlement_code"]
    code_set = set(codes.unique())
    cbs_codes = set(cbs["settlement_code"])
    unmatched = (
        deals.loc[~blank & ~deals["settlement_code"].isin(cbs_codes)]
        .groupby("settlement_code")
        .agg(name=("settlement", lambda s: s.mode().iat[0]), rows=("settlement", "size"))
        .sort_values("rows", ascending=False)
        .reset_index()
    )
    unmatched_list = [
        {"settlement_code": r.settlement_code, "archive_name": r.name, "rows": int(r.rows)}
        for r in unmatched.itertuples()
    ]

    # Names: the archive's spelling against CBS for codes that do match.
    archive_name = (
        deals.loc[~blank].groupby("settlement_code")["settlement"].agg(lambda s: s.mode().iat[0])
    )
    cbs_name = cbs.set_index("settlement_code")["name_he"]
    both = archive_name.to_frame("archive").join(cbs_name.rename("cbs"), how="inner")
    mismatch = both[both["archive"] != both["cbs"]]
    mismatch_examples = [
        {
            "settlement_code": idx,
            "archive": r.archive,
            "cbs": r.cbs,
            "rows": int((deals["settlement_code"] == idx).sum()),
        }
        for idx, r in mismatch.head(10).iterrows()
    ]

    # Localities in CBS with no deal at all, and whether they have a point.
    no_deals = cbs[~cbs["settlement_code"].isin(code_set)]
    no_point = cbs[cbs["lat"].isna()] if "lat" in cbs else cbs[cbs["east"].isna()]

    # Home sales waterfall.
    homes = deals[deals["is_home"]]
    waterfall = []
    remaining = len(homes)
    counts = homes["price_reason"].value_counts()
    for reason in C.REASONS[1:]:
        dropped = int(counts.get(reason, 0))
        waterfall.append({"rule": reason, "dropped": dropped})
        remaining -= dropped
    waterfall.append({"rule": C.CLEAN, "dropped": 0, "kept": remaining})

    # Largest raw amounts, excluded or not, so an outlier is visible rather than hidden.
    top = deals.nlargest(10, "deal_amount")
    extremes = [
        {
            "settlement": r.settlement,
            "deal_date": r.deal_date.date().isoformat(),
            "deal_amount_nis": float(r.deal_amount),
            "asset_area_m2": None if pd.isna(r.asset_area) else float(r.asset_area),
            "deal_nature": r.deal_nature,
            "price_reason": r.price_reason,
        }
        for r in top.itertuples()
    ]

    area = deals["asset_area"]
    nonzero_area = area[area > 0]
    declared_diff = (deals["declared_amount"] != deals["deal_amount"]).sum()

    first_seen_day = deals["first_seen"].dt.date
    first_day = first_seen_day.min()
    on_first_day = int((first_seen_day == first_day).sum())
    seen_after_scraped = int((deals["first_seen"] > deals["scraped_at"]).sum())

    home_top = deals[deals["is_home"]].nlargest(10, "deal_amount")
    home_extremes = [
        {
            "settlement": r.settlement,
            "deal_date": r.deal_date.date().isoformat(),
            "deal_amount_nis": float(r.deal_amount),
            "asset_area_m2": None if pd.isna(r.asset_area) else float(r.asset_area),
            "deal_nature": r.deal_nature,
            "price_reason": r.price_reason,
        }
        for r in home_top.itertuples()
    ]

    by_year = []
    for year, g in deals.groupby("deal_year"):
        by_year.append(
            {
                "year": int(year),
                "rows": int(len(g)),
                "home_rows": int(g["is_home"].sum()),
                "clean_home_sales": int(g["is_clean"].sum()),
                "partial_year": bool(year > latest_full),
            }
        )

    scraped_dates = deals["scraped_at"].dt.date.nunique()

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {
            "name": "over.org.il archive of gov.il deal records (Tax Authority, מיסוי מקרקעין)",
            "retrieved_at": archive_manifest.get("retrieved_at"),
            "sha256": archive_manifest.get("sha256"),
            "bytes": archive_manifest.get("bytes"),
            "schema_total_rows": schema_total,
            "licence": "Public government data: the Tax Authority's deal records, published on gov.il. over.org.il states no separate licence for its copy.",
        },
        "rows": {
            "read": stats["rows_read"],
            "schema_total": schema_total,
            "matches_schema_total": schema_total is not None and stats["rows_read"] == schema_total,
            "duplicate_full_rows": stats["duplicate_full_rows"],
            "duplicate_deal_keys_dropped": stats["duplicate_deal_keys_dropped"],
            "after_dedupe": stats["rows_after_dedupe"],
            "parse_failures": stats["parse_failures"],
        },
        "dates": {
            "deal_date_min": _ts(deals["deal_date"].min()),
            "deal_date_max": _ts(deals["deal_date"].max()),
            "first_seen_min": _ts(deals["first_seen"].min()),
            "first_seen_max": _ts(deals["first_seen"].max()),
            "scraped_at_min": _ts(deals["scraped_at"].min()),
            "scraped_at_max": _ts(deals["scraped_at"].max()),
            "distinct_scrape_days": int(scraped_dates),
            "latest_full_year": latest_full,
            "first_seen_day_first": first_day.isoformat(),
            "rows_first_seen_on_first_day": on_first_day,
            "rows_first_seen_after_scraped_at": seen_after_scraped,
        },
        "codes": {
            "blank_code_rows": int(blank.sum()),
            "distinct_codes": int(len(code_set)),
            "codes_matched_to_cbs": int(len(code_set & cbs_codes)),
            "unmatched_codes": unmatched_list,
            "name_mismatch_codes": int(len(mismatch)),
            "name_mismatch_examples": mismatch_examples,
            "cbs_localities": int(len(cbs)),
            "cbs_localities_without_deals": int(len(no_deals)),
            "cbs_localities_without_point": int(len(no_point)),
        },
        "deal_kinds": _kind_table(deals),
        "portion": {
            "rows_full_share": int((deals["portion"] == 1.0).sum()),
            "rows_partial_share": int((deals["portion"] != 1.0).sum()),
            "rows_zero_share": int((deals["portion"] == 0.0).sum()),
        },
        "area": {
            "zero_or_blank": int((area.fillna(0) <= 0).sum()),
            "median_nonzero_m2": float(nonzero_area.median()),
            "p99_nonzero_m2": float(nonzero_area.quantile(0.99)),
        },
        "amounts": {
            "declared_differs_from_deal": int(declared_diff),
            "declared_zero": int((deals["declared_amount"] == 0).sum()),
            "deal_amount_max": float(deals["deal_amount"].max()),
            "largest_amounts": extremes,
            "largest_home_sales": home_extremes,
        },
        "home_waterfall": waterfall,
        "home_rows": int(len(homes)),
        "clean_home_sales": int(homes["is_clean"].sum()),
        "by_year": by_year,
        "limits": [
            "Price uses deal_amount. declared_amount differs in a minority of rows and is reported above, not used.",
            "Per-m² figures use asset_area, which the archive leaves at zero or blank for many rows; those rows are excluded from per-m² figures only.",
            "Only full-ownership rows (portion = 1) are priced. A share of a unit is not a per-unit price.",
            "Home sales with an unparseable deal date are excluded from every price figure, since they cannot be placed in a year.",
            "Prices are nominal ₪ at the time of each deal. No inflation adjustment is applied.",
            "Plausibility limits are judgement calls (see README). Changing them changes the counts in the waterfall.",
            "Settlement codes are joined to CBS by code, not by name. Archive spellings differ from CBS for some codes; the CBS spelling is shown.",
            "Codes CBS does not list (3400, Hebron) stay in the locality tables with no CBS name, district or map point.",
            "Rows with a blank settlement code (צהל) cannot be placed in a locality, so they are never counted as clean sales.",
        ],
    }


def to_markdown(a: dict) -> str:
    rows, codes, dates = a["rows"], a["codes"], a["dates"]
    lines = [
        "# Audit of the Israel deal archive",
        "",
        f"Generated {a['generated_at']}. Every figure below is recomputed by `pipeline/build.py`.",
        "",
        "## Source",
        f"- Retrieved: {a['source']['retrieved_at']}",
        f"- SHA-256: `{a['source']['sha256']}`",
        f"- Size: {a['source']['bytes']:,} bytes",
        f"- Rows read: {rows['read']:,} (source schema total: {rows['schema_total']:,}; match: {'yes' if rows['matches_schema_total'] else 'NO'})",
        f"- Licence: {a['source']['licence']}",
        "",
        "## Integrity",
        f"- Exact duplicate rows: {rows['duplicate_full_rows']:,}",
        f"- Duplicate deals (same key, different scrape): {rows['duplicate_deal_keys_dropped']:,} dropped",
        f"- Rows after dedupe: {rows['after_dedupe']:,}",
        "- Unparseable values: "
        + (", ".join(f"{k} {v:,}" for k, v in rows["parse_failures"].items() if v) or "none"),
        "",
        "## Dates",
        f"- Deal dates: {dates['deal_date_min'][:10]} to {dates['deal_date_max'][:10]}",
        f"- Distinct scrape days: {dates['distinct_scrape_days']}",
        f"- first_seen values start on {dates['first_seen_day_first']}; {dates['rows_first_seen_on_first_day']:,} rows ({dates['rows_first_seen_on_first_day'] / rows['read']:.0%}) carry that first day.",
        f"- first_seen is later than scraped_at in {dates['rows_first_seen_after_scraped_at']:,} rows. The two timestamps do not describe the same event, so neither is used for prices and no registration lag is reported.",
        f"- Latest full calendar year used for 'latest year' figures: {dates['latest_full_year']}",
        "",
        "## Settlement codes",
        f"- Blank code rows: {codes['blank_code_rows']:,}",
        f"- Distinct codes: {codes['distinct_codes']:,}; matched to CBS: {codes['codes_matched_to_cbs']:,}",
    ]
    for u in codes["unmatched_codes"]:
        lines.append(
            f"  - Not in CBS: code {u['settlement_code']} ({u['archive_name']}), {u['rows']:,} rows"
        )
    lines += [
        f"- Archive name differs from CBS name for {codes['name_mismatch_codes']:,} codes",
        f"- CBS localities: {codes['cbs_localities']:,}; with no deal at all: {codes['cbs_localities_without_deals']:,}; without a map point: {codes['cbs_localities_without_point']:,}",
        "",
        "## Deal types",
        "| deal_nature | rows | counted as home |",
        "|---|---:|:-:|",
    ]
    for k in a["deal_kinds"]:
        lines.append(
            f"| {k['deal_nature']} | {k['rows']:,} | {'yes' if k['counted_as_home'] else ''} |"
        )
    lines += [
        "",
        "## Home sales: what the price figures use",
        f"Home sales in the archive: {a['home_rows']:,}. Each is either clean or excluded by the first rule it fails.",
        "",
        "| rule | excluded |",
        "|---|---:|",
    ]
    for w in a["home_waterfall"]:
        if w["rule"] == "clean":
            lines.append(f"| **clean (used for price figures)** | **{w.get('kept', 0):,}** |")
        else:
            lines.append(f"| {w['rule']} | {w['dropped']:,} |")
    p, ar, am = a["portion"], a["area"], a["amounts"]
    lines += [
        "",
        "## Other fields",
        f"- Portion: {p['rows_full_share']:,} full share, {p['rows_partial_share']:,} partial, {p['rows_zero_share']:,} zero",
        f"- asset_area zero or blank: {ar['zero_or_blank']:,}; non-zero median {ar['median_nonzero_m2']:.0f} m², 99th percentile {ar['p99_nonzero_m2']:.0f} m²",
        f"- declared_amount differs from deal_amount: {am['declared_differs_from_deal']:,}; declared zero: {am['declared_zero']:,}",
        "",
        "## Largest amounts in the archive",
        "| date | settlement | amount ₪ | area m² | deal_nature | reason |",
        "|---|---|---:|---:|---|---|",
    ]
    for e in am["largest_amounts"]:
        area = "" if e["asset_area_m2"] is None else f"{e['asset_area_m2']:.0f}"
        lines.append(
            f"| {e['deal_date']} | {e['settlement']} | {e['deal_amount_nis']:,.0f} | {area} | {e['deal_nature']} | {e['price_reason']} |"
        )
    lines += [
        "",
        "## Rows and clean sales by year",
        "| year | rows | home rows | clean home sales | partial year |",
        "|---:|---:|---:|---:|:-:|",
    ]
    for y in a["by_year"]:
        lines.append(
            f"| {y['year']} | {y['rows']:,} | {y['home_rows']:,} | {y['clean_home_sales']:,} | {'yes' if y['partial_year'] else ''} |"
        )
    lines += [
        "",
        "## Largest home sales (before the price rules)",
        "| date | settlement | amount ₪ | area m² | deal_nature | reason |",
        "|---|---|---:|---:|---|---|",
    ]
    for e in am["largest_home_sales"]:
        area = "" if e["asset_area_m2"] is None else f"{e['asset_area_m2']:.0f}"
        lines.append(
            f"| {e['deal_date']} | {e['settlement']} | {e['deal_amount_nis']:,.0f} | {area} | {e['deal_nature']} | {e['price_reason']} |"
        )
    lines += ["", "## Limits", *[f"- {item}" for item in a["limits"]], ""]
    return "\n".join(lines)
