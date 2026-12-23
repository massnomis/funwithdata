"""Offline hedonic price model for the Sales breakdown tab. Writes sources/hedonic.json.

    python build_hedonic.py                    # reads data/nadlan.sqlite
    python build_hedonic.py --db some.sqlite
    python build_hedonic.py --since 2022-01-01 # fit on recent years only

Model, by least squares on the cleaned deals (sales_breakdown.prepare; known rooms and build year):

    log(price) = a + b1*log(area) + b2*rooms + b3*age/10 + b4*new_or_planned + town + quarter

``age`` is the deal year minus the build year, from 0 to 60. Town and quarter are fixed effects (towns
with at least MIN_TOWN_DEALS deals; the rest share one baseline). The numbers are associations on
declared prices, not causal effects. Normal equations are built in chunks so memory stays small.
The fit uses the whole deal archive (1998 on) unless ``--since`` says otherwise: the model is
built year by year straight from the database, so memory stays flat. No Streamlit here.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import date, datetime
from pathlib import Path

import deals as dealmod
import numpy as np
import pandas as pd
import sales_breakdown as sb

HERE = Path(__file__).resolve().parent
MIN_TOWN_DEALS = 300
CHUNK = 40_000


def design(d: pd.DataFrame, towns: list[str], quarters: list[pd.Timestamp]) -> np.ndarray:
    age = (d["deal_year"] - d["year_built"]).clip(0, 60)
    cols = [
        np.ones(len(d)),
        np.log(d["area_sqm"].to_numpy(float)),
        d["rooms"].to_numpy(float),
        age.to_numpy(float) / 10,
        (d["year_built"] > d["deal_year"]).to_numpy(float),
    ]
    x = np.column_stack(cols)
    town_ix = pd.Categorical(d["settlement"].astype(str), categories=towns).codes
    tm = np.zeros((len(d), len(towns)))
    ok = town_ix >= 0
    tm[np.flatnonzero(ok), town_ix[ok]] = 1
    q_ix = pd.Categorical(d["quarter"], categories=quarters).codes  # first quarter = baseline
    qm = np.zeros((len(d), len(quarters) - 1))
    ok = q_ix > 0
    qm[np.flatnonzero(ok), q_ix[ok] - 1] = 1
    return np.hstack([x, tm, qm])


def _chunks(conn: sqlite3.Connection, since: date):
    """Prepared deals for one year at a time, with a known room count and build year."""
    first, last = conn.execute("SELECT MIN(date), MAX(date) FROM deals").fetchone()
    if not first or not last:
        return
    for year in range(max(int(first[:4]), since.year), int(last[:4]) + 1):
        raw = dealmod.load(conn, max(since, date(year, 1, 1)), date(year + 1, 1, 1))
        if raw.empty:
            continue
        d = sb.prepare(dealmod.apartments(raw))
        d = d[(d["rooms"] > 0) & (d["year_built"] > 0)]
        if not d.empty:
            yield d


def fit_history(conn: sqlite3.Connection, since: date) -> dict:
    """The same model as ``fit``, estimated over every deal from ``since`` on, in two passes."""
    counts, quarters, areas, n, sum_y, sum_y2 = {}, set(), [], 0, 0.0, 0.0
    for d in _chunks(conn, since):
        for name, c in d["settlement"].astype(str).value_counts().items():
            counts[name] = counts.get(name, 0) + int(c)
        quarters.update(d["quarter"].unique())
        areas.append(d["area_sqm"].to_numpy(float))
        y = np.log(d["amount"].to_numpy(float))
        n += len(y)
        sum_y += float(y.sum())
        sum_y2 += float((y * y).sum())
    if n == 0:
        raise SystemExit(f"no deals with rooms and build year from {since}")
    towns = sorted(t for t, c in counts.items() if c >= MIN_TOWN_DEALS)
    quarters = sorted(quarters)
    k = 5 + len(towns) + len(quarters) - 1
    xtx, xty = np.zeros((k, k)), np.zeros(k)
    for d in _chunks(conn, since):
        x = design(d, towns, quarters)
        y = np.log(d["amount"].to_numpy(float))
        xtx += x.T @ x
        xty += x.T @ y
    beta = np.linalg.lstsq(xtx + 1e-9 * np.eye(k), xty, rcond=None)[0]
    # At the least-squares solution XᵀXβ = Xᵀy, so the residual sum of squares is yᵀy − βᵀXᵀy.
    sse = sum_y2 - float(beta @ xty)
    r2 = 1 - sse / (sum_y2 - sum_y * sum_y / n)
    tb = beta[5 : 5 + len(towns)]
    weights = pd.Series(counts)[towns].to_numpy(float)
    centred = tb - np.average(tb, weights=weights)
    premiums = sorted(zip(towns, centred, weights, strict=True), key=lambda t: -t[1])
    return {
        "n": n,
        "r2": r2,
        "log_area": beta[1],
        "room": beta[2],
        "per_decade": beta[3],
        "new": beta[4],
        "median_area": float(np.median(np.concatenate(areas))),
        "premiums": premiums,
        "towns": len(towns),
        "quarters": len(quarters),
        "since": since.isoformat(),
    }


def fit(d: pd.DataFrame) -> dict:
    d = d[(d["rooms"] > 0) & (d["year_built"] > 0)]
    counts = d["settlement"].astype(str).value_counts()
    towns = sorted(counts[counts >= MIN_TOWN_DEALS].index)
    quarters = sorted(d["quarter"].unique())
    k = 5 + len(towns) + len(quarters) - 1
    xtx, xty = np.zeros((k, k)), np.zeros(k)
    y_all = np.log(d["amount"].to_numpy(float))
    for i in range(0, len(d), CHUNK):
        x = design(d.iloc[i : i + CHUNK], towns, quarters)
        y = y_all[i : i + CHUNK]
        xtx += x.T @ x
        xty += x.T @ y
    beta = np.linalg.lstsq(xtx + 1e-9 * np.eye(k), xty, rcond=None)[0]
    # R² from the sums of squares, chunked again.
    sse = 0.0
    for i in range(0, len(d), CHUNK):
        x = design(d.iloc[i : i + CHUNK], towns, quarters)
        sse += float(((y_all[i : i + CHUNK] - x @ beta) ** 2).sum())
    r2 = 1 - sse / float(((y_all - y_all.mean()) ** 2).sum())
    tb = beta[5 : 5 + len(towns)]
    weights = counts[towns].to_numpy(float)
    centred = tb - np.average(tb, weights=weights)  # premium vs the deal-weighted average town
    premiums = sorted(zip(towns, centred, weights, strict=True), key=lambda t: -t[1])
    return {
        "n": len(d),
        "r2": r2,
        "log_area": beta[1],
        "room": beta[2],
        "per_decade": beta[3],
        "new": beta[4],
        "median_area": float(d["area_sqm"].median()),
        "premiums": premiums,
    }


def card(m: dict, newest: str) -> dict:
    pct = lambda b: 100 * (np.exp(b) - 1)  # noqa: E731
    a = m["median_area"]
    ten = pct(m["log_area"] * np.log((a + 10) / a))
    top = [
        {"town": t, "premium_pct": round(float(pct(p)), 1), "deals": int(n)}
        for t, p, n in m["premiums"][:10]
    ]
    return {
        "generated_at": datetime.now().date().isoformat(),
        "deals_through": newest,
        "n_deals": m["n"],
        "r2": round(m["r2"], 3),
        "coefficients": {
            "area_elasticity": round(float(m["log_area"]), 3),
            "extra_room_pct": round(float(pct(m["room"])), 1),
            "extra_10sqm_pct_at_median_area": round(float(ten), 1),
            "per_decade_older_pct": round(float(pct(m["per_decade"])), 1),
            "new_or_planned_pct": round(float(pct(m["new"])), 1),
        },
        "top_town_premiums": top,
        "plain_language": [
            f"One extra room: {pct(m['room']):+.1f}% on the price, same size, age, town and quarter.",
            f"10 m² more (from {a:.0f} m²): {ten:+.1f}% on the price.",
            f"Each decade older: {pct(m['per_decade']):+.1f}% on the price (up to 60 years).",
            f"Sold off plan or still under construction, compared with a just-finished building: {pct(m['new']):+.1f}%.",
            "Highest town premiums over the average town: "
            + ", ".join(f"{t['town']} {t['premium_pct']:+.0f}%" for t in top[:5])
            + ".",
        ],
        "note": (
            f"Least-squares fit of log price on {m['n']:,} sales with a known room count and "
            f"build year, {m.get('since', '')[:4] or '2000'} to {newest}; R² {m['r2']:.2f}. "
            "Declared prices; associations, not causes. Rebuild with `python build_hedonic.py`."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(HERE / "data" / "nadlan.sqlite"))
    ap.add_argument("--out", default=str(sb.HEDONIC_FILE))
    ap.add_argument("--since", default="1998-01-01", help="first deal date to fit (full archive)")
    args = ap.parse_args()
    since = date.fromisoformat(args.since)
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        newest = conn.execute("SELECT MAX(date) FROM deals").fetchone()[0]
        m = fit_history(conn, since)
        recent = fit_history(conn, date(2022, 1, 1)) if since < date(2022, 1, 1) else None
    finally:
        conn.close()
    result = card(m, newest)
    if recent is not None:
        result["r2_from_2022"] = round(float(recent["r2"]), 3)
        result["note"] += f" Same model on 2022 on only: R² {recent['r2']:.2f}."
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(result["plain_language"]))
    print(
        f"\nfull sample {since}..{newest}: R2 {m['r2']:.3f}  n={m['n']:,}  towns={m['towns']} quarters={m['quarters']}"
    )
    if recent is not None:
        print(f"2022 on: R2 {recent['r2']:.3f}  n={recent['n']:,}")


if __name__ == "__main__":
    main()
