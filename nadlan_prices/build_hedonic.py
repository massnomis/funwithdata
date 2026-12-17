"""Offline hedonic price model for the Sales breakdown tab. Writes sources/hedonic.json.

    python build_hedonic.py                    # reads data/nadlan.sqlite
    python build_hedonic.py --db some.sqlite

Model, by least squares on the cleaned deals (sales_breakdown.prepare; known rooms and build year):

    log(price) = a + b1*log(area) + b2*rooms + b3*age/10 + b4*new_or_planned + town + quarter

``age`` is the deal year minus the build year, from 0 to 60. Town and quarter are fixed effects (towns
with at least MIN_TOWN_DEALS deals; the rest share one baseline). The numbers are associations on
declared prices, not causal effects. Normal equations are built in chunks so memory stays small.
No Streamlit here.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import date, datetime
from pathlib import Path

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
            f"build year, up to {newest}; R² {m['r2']:.2f}. Declared prices; associations, not "
            "causes. Rebuild with `python build_hedonic.py`."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(HERE / "data" / "nadlan.sqlite"))
    ap.add_argument("--out", default=str(sb.HEDONIC_FILE))
    args = ap.parse_args()
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        d = sb.load_prepared(conn, date(2022, 1, 1))
    finally:
        conn.close()
    result = card(fit(d), d["date"].max().date().isoformat())
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(result["plain_language"]), f"\nR2 {result['r2']}  n={result['n_deals']:,}")


if __name__ == "__main__":
    main()
