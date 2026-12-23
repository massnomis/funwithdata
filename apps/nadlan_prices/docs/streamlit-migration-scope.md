# Moving the nadlan site away from Streamlit: scope

Status: scoping only. Nothing here is built. Effort figures are estimates for planning, not commitments.

## What exists today (measured in this repo)

| Part | Lines | Notes |
| --- | --- | --- |
| `app.py` | 1,637 | Main page: Map, Rankings, Place explorer, Compare, Extra room cost, Urban renewal, Lotteries, Resale deals, Long-run history, Neighbourhoods, Sales breakdown, Pro, Land tenders, CBS index, Look up a property, About |
| `pro.py` | 1,665 | Pro: valuation, indices, investment, risk, watchlist, data quality |
| `sales_breakdown.py`, `longrun.py`, `tenders.py`, `hoods.py` | 1,791 | Tab UIs for the rest |
| Streamlit calls in UI | about 470 | `st.caption` 86, `st.markdown` 57, `st.columns` 43, `st.dataframe` 31, `st.session_state` 32, `st.cache_data` 26, `st.altair_chart` 14, `st.pydeck_chart` 10 |
| Non-UI logic | about 7,000 | `pipeline/`, `geo.py`, `deals.py`, `present.py`, `proximity.py`, `lookup.py`, `deal_mix.py`, `hoods_deals.py`, the Pro maths |

The Pro maths and the pipeline do not depend on Streamlit and have about 180 tests. They carry over almost unchanged.

## What Streamlit gives us, and what it costs

Gives: fast delivery, Python end to end, built-in widgets, map click selection through `st.pydeck_chart(on_select=...)`.

Costs seen in this work:
- **Every click reruns the script.** Caching (`st.cache_data`) softens it, but map selection is awkward: the selection has to be read back and copied into widget state before the widget is drawn, which is why the Pro picker has a "apply the click once" guard.
- **Layout control is limited.** Tabs cannot be nested cleanly, so the site has up to four levels of tabs. Mobile is the Streamlit sidebar drawer, with unnamed toggle buttons.
- **Shareable state is thin.** Only a few values live in the URL (`st.query_params` in 3 places). Tab, filters and selected neighbourhood are not all shareable.
- **Look and feel.** Restyling beyond theme tokens needs CSS injection, and Hebrew right-to-left mixed with English is hard to get right.
- **Deployment.** Each Streamlit process holds the full dataset in memory and serialises every chart on each rerun.

## Options

**A. Stay on Streamlit and tighten it.** Restructure tabs, fix the audit items, keep the current pipeline. Lowest cost. Does not fix the navigation or mobile problems in full.

**B. Python API plus a web frontend (recommended).** Keep the Python modules and add a small JSON API (FastAPI) that calls them, with precomputed per-town data where the work is heavy. Build the UI as a static web app (React or Svelte with a map library such as MapLibre GL, and a charting library such as Vega-Lite or ECharts). Clicks and URLs become ordinary web state.

**C. Fully static.** Precompute every view and comparables table to JSON per town, host on a static CDN. Cheapest to run. The valuation tool could run in the browser on per-town files. Limits: the national archive is about 3.2 million deals, so per-town files are needed, and anything that needs the live parcel layers (the risk screen) still needs a server.

## Recommended path (B), in stages

1. **Export layer (about 1 week).** Write `export_views.py` that writes per-town JSON for the Pro valuation inputs (comparables by neighbourhood, deal mix, neighbourhood outlines). Reuse `deal_mix`, `hoods_deals`, and `pro` maths unchanged.
2. **API (about 1 week).** FastAPI endpoints over the export layer and the existing pipeline outputs, with the current tests run against the API.
3. **Frontend shell and map (about 2 weeks).** Layout, tab groups, map with outlines and click selection, URL state, Hebrew/English text handling.
4. **Pro first (about 2 weeks).** Valuation with neighbourhood map and deal-mix panel, then indices and risk.
5. **Remaining tabs (about 3–4 weeks).** Rankings, place explorer, compare, sales breakdown, long-run history, tenders, lookup, about.
6. **Cut-over.** Run both versions on separate hostnames, compare outputs for the same inputs, then switch `nadlan.ziondata.link` over.

**Estimate:** roughly 9–11 weeks for one engineer, or about 6 weeks for two in parallel. Confidence is moderate: the estimate assumes the data export is straightforward, which is not yet proven.

## Risks

- **Parity.** Every Streamlit tab needs an equivalent. Mitigation: side-by-side comparison of outputs on fixed inputs.
- **Data volume in the browser.** Option C depends on per-town payload sizes. Not measured yet.
- **Hebrew layout.** Needs a tested bidi approach before the design is locked.
- **Operational change.** A second process type (API plus static build) replaces the single Streamlit process, so the Docker and tunnel config change.

## Decision needed

Pick A (stay and tighten) or B (rebuild the UI over the same Python). Option C can follow B if the payload sizes allow it.
