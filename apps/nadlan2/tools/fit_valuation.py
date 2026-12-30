"""Superseded: do not refit the valuation model from here.

The published coefficients in shared/valuation.json are the expanded
all-towns fit (125,174 Tax Authority deals, 78 towns with their own
effect plus district fallback), produced by the legal data pipeline
outside this repo (tlv-real-estate-pilot/legal_pipeline/pipeline.py,
which reads Tax Authority comps for all 982 towns plus CBS indices).

The previous version of this script fitted only the towns listed in
shared/valuation.json with no district fallback and no year trend;
running it would silently replace the expanded model with a narrower
one. It now refuses. To refit: run the legal pipeline, then regenerate
shared/valuation.json and its byte-identical copies
(apps/nadlan2/data/, apps/nadlan_prices/sources/, ios/Nadlan/Data/)
and update the pinned examples in the valuation tests.
"""

raise SystemExit(
    "fit_valuation.py is superseded by the legal data pipeline; "
    "see this file's docstring. Nothing was written."
)
