# Browser tests

These open the running sites in Chromium, at desktop and phone width, and use them the way a visitor
would. A test fails on an error box, a traceback, a blank page, a JavaScript error, sideways scrolling
on a phone, a same-site link that does not answer, or a missing share title or description.

The root `pytest` skips this folder, because it needs the sites to be running.

## Set up (from the repository root)

```bash
python3 -m venv .venv-ui
.venv-ui/bin/pip install -r ui_tests/requirements.txt
PLAYWRIGHT_BROWSERS_PATH=.venv-ui/browsers .venv-ui/bin/playwright install chromium
```

## Run

```bash
cd ui_tests
../.venv-ui/bin/python -m pytest .               # every site
../.venv-ui/bin/python -m pytest test_hub.py     # one site
```

Each site is read from `127.0.0.1` on its port in `HANDOFF.md`. To test another address, set
`HUB_URL`, `BUS_URL`, `SUPERMARKETS_URL`, `ALIYAH_URL`, `PLANES_URL`, `NADLAN_URL`, `NADLAN2_URL`
or `FLIGHTS_URL`. A site that is down fails its tests, except Nadlan 2, which is skipped.

A failing test saves a screenshot in `ui_tests/artifacts/` (not in git).
