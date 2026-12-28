#!/usr/bin/env python3
"""Build cbs_indices.json for Mapping Aliyah wave 2 (CBS indices slice).

Sources (all official CBS website files, CBS Open Licence v2.1):
  - Socio-economic index 2023, media release 418/2026 (21 Dec 2026):
    Table A1 (257 local authorities) + Table B (992 localities in regional
    councils). Town value = authority value for municipalities/local
    councils, own locality value inside regional councils.
  - Peripherality index 2020, publication 1917 / media release 420/2022
    (26 Dec 2022): Table 2 (1,213 localities).
  - Localities files (bycode) 2023 final / 2024 / 2025: end-of-year
    permanent-population estimates.

Join key everywhere: CBS locality code (string). No name joins.
Stdlib only (zipfile + XML for xlsx). Downloads are cached in .cache/;
pass --refresh to re-fetch. Polite: one request per file, 1s apart.
Shape guards refuse to write if coverage collapses.
"""
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, ".cache", "cbs-indices")
OUT = os.path.join(HERE, "..", "data", "extra", "cbs_indices.json")
UA = {"User-Agent": "ziondata-mapping-aliyah/1.0 (open-data research slice)"}

SOURCES = {
    "socio_t1.xlsx": "https://www.cbs.gov.il/he/mediarelease/doclib/2026/418/24_26_418t1.xlsx",
    "socio_t3.xlsx": "https://www.cbs.gov.il/he/mediarelease/doclib/2026/418/24_26_418t3.xlsx",
    "periph_table_02.xlsx": "https://www.cbs.gov.il/he/publications/doclib/2023/1917/table_02.xlsx",
    "bycode2023Sofi.xlsx": "https://www.cbs.gov.il/he/publications/DocLib/2019/ishuvim/bycode2023Sofi.xlsx",
    "bycode2024.xlsx": "https://www.cbs.gov.il/he/publications/DocLib/2019/ishuvim/bycode2024.xlsx",
    "bycode2025.xlsx": "https://www.cbs.gov.il/he/publications/DocLib/2019/ishuvim/bycode2025.xlsx",
}
# cache filenames used during research -> canonical names above
ALIASES = {"24_26_418t1.xlsx": "socio_t1.xlsx", "24_26_418t3.xlsx": "socio_t3.xlsx"}


def fetch(name, url, refresh=False):
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and not refresh:
        return path
    for old, new in ALIASES.items():
        if new == name and os.path.exists(os.path.join(CACHE, old)) and not refresh:
            return os.path.join(CACHE, old)
    os.makedirs(CACHE, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=90) as r:
        body = r.read()
    if body[:2] != b"PK":
        raise SystemExit(f"{url}: not an xlsx (starts {body[:20]!r}); refusing")
    with open(path, "wb") as f:
        f.write(body)
    print(f"fetched {name} ({len(body)} bytes)")
    time.sleep(1)
    return path


NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def col_index(ref):
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def read_xlsx(path):
    """First sheet as list of row lists (str/float/None). Stdlib only."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{{{NS['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", NS):
            idx = col_index(c.get("r"))
            t = c.get("t")
            v = c.find("m:v", NS)
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
            elif v is None:
                val = None
            elif t == "s":
                val = shared[int(v.text)]
            elif t == "str":
                val = v.text
            else:
                try:
                    val = float(v.text)
                except (TypeError, ValueError):
                    val = v.text
            cells[idx] = val
        if cells:
            rows.append([cells.get(i) for i in range(max(cells) + 1)])
        else:
            rows.append([])
    return rows


def num(v):
    return v if isinstance(v, (int, float)) else None


def code(v):
    v = num(v)
    return str(int(v)) if v is not None else None


def guard(label, n, lo, hi):
    if not (lo <= n <= hi):
        raise SystemExit(f"SHAPE GUARD: {label} = {n}, expected {lo}-{hi}; refusing to write")
    print(f"  {label}: {n}")


def main():
    refresh = "--refresh" in sys.argv
    paths = {name: fetch(name, url, refresh) for name, url in SOURCES.items()}
    towns = {}

    def town(k):
        return towns.setdefault(k, {})

    # --- Socio-economic 2023, Table A1: authorities -----------------------
    # cols: 0 status, 1 locality code (blank for regional councils),
    # 5 index value, 6 rank/257, 7 decile, 8 cluster
    rows = read_xlsx(paths["socio_t1.xlsx"])
    auth = [r for r in rows if len(r) > 8 and num(r[6]) is not None and num(r[5]) is not None]
    guard("socio authorities", len(auth), 240, 275)
    coded = [r for r in auth if code(r[1])]
    guard("socio authority towns (municipalities/local councils)", len(coded), 190, 220)
    for r in coded:
        t = town(code(r[1]))
        t.update(
            socio2023_value=round(r[5], 3),
            socio2023_cluster=int(r[8]),
            socio2023_decile=int(r[7]),
            socio2023_rank=int(r[6]),
            socio2023_rank_of=257,
            socio2023_basis="authority",
        )

    # --- Socio-economic 2023, Table B: localities in regional councils ----
    # cols: 6 locality code, 11 index value, 12 rank/992, 13 decile group,
    # 14 cluster
    rows = read_xlsx(paths["socio_t3.xlsx"])
    locs = [r for r in rows if len(r) > 14 and code(r[6]) and num(r[11]) is not None]
    guard("socio regional-council localities", len(locs), 950, 1030)
    for r in locs:
        k = code(r[6])
        if "socio2023_value" in towns.get(k, {}):
            raise SystemExit(f"duplicate socio code {k}")
        town(k).update(
            socio2023_value=round(r[11], 3),
            socio2023_cluster=int(r[14]),
            socio2023_decile=int(r[13]),
            socio2023_rank=int(r[12]),
            socio2023_rank_of=992,
            socio2023_basis="locality",
        )

    # --- Peripherality 2020, Table 2: all localities ----------------------
    # cols: 3 locality code, 8 distance km to Tel Aviv district boundary,
    # 13 index value, 14 rank/1213, 15 cluster
    rows = read_xlsx(paths["periph_table_02.xlsx"])
    per = [r for r in rows if len(r) > 15 and code(r[3]) and num(r[13]) is not None]
    guard("peripherality localities", len(per), 1150, 1280)
    for r in per:
        k = code(r[3])
        if "periph2020_value" in towns.get(k, {}):
            raise SystemExit(f"duplicate peripherality code {k}")
        town(k).update(
            periph2020_value=round(r[13], 3),
            periph2020_cluster=int(r[15]),
            periph2020_rank=int(r[14]),
            periph2020_rank_of=1213,
            periph2020_distance_tlv_km=round(r[8], 1) if num(r[8]) is not None else None,
        )

    # --- Population: localities files 2023 final / 2024 / 2025 ------------
    # cols: 1 locality code, 12 total population (end of year)
    pops = {}
    for year, fn in [(2023, "bycode2023Sofi.xlsx"), (2024, "bycode2024.xlsx"),
                     (2025, "bycode2025.xlsx")]:
        rows = read_xlsx(paths[fn])
        hdr = rows[0][12] if rows and len(rows[0]) > 12 else ""
        if str(year) not in str(hdr):
            raise SystemExit(f"{fn}: population header {hdr!r} does not mention {year}")
        d = {}
        for r in rows[1:]:
            if len(r) > 12 and code(r[1]) and num(r[12]) is not None:
                k = code(r[1])
                if k in d:
                    raise SystemExit(f"duplicate population code {k} in {fn}")
                d[k] = int(r[12])
        guard(f"population {year} towns", len(d), 1150, 1300)
        pops[year] = d
        for k, v in d.items():
            town(k)[f"pop_{year}"] = v
    for k, t in towns.items():
        # demographics.json pop_2023 is the provisional figure; the final
        # end-2023 estimate ships under its own name so neither overwrites.
        if "pop_2023" in t:
            t["pop_2023_final"] = t.pop("pop_2023")
        for a, b in [(2023, 2024), (2024, 2025)]:
            base = t.get("pop_2023_final") if a == 2023 else t.get(f"pop_{a}")
            if base and t.get(f"pop_{b}") is not None:
                t[f"pop_growth_{a}_{b}_pcnt"] = round(
                    (t[f"pop_{b}"] / base - 1) * 100, 2)

    # --- sanity: clusters/deciles in range, samples present ---------------
    for k, t in towns.items():
        for f in ("socio2023_cluster", "socio2023_decile", "periph2020_cluster"):
            if f in t and not (1 <= t[f] <= 10):
                raise SystemExit(f"{k}: {f}={t[f]} out of range")
    for sample in ("3000", "5000", "4100"):
        t = towns.get(sample, {})
        for f in ("socio2023_value", "periph2020_value", "pop_2024"):
            if f not in t:
                raise SystemExit(f"sample town {sample} missing {f}")
        print(f"  sample {sample}: {t}")

    counts = {
        f: sum(1 for t in towns.values() if f in t)
        for f in ("socio2023_value", "periph2020_value", "pop_2023_final", "pop_2024",
                  "pop_2025", "pop_growth_2023_2024_pcnt")
    }
    print("coverage:", counts, "towns total:", len(towns))

    meta = {
        "built": date.today().isoformat(),
        "join_key": "CBS locality code (string); site key cbs-<code>",
        "licence": (
            "CBS Open Licence v2.1 (website end-user licence, 3 Jan 2016): "
            "worldwide, royalty-free, perpetual, non-exclusive; copy, "
            "distribute, publish, broadcast, derivative works, commercial "
            "and non-commercial use permitted. Conditions: no knowing "
            "distortion/misleading presentation, no implied CBS/State "
            "endorsement, no privacy infringement, source acknowledgement "
            "as specified. Not CC BY and not data.gov.il other-open."
        ),
        "attribution": [
            "The Central Bureau of Statistics (CBS), Socio-Economic Index "
            "2023, media release 418/2026 Tables A1+B (accessed "
            f"{date.today().isoformat()}), available online: "
            "https://www.cbs.gov.il/he/mediarelease/doclib/2026/418/24_26_418t1.xlsx "
            "copied and distributed as is according to the CBS licence at "
            "https://www.cbs.gov.il/en/Pages/Enduser-license.aspx",
            "The Central Bureau of Statistics (CBS), Peripherality Index "
            "of Localities and Local Authorities 2020, publication 1917 "
            f"Table 2 (accessed {date.today().isoformat()}), available "
            "online: https://www.cbs.gov.il/he/publications/doclib/2023/1917/table_02.xlsx "
            "copied and distributed as is according to the CBS licence at "
            "https://www.cbs.gov.il/en/Pages/Enduser-license.aspx",
            "The Central Bureau of Statistics (CBS), Localities in Israel "
            "- localities files 2023 (final), 2024, 2025 (accessed "
            f"{date.today().isoformat()}), available online: "
            "https://www.cbs.gov.il/he/publications/Pages/2019/"
            "%D7%99%D7%99%D7%A9%D7%95%D7%91%D7%99%D7%9D-%D7%91%D7%99%D7%A9%D7%A8%D7%90%D7%9C.aspx "
            "copied and distributed as is according to the CBS licence at "
            "https://www.cbs.gov.il/en/Pages/Enduser-license.aspx",
        ],
        "sources": SOURCES,
        "coverage": counts,
        "fields": {
            "socio2023_value": "Socio-economic index 2023, standardised "
                "(authority mean 0, SD units); higher = higher socio-"
                "economic level of residents. 10 variables, new formula "
                "(capital income in, yeshiva study years in, 4 demographic/"
                "earner variables out) - NOT cleanly comparable with 2019/2021.",
            "socio2023_cluster": "1 (lowest) to 10 (highest), homogeneous "
                "unequal-size clusters. CBS drops clusters next edition.",
            "socio2023_decile": "1 to 10, equal-count decile (new in 2023). "
                "For regional-council localities: decile group by value.",
            "socio2023_rank": "Ascending rank (1 = lowest). Rank base "
                "differs by basis: authorities /257, regional-council "
                "localities /992 - do not compare ranks across bases; "
                "value/cluster/decile are comparable.",
            "socio2023_basis": "authority = municipality/local council "
                "value; locality = own value inside a regional council.",
            "periph2020_value": "Peripherality index 2020; lower = more "
                "peripheral, higher = more central. 2/3 potential "
                "accessibility + 1/3 proximity to Tel Aviv district border.",
            "periph2020_cluster": "1 (most peripheral) to 10 (most central).",
            "periph2020_rank": "Ascending rank of 1,213 localities "
                "(1 = most peripheral).",
            "periph2020_distance_tlv_km": "Distance to Tel Aviv district "
                "boundary, km (component input, as published).",
            "pop_2023_final": "End-2023 permanent population, FINAL estimate "
                "(bycode2023Sofi; supersedes the provisional file the "
                "site series used). Includes foreigners (from 2023).",
            "pop_2024": "End-2024 permanent population estimate "
                "(bycode2024; no provisional label). Includes foreigners.",
            "pop_2025": "End-2025 permanent population estimate "
                "(bycode2025; bonus beyond slice ask). Includes foreigners.",
            "pop_growth_2023_2024_pcnt": "Derived % change, final-2023 to "
                "2024. Small/war-displaced towns swing wildly - label.",
            "pop_growth_2024_2025_pcnt": "Derived % change 2024 to 2025.",
        },
        "warnings": [
            "Socio 2023 formula changed vs 2019 (site) and 2021: cluster "
            "moves are not pure change in residents' circumstances.",
            "Population from 2023 includes foreigners; pre-2023 site "
            "series does not - break in series between 2022 and 2023.",
            "Missing town = CBS does not publish it (socio: <120 residents "
            "or missing variables; population: sub-locality/no-status "
            "rows carry no population). Never zero, never guessed.",
        ],
    }
    payload = {"meta": meta, "towns": dict(sorted(towns.items(), key=lambda kv: int(kv[0])))}
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode()) > 1_000_000:
        raise SystemExit(f"JSON {len(text.encode())} bytes > 1MB guard")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {OUT} ({len(text.encode())} bytes, {len(towns)} towns)")


if __name__ == "__main__":
    main()
