#!/usr/bin/env python3
"""Build voting_early.json: Knesset 16 (2003) + 18 (2009) by locality.

Extends wave-1 voting.json (2013-2022) backwards in the identical shape:
towns[code].knesset[year] = {eligible, voters, valid, turnout_pcnt,
top:[{letters, share_pcnt}]}, party names once in meta.parties.

Source: Central Elections Committee (CEC) via data.gov.il dataset
`votes-knesset` (26f9fa06-fcd7-4173-8df5-65797b63e857), licence
`other-open` (data.gov.il terms, NOT CC BY). Unlike 2013-2022 there is
NO locality file for K16-K18 on data.gov.il, only polling-station
(קלפיות) files. K16 and K18 polling-station files carry סמל ישוב
(locality code = CBS code) and eligible voters per station, so summing
stations by code reproduces the locality semantics exactly:
eligible = locality register, voters = regular stations in the
locality, double-envelope votes are the code-0 pseudo-rows and are not
assigned to a town. File sums reconcile to the official national
totals (see EXPECTED guards).

K17 (2006) is deliberately NOT included: its polling-station file has
no locality code and no eligible-voter column (name + address only),
so neither a code join nor turnout is possible from the official
machine-readable source. See REPORT.md for the quantified name-match
analysis and the blocker.

Party names: ballot letters mapped from the CEC official list
publications (K16: Reshumot Yalkut Pirsumim 5148 list reproduced on
the CEC K17 archive mandates page; K18: CEC notice approving list
names/letters, gov.il elections-knesset-18 NoticeId=85, plus Balad and
Ra'am-Ta'al reinstated after disqualification). Short common names,
leader suffixes dropped, matching wave 1. English = standard
Knesset/IDI translation; Hebrew is authoritative. No bloc mapping
(wave 1 has none); defunct parties (Shinui, Kadima, Am Echad, Gil...)
keep their published names.

Usage: python3 build_voting_early.py [--offline]  (cache/ holds JSON)
Refuses to write if a source collapses or totals drift (shape guards).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "voting-early"
OUT = HERE.parent / "data" / "extra" / "voting_early.json"
UA = {"User-Agent": "ziondata-mapping-aliyah-voting-early/1.0 (research build)"}
CBS_RESOURCE = "d47a54ff-87f0-44b3-b33a-f284c0c38e5a"  # CBS localities 2023

# year -> (knesset, election date, resource id, eligible field,
#          expected: rows, localities excl pseudo, eligible excl pseudo,
#          voters total, valid total, double-envelope voters/valid)
ELECTIONS = {
    "2003": (16, "2003-01-28", "498b48e9-5af6-474d-b7a4-5ac1e21d3a08",
             "בוחרים", (7886, 1171, 4720075, 3200773, 3148364, 158296, 155933)),
    "2009": (18, "2009-02-10", "840edb33-90ac-4176-8ad9-4cdcb8e5caa5",
             "בז''ב", (9264, 1156, 5278985, 3416587, 3373490, 186919, 184391)),
}

PARTIES: dict[int, dict[str, tuple[str, str]]] = {
    16: {
        "אמת": ("Labor–Meimad", "העבודה–מימד"),
        "ב": ("National Religious Party (Mafdal)", 'המפד"ל'),
        "ג": ("United Torah Judaism", "יהדות התורה"),
        "ד": ("Balad", 'בל"ד'),
        "ו": ("Hadash–Ta'al", 'חד"ש–תע"ל'),
        "ז": ("Za'am – Social Justice", "זעם צדק חברתי"),
        "זך": ("Moreshet Avot", "מורשת אבות"),
        "זנ": ("Ahavat Yisrael", "אהבת ישראל"),
        "ט": ("Men's Rights in the Family (Ra'ash)",
              'מפלגת זכויות הגבר במשפחה – רע"ש'),
        "יש": ("Shinui", "שינוי"),
        "כן": ("Yisrael BaAliyah", "ישראל בעליה"),
        "ל": ("National Union–Yisrael Beytenu", "האיחוד הלאומי–ישראל ביתנו"),
        "ם": ("Am Echad", "עם אחד"),
        "מחל": ("Likud", "הליכוד"),
        "מרצ": ("Meretz", "מרצ"),
        "נ": ("Another Israel", "ישראל אחרת"),
        "נץ": ("Herut", "חרות"),
        "עם": ("United Arab List", "הרשימה הערבית המאוחדת"),
        "ף": ("Leader", "לידר"),
        "פה": ("Centre Party", "המרכז"),
        "צ": ("Tzomet", "צומת"),
        "צף": ("Progressive National Alliance", "הברית הלאומית המתקדמת"),
        "ק": ("Da'am Workers Party", 'דע"ם'),
        "קך": ("Citizen and State", "אזרח ומדינה"),
        "קנ": ("Ale Yarok", "עלה ירוק"),
        "קץ": ("L.H.B.H.", "ל.ה.ב.ה"),
        "רק": ("Greens", "הירוקים"),
        "שס": ("Shas", 'ש"ס'),
    },
    18: {
        "אמת": ("Labor", "העבודה"),
        "אר": ("Or", "אור"),
        "ב": ("Jewish Home", "הבית היהודי"),
        "ג": ("United Torah Judaism", "יהדות התורה"),
        "ד": ("Balad", 'בל"ד'),
        "ה": ("Green Movement–Meimad", "התנועה הירוקה–מימד"),
        "ו": ("Hadash", 'חד"ש'),
        "זך": ("Gil – Pensioners of Israel", "גיל – גמלאי ישראל לכנסת"),
        "חי": ("Strong Israel", "ישראל חזקה"),
        "ט": ("National Union", "האיחוד הלאומי"),
        "ים": ("The Israelis", "הישראלים"),
        "ינ": ("Lev", "לב"),
        "יק": ("Holocaust Survivors with Ale Yarok Graduates",
               "ניצולי השואה עם בוגרי עלה ירוק"),
        "כן": ("Kadima", "קדימה"),
        "ל": ("Yisrael Beytenu", "ישראל ביתנו"),
        "מחל": ("Likud", "הליכוד"),
        "מרצ": ("New Movement–Meretz", "התנועה החדשה–מרצ"),
        "נ": ("Renewed Israel", "ישראל המתחדשת"),
        "נפ": ("Responsibility", "אחריות"),
        "נץ": ("Lazuz", "לזוז"),
        "נר": ("United Social Fighters", "לוחמי חברה מאוחדים"),
        "עם": ("Ra'am–Ta'al", 'רע"מ–תע"ל'),
        "פ": ("Power to Influence", "כח להשפיע"),
        "פח": ("Education Revolution", "מהפך בחינוך"),
        "פי": ("Brit Olam", "ברית עולם"),
        "פק": ("Men's Rights in the Family (Ra'ash)",
               'מפלגת זכויות הגבר במשפחה – רע"ש'),
        "ץ": ("Tzomet", "צומת"),
        "צי": ("Tzabar – Young Israel Party", "צבר – מפלגת הצעירים של ישראל"),
        "ק": ("Da'am Workers Party", "דעם"),
        "קנ": ("Ale Yarok", "עלה ירוק"),
        "קפ": ("Power of Money", "כוח הכסף"),
        "קץ": ("Leader", "לידר"),
        "רק": ("Greens", "הירוקים"),
        "שס": ("Shas", 'ש"ס'),
    },
}

NON_PARTY_FIELDS = {"_id", "סמל ישוב", "שם ישוב", "סמל קלפי",
                    "בוחרים", "בז''ב", "מצביעים", "פסולים", "כשרים",
                    "ת. עדכון"}


def num(value) -> int:
    try:
        return int(float(str(value).replace(",", "")))
    except (TypeError, ValueError):
        return 0


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def datastore_all(resource_id: str, cache_name: str, offline: bool) -> dict:
    path = CACHE / cache_name
    if offline or path.exists():
        if not path.exists():
            sys.exit(f"offline and no cache: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    records, fields, offset = [], [], 0
    while True:
        url = "https://data.gov.il/api/3/action/datastore_search?" + urllib.parse.urlencode(
            {"resource_id": resource_id, "limit": 5000, "offset": offset})
        result = fetch_json(url)["result"]
        fields = [f["id"] for f in result["fields"]]
        records += result["records"]
        if len(records) >= result["total"] or not result["records"]:
            break
        offset += len(result["records"])
    data = {"fields": fields, "records": records, "total": len(records)}
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def cbs_universe(offline: bool) -> dict[str, dict]:
    path = CACHE / "cbs_localities_2023.json"
    if offline or path.exists():
        if not path.exists():
            sys.exit(f"offline and no cache: {path}")
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        sql = ('SELECT "סמל יישוב" AS code, "שם יישוב" AS name_he, '
               '"שם יישוב באנגלית" AS name_en, '
               '"סך הכל אוכלוסייה 2023 - ארעי" AS pop2023 '
               f'FROM "{CBS_RESOURCE}"')
        url = "https://data.gov.il/api/3/action/datastore_search_sql?" + \
            urllib.parse.urlencode({"sql": sql})
        rows = fetch_json(url)["result"]["records"]
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    if not 1400 <= len(rows) <= 1600:
        sys.exit(f"CBS universe collapsed: {len(rows)} rows")
    return {str(r["code"]): r for r in rows}


def build(offline: bool) -> dict:
    cbs = cbs_universe(offline)
    cbs_pop_total = sum(r["pop2023"] or 0 for r in cbs.values())
    towns: dict[str, dict] = {}
    elections_meta = {}

    for year, (knesset, day, resource_id, elig_field, expected) in ELECTIONS.items():
        data = datastore_all(resource_id, f"votes_k{knesset}_kalpi.json", offline)
        records, fields = data["records"], data["fields"]
        party_fields = [f for f in fields if f not in NON_PARTY_FIELDS]

        # Aggregate polling stations -> locality code.
        agg: dict[str, dict] = {}
        for r in records:
            code = str(num(r.get("סמל ישוב")))
            a = agg.setdefault(code, {"name_he": r.get("שם ישוב"),
                                      "eligible": 0, "voters": 0,
                                      "valid": 0, "invalid": 0,
                                      "stations": 0,
                                      "party": {f: 0 for f in party_fields}})
            a["eligible"] += num(r.get(elig_field))
            a["voters"] += num(r.get("מצביעים"))
            a["valid"] += num(r.get("כשרים"))
            a["invalid"] += num(r.get("פסולים"))
            a["stations"] += 1
            for f in party_fields:
                a["party"][f] += num(r.get(f))

        pseudo = agg.pop("0", {"eligible": 0, "voters": 0, "valid": 0,
                                "stations": 0})
        # --- shape guards vs official totals ---
        got = (len(records), len(agg),
               sum(a["eligible"] for a in agg.values()),
               sum(a["voters"] for a in agg.values()) + pseudo["voters"],
               sum(a["valid"] for a in agg.values()) + pseudo["valid"],
               pseudo["voters"], pseudo["valid"])
        if got != expected:
            sys.exit(f"{year}: totals {got} != expected {expected}")
        party_sum = sum(sum(a["party"].values()) for a in agg.values()) + \
            sum(num(r.get(f)) for r in records
                if str(num(r.get("סמל ישוב"))) == "0" for f in party_fields)
        if party_sum != expected[4]:
            sys.exit(f"{year}: party votes {party_sum} != valid {expected[4]}")
        unmapped = [f for f in party_fields if f not in PARTIES[knesset]
                    and sum(num(r.get(f)) for r in records) > 0]
        if unmapped:
            sys.exit(f"{year}: unmapped ballot letters with votes: {unmapped}")

        matched = {c: a for c, a in agg.items() if c in cbs}
        unmatched = {c: a for c, a in agg.items() if c not in cbs}
        covered_pop = sum(cbs[c]["pop2023"] or 0 for c in matched)
        if covered_pop / cbs_pop_total < 0.90:
            sys.exit(f"{year}: population coverage below 90%")

        elections_meta[year] = {
            "knesset": knesset, "date": day, "resource_id": resource_id,
            "source_granularity": "polling stations aggregated by "
                                  "סמל ישוב (no locality file exists)",
            "polling_station_rows": len(records),
            "locality_rows": len(agg),
            "matched_cbs_localities": len(matched),
            "unmatched": [{"code": c, "name_he": a["name_he"],
                           "eligible": a["eligible"]}
                          for c, a in sorted(unmatched.items(),
                                             key=lambda kv: int(kv[0]))],
            "cbs_localities_total": len(cbs),
            "cbs_population_2023_covered_pcnt":
                round(100 * covered_pop / cbs_pop_total, 2),
            "eligible_total": expected[2],
            "voters_total": expected[3], "valid_total": expected[4],
            "double_envelope_voters": pseudo["voters"],
            "double_envelope_valid": pseudo["valid"],
            "double_envelope_stations": pseudo["stations"],
        }

        for code, a in matched.items():
            ranked = sorted(a["party"].items(),
                            key=lambda kv: kv[1], reverse=True)
            top = []
            for letters, votes in ranked[:6]:
                if votes <= 0 or a["valid"] <= 0:
                    break
                top.append({"letters": letters,
                            "share_pcnt": round(100 * votes / a["valid"], 1)})
            entry = {
                "eligible": a["eligible"], "voters": a["voters"],
                "valid": a["valid"],
                "turnout_pcnt": round(100 * a["voters"] / a["eligible"], 1)
                                if a["eligible"] else None,
                "top": top,
            }
            towns.setdefault(code, {"knesset": {}})["knesset"][year] = entry

    if not 1100 <= len(towns) <= 1300:
        sys.exit(f"towns count {len(towns)} outside 1100-1300")

    return {
        "meta": {
            "title": "Knesset election results by locality, 2003 + 2009 "
                     "(Knessets 16 and 18)",
            "generated": date.today().isoformat(),
            "source": {
                "publisher": "Central Elections Committee for the Knesset "
                             "(ועדת הבחירות המרכזית לכנסת)",
                "dataset": "votes-knesset",
                "dataset_id": "26f9fa06-fcd7-4173-8df5-65797b63e857",
                "dataset_url": "https://data.gov.il/dataset/votes-knesset",
                "licence_id": "other-open",
                "licence_note": "data.gov.il 'Other (Open)' terms — NOT CC BY. "
                                "Credit the Central Elections Committee / "
                                "data.gov.il; do not relabel the licence.",
                "fetched_via": "data.gov.il CKAN datastore API",
                "granularity_note": "No locality file exists for K16-K18; "
                    "K16/K18 polling-station files carry locality code + "
                    "eligible per station and were summed by code. Sums "
                    "reconcile exactly to official national eligible/"
                    "voters/valid totals.",
                "party_names_source": "CEC official list publications: K16 "
                    "Reshumot Yalkut Pirsumim 5148 (list reproduced at "
                    "gov.il/apps/elections/elections-knesset-17/heb/about/"
                    "MandatesSystem.html); K18 CEC approved-names notice "
                    "(gov.il/apps/elections/elections-knesset-18/heb/cec/"
                    "NoticeList1905.html?NoticeId=85) plus Balad and "
                    "Ra'am-Ta'al. Short common names, leader suffixes "
                    "dropped; English = standard Knesset/IDI translation, "
                    "Hebrew authoritative. No bloc mapping (wave 1 has "
                    "none); defunct parties keep published names.",
                "cbs_universe": "CBS localities file 2023, resource "
                                f"{CBS_RESOURCE} (code/name/population only, "
                                "for coverage statistics)",
            },
            "join_key": "CEC סמל ישוב = CBS locality code; towns keyed by "
                        "CBS code as a string, matching cbs-<code> on the "
                        "map. No name matching.",
            "turnout_definition": "voters at regular polling stations in "
                "the locality / eligible voters registered in the "
                "locality. Double-envelope votes are not assigned to a "
                "locality in the source (code-0 pseudo-rows, counted in "
                "elections.*.double_envelope_*), so locality turnout is "
                "below true resident turnout. Party shares are of valid "
                "votes cast at the locality's regular polling stations. "
                "Identical semantics to wave-1 voting.json.",
            "knesset17_2006_status": "NOT included. The K17 (2006) "
                "polling-station file (resource "
                "70f8bc93-8d98-4c20-ad7c-768af713f1c5) has no locality "
                "code and no eligible-voter column, so no code join and "
                "no turnout are possible from the official "
                "machine-readable source. See REPORT.md.",
            "elections": elections_meta,
            "schema_note": "towns[code].knesset[year] = {eligible, voters, "
                "valid, turnout_pcnt, top:[{letters, share_pcnt}]}; party "
                "names in meta.parties[year][letters] = {party_en, "
                "party_he}. Identical to wave-1 voting.json; merge by "
                "adding years 2003/2009 and meta.parties entries.",
            "parties": {
                year: {letters: {"party_en": en, "party_he": he}
                       for letters, (en, he) in PARTIES[k].items()}
                for year, (k, *_rest) in ELECTIONS.items()
            },
            "towns": len(towns),
        },
        "towns": dict(sorted(towns.items(), key=lambda kv: int(kv[0]))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use cache/ only")
    args = ap.parse_args()
    data = build(args.offline)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > 1_500_000:
        sys.exit(f"voting_early.json would exceed 1.5MB: {len(text)} bytes")
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text.encode('utf-8')):,} bytes, "
          f"{data['meta']['towns']} towns)")
    for year, m in data["meta"]["elections"].items():
        print(year, "matched", m["matched_cbs_localities"], "/",
              m["cbs_localities_total"], "CBS localities,",
              m["cbs_population_2023_covered_pcnt"], "% of 2023 population,",
              "unmatched", len(m["unmatched"]))


if __name__ == "__main__":
    main()
