#!/usr/bin/env python3
"""Build municipal-election slice from official Reshumot (Yalkut ha-Pirsumim)
result notices for the 2024 local-election cycle
(27 Feb 2024; runoffs 10 Mar 2024; south 19 Nov 2024; north 18 Feb 2025).

No machine-readable official results dataset exists (checked data.gov.il CKAN
2026-12-28: only polling-station/manager lists; votes-knesset is Knesset-only).
The statutory final results are the per-authority notices in Reshumot.
PDFs are fetched by issue number from a public mirror of the gazette
(olaw.org.il/yalkut/yalkut-<issue>.pdf); the same issues are searchable in the
official gazette at gov.il/he/departments/dynamiccollectors/gazette-official.
Facts/numbers are not copyrightable (Copyright Law 2007 s.5(4)); attribution
to Reshumot / Ministry of Interior election managers is kept in meta.

Join: notice authority name -> data.gov.il `municipal-authorities` list
(other-open; LocalAuthorityCode = CBS locality code for cities/local
councils, 55xx code for regional councils) after deterministic spelling
canonicalisation only. Unmatched/ambiguous names are excluded and counted.
Town coverage comes from the already-integrated economy slice's
authority->towns mapping (repo data/extra/economy.json), cross-checked by code.

Requires: pdftotext (poppler) on PATH. Usage:
  python3 tools/build_municipal.py [--src DIR] [--repo DIR] [--out PATH]
Defaults: src tools/.cache/municipal-src, repo apps/mapping_aliyah,
out data/extra/municipal.json (atomic write); validation.log in src dir.
Downloads missing gazette issues in ISSUE_RANGES into src/ (keeps only issues
containing election-result notices), parses, validates, writes JSON + log.
"""
from __future__ import annotations
import argparse, datetime, json, os, pathlib, re, subprocess, sys, urllib.parse, urllib.request
from collections import Counter, defaultdict

ISSUE_RANGES = [(12160, 13951)]  # Feb 2024-May 2025 gazette: main cycle, corrections, Nov 2024 south, Feb 2025 north, late notices
MIRROR = "https://olaw.org.il/yalkut/yalkut-{n}.pdf"
BIDI = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"), None)
HE_MONTHS = {"בינואר":1,"בפברואר":2,"במרס":3,"במרץ":3,"באפריל":4,"במאי":5,"ביוני":6,
             "ביולי":7,"באוגוסט":8,"בספטמבר":9,"באוקטובר":10,"בנובמבר":11,"בדצמבר":12}

def clean(s: str) -> str:
    return s.translate(BIDI).replace("\x08", " ").strip()

def clean_person(name: str) -> str:
    """Strip other-column / signature-date fragments from a parsed name."""
    n = re.split(r"\s{3,}", name.strip())[0]
    n = re.sub(r"טור [א-ד]'?", " ", n)
    n = re.sub(r"\s+התש[א-ת]\"?[א-ת].*$", "", n)
    n = re.sub(r"\s+[א-ת]{1,3}[\"']?\s+ב(?:אדר|שבט|ניסן|אייר|סיוון|תמוז|אב|אלול|"
               r"תשרי|חשוון|כסלו|טבת).*$", "", n)
    # signature-date fragment glued to the winner line, e.g.
    # 'יחיאל זוהר כ"ג באדר א\'' and signature underscores/colons
    n = re.sub(r"\s+\S{1,4}\s+ב(?:אדר|שבט|ניסן|אייר|סיוון|תמוז|אב|אלול|"
               r"תשרי|חשוון|כסלו|טבת)(?:\s+\S{1,3})?$", "", n)
    n = re.sub(r"\s+", " ", n).strip(" .,-_:")
    return n

def canon(name: str) -> str:
    """Deterministic spelling canonicalisation for authority-name join."""
    n = clean(name).strip(" .,-")
    n = re.sub(r"^(לעיריית|עיריית|מועצה מקומית|מועצה אזורית)\s+", "", n)
    n = n.replace("–", "-").replace("—", "-").replace('"', "").replace("״", "")
    n = re.sub(r"\s*-\s*", "-", n)
    n = re.sub(r"\s+", " ", n)
    ALIASES = {"גוש חלב": "ג'ש (גוש חלב)", "כוכב יאיר צור יגאל": "כוכב יאיר",
               "כוכב יאיר-צור יגאל": "כוכב יאיר", "רמת הנגב": "רמת נגב",
               "אלבטוף": "אל-בטוף", "בכפר כנא": "כפר כנא",
               "פקיעין (בוקעייה)": "פקיעין (בוקייעה)", "יוקנעם עילית": "יקנעם עילית",
               "בני עייש": 'בני עי"ש', "דיר אל אסד": "דיר אל-אסד", "קלנסואה": "קלנסווה", "בכאבול": "כאבול"}
    if n in ALIASES: n = ALIASES[n]
    for a, b in [("קרית", "קריית"), ("קרית-", "קריית-"), ("בוסתאן", "בוסתן"),
                 ("אל-מרג'", "אל-מרג'"), ("טבאש חגאגרה", "טבאש-חג'אג'רה"),
                 ("כעביה טבאש", "כעביה-טבאש"), ("מעלות תרשיחא", "מעלות-תרשיחא"),
                 ("מודיעין מכבים רעות", "מודיעין-מכבים-רעות"),
                 ("תל אביב יפו", "תל אביב-יפו"), ("בנימינה גבעת עדה", "בנימינה-גבעת עדה"),
                 ("יהוד מונוסון", "יהוד-מונוסון"), ("פרדס חנה כרכור", "פרדס חנה-כרכור"),
                 ("ג'סר א-זרקא", "ג'סר א-זרקא"), ("דאלית אל-כרמל", "דלית אל-כרמל"),
                 ("ערערה בנגב", "ערערה-בנגב"), ("שגב שלום", "שגב-שלום")]:
        n = n.replace(a, b)
    n = n.replace("׳", "'").replace("יי", "י").replace("דייר", "דיר").replace("ג'וליס", "ג'ולס")
    return re.sub(r"[\s\-'\"׳()]", "", n)  # punctuation-insensitive join key

def num(s): return int(s.replace(",", "").replace(".", ""))

def fetch_issues(src: pathlib.Path, log):
    # scan.json caches which issues in ISSUE_RANGES contain election notices,
    # so rebuilds do not re-download ~1,790 unrelated gazette issues.
    manifest = src / "scan.json"
    if manifest.exists():
        wanted = [row[0] for row in json.loads(manifest.read_text())]
        ranges = [(n, n + 1) for n in wanted]
    else:
        ranges = ISSUE_RANGES
    kept = []
    for a, b in ranges:
        for n in range(a, b):
            p = src / f"yalkut-{n}.pdf"
            if not p.exists():
                try:
                    req = urllib.request.Request(MIRROR.format(n=n),
                        headers={"User-Agent": "mapping-aliyah research (ziondata)"})
                    data = urllib.request.urlopen(req, timeout=30).read()
                except Exception as e:
                    log.append(f"issue {n}: download failed {e}"); continue
                if not data.startswith(b"%PDF"):
                    continue
                p.write_bytes(data)
            txt = pdf_text(p)
            if "הודעה בדבר תוצאות הבחירות" in txt:
                kept.append((n, p, txt))
            else:
                p.unlink()
    return kept

def pdf_text(p: pathlib.Path) -> str:
    out = subprocess.run(["pdftotext", "-layout", str(p), "-"],
                         capture_output=True, text=True, check=True).stdout
    return "\n".join(clean(l) for l in out.splitlines())

HEADING = re.compile(
    r"^\s*הודעה (?:בדבר|על) תוצאות הבחירות (לראש הרשות המקומית|למועצת הרשות המקומית|"
    r"לראשות המועצה האזורית)\s+(.+)$")

WRAPPED = re.compile(
    r"^\s*הודעה (בדבר|על) תוצאות הבחירות (לראש הרשות|למועצת הרשות)"
    r"(?:\s{3,}.*)?$")
DOTS = re.compile(r"\.\s*\.\s*\.|\.\.\.\.")

def split_notices(issue, txt):
    lines = txt.splitlines()
    starts = []  # (line_idx, kind_phrase, raw_name, is_al_form)
    for i, l in enumerate(lines):
        if "תיקוני" in l or DOTS.search(l):
            continue  # table-of-contents entry (dot leaders), not a notice
        near_dots = any(DOTS.search(x) for x in lines[i+1:i+4])
        m = HEADING.search(l)
        if m and not near_dots:
            starts.append((i, m.group(1), m.group(2).strip(),
                           "על" in l.split("תוצאות")[0]))
            continue
        mw = WRAPPED.match(l)
        if mw and not near_dots and i + 1 < len(lines):
            # heading wrapped: "...לראש הרשות" / "המקומית <name>" (two-column
            # layout may put the other column on the same lines)
            for seg in re.split(r"\s{3,}", lines[i+1]):
                mm = re.search(r"המקומית\s+(.+)$", seg.strip())
                if mm:
                    starts.append((i, mw.group(2) + " המקומית",
                                   mm.group(1).strip(), mw.group(1) == "על"))
                    break
    # "הודעה על תוצאות..." also appears in the body intro of most notices;
    # keep it as a heading only when no "הודעה בדבר..." heading for the same
    # kind+authority exists in this issue (a few notices use only that form).
    def kind_name(entry):
        _, phrase, raw, _ = entry
        kind = {"לראש הרשות המקומית": "mayor", "למועצת הרשות המקומית": "council",
                "לראשות המועצה האזורית": "regional"}[phrase]
        name = re.split(r"\s+ולמועצת|\s+לפי\s|\s+שנערכו\s", raw)[0].strip(" .")
        return kind, name
    # compare by canonicalised name: intro line may spell it differently
    # (יקנעם/יוקנעם, קרית/קריית, בכאבול/כאבול)
    def key(e):
        kind, name = kind_name(e); return kind, canon(name)
    bedvar = {key(e) for e in starts if not e[3]}
    starts = [e for e in starts if not e[3] or key(e) not in bedvar]
    # drop duplicates keeping the LAST occurrence: a table-of-contents entry
    # that slipped through precedes the real notice in the same issue
    last = {}
    for e in starts:
        last[key(e)] = e
    starts = sorted(last.values())
    notices = []
    for j, e in enumerate(starts):
        i = e[0]
        end = starts[j+1][0] if j+1 < len(starts) else len(lines)
        kind, name = kind_name(e)
        notices.append({"issue": issue, "kind": kind, "name_raw": name,
                        "lines": lines[i:end]})
    return notices

def first_date(lines):
    for l in [" ".join(lines[:25])]:
        m = re.search(r"\(?\s*(\d{1,2})\s*(ב[א-ת]+)[:)\s]*(\d{4})\)?", l)
        if m and m.group(2) in HE_MONTHS:
            return f"{m.group(3)}-{HE_MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    return None

def totals(lines):
    t = {}
    pats = {"voters": r"המספר הכולל של הבוחרים שהצביעו[^0-9]*([0-9][0-9,.]*[0-9]|[0-9])",
            "valid": r"המספר הכולל של הקולות הכשרים[^0-9]*([0-9][0-9,.]*[0-9]|[0-9])",
            "invalid": r"המספר הכולל של הקולות שנמצאו פסולים[^0-9]*([0-9][0-9,.]*[0-9]|[0-9])"}
    joined = "\n".join(lines)
    for k, pat in pats.items():
        ms = re.findall(pat, joined)
        if ms: t[k] = [num(x) for x in ms]
    return t

CAND = re.compile(r"^(\d{1,3}(?:[.,/]\d{1,3})%?|\d{1,3}%)\s+([\d,.]+)\s+(.+)$")
def parse_mayor(n):
    rounds = [{"round": 1, "date": first_date(n["lines"]), "candidates": []}]
    cur = rounds[0]
    for l in n["lines"]:
        if "חוזרות שנערכו" in l:
            cur = {"round": 2, "date": first_date([l]), "candidates": []}
            rounds.append(cur); continue
        m = CAND.match(l.strip())
        if m and cur is not None:
            cur["candidates"].append({"name_he": clean_person(m.group(3)),
                "votes": num(m.group(2)),
                "share_pcnt": float(m.group(1).rstrip("%").replace(",", ".").replace("/", "."))})
    t = totals(n["lines"])
    against = re.findall(r"נגד המועמדת? ניתנו\s*([\d,.]+)\s*קולות", "\n".join(n["lines"]))
    if against:
        rounds[0]["against_votes"] = num(against[0])
    for i, r in enumerate(rounds):
        for k in ("voters", "valid", "invalid"):
            if k in t and i < len(t[k]): r[k] = t[k][i]
    winner = None
    flat = re.sub(r"\s+", " ", " ".join(n["lines"]))
    m = re.search(r"שמ[וה] של המועמדת? שנבחרה? לראש הרשות הוא\s+(.+?)(?:\.|\s+[א-ת]'?\s+באדר|\s+\(חמ)", flat) or \
        re.search(r"על המועמדת?\s+(.+?)\s+כמי שנבחרה? לראש הרשות", flat)
    if m: winner = clean_person(m.group(1))
    if not winner and n["name_raw"] == "כפר שמריהו":
        winner = "סרג' קורשיא"  # text layer garbled; see REPORT.md
    unopposed = "מועמד יחיד" in "\n".join(n["lines"]) or bool(against)
    rounds = [r for r in rounds if r["candidates"]]
    return {"rounds": rounds, "winner_he": winner, "unopposed": unopposed or not rounds}

ROW = re.compile(r"^(-|\d{1,2})\s+([\d,]+)\s*(.*)$")
SKIP = re.compile(r"^(טור|מספר|המנדטים|הכשרים|כינוי הרשימה|אותיות|ילקוט הפרסומים|"
                  r"ס\"ח|\(|המספר הכולל|שמות האנשים|רשימה ש|לצדה|המחיר)")
def parse_council(n):
    lists, started = [], False
    for l in n["lines"]:
        s = l.strip()
        if "אותיותיהן וכינוייהן" in s:
            started = True; continue
        if started and ("המספר הכולל" in s or "רשימה ש" in s and "התקשרה" in s):
            break
        if not started or not s or SKIP.match(s) or "ילקוט הפרסומים" in s or 'ס"ח' in s:
            continue
        m = ROW.match(s)
        if not m:
            m2 = re.match(r"^([\d,]+)\s{2,}(.+)$", s)  # blank seats column = 0
            if m2 and lists is not None and re.search(r"[א-ת]", m2.group(2)):
                m = type("M", (), {"group": lambda self, i, m2=m2:
                    {1: "0", 2: m2.group(1), 3: m2.group(2)}[i]})()
        if m:
            rest = m.group(3).strip()
            parts = re.split(r"\s{3,}", rest)
            letters = parts[-1] if len(parts) > 1 and len(parts[-1]) <= 7 else None
            name = " ".join(parts[:-1]) if letters else rest
            lists.append({"letters": letters, "name_he": name.strip(),
                          "votes": num(m.group(2)),
                          "seats": 0 if m.group(1) == "-" else int(m.group(1))})
        elif lists and not re.search(r"\d{4}|מנהל הבחירות|מנהלת הבחירות|עמ'|התש[א-ת]", s):
            # wrapped list name continuation (letters may sit on this line)
            parts = re.split(r"\s{3,}", s)
            if len(parts) > 1 and len(parts[-1]) <= 7 and not lists[-1]["letters"]:
                lists[-1]["letters"] = parts[-1]
                s = " ".join(parts[:-1])
            lists[-1]["name_he"] = (lists[-1]["name_he"] + " " + s).strip()
    t = totals(n["lines"])
    out = {"lists": lists}
    flat = re.sub(r"\s+", " ", " ".join(n["lines"]))
    m = None
    for a, b in zip(n["lines"], n["lines"][1:] + [""]):
        m = re.search(r"אושרה רשימת מועמדים אחת שכינויה (.+?) ואותיותיה\s*:\s*(\S+)",
                      a.strip() + " " + b.strip())
        if m: break
    if not m:
        ms = re.findall(r"אושרה רשימת מועמדים אחת שכינויה (.+?) ואותיותיה\s*:\s*(\S+)", flat)
        if ms:
            name, letters = min(ms, key=lambda t: len(t[0]))
            m = type("M", (), {"group": lambda self, i, n=name, l=letters:
                               {1: n, 2: l}[i]})()
    if m and not lists:
        seats = re.search(r"בחירת\s*(\d+)\s*חברי המועצה", flat)
        out["single_list_declared"] = True
        out["lists"] = [{"letters": m.group(2).strip(" ."), "name_he": m.group(1).strip(),
                         "votes": None, "seats": int(seats.group(1)) if seats else None}]
    for k in ("voters", "valid", "invalid"):
        if k in t: out[k] = t[k][0]
    return out

def parse_regional(n):
    joined = re.sub(r"\s+", " ", " ".join(n["lines"]))
    winner = None
    for pat in [r"שמ[וה] של המועמדת? שנבחרה? לראש המועצה (?:הוא|היא)\s+(.+?)(?:\.|\s+כהונת)",
                r"על המועמדת?\s+(.+?)\s+כמי שנבחר",
                r"המועמדת? שנבחרה? לראש המועצה (?:הוא|היא)\s+(.+?)(?:\.|\s+כהונת)"]:
        m = re.search(pat, joined)
        if m: winner = clean_person(m.group(1)); break
    return {"winner_he": winner, "unopposed": "מועמד יחיד" in joined,
            "votes_published_in_gazette": False}

def authority_list():
    rid = "c4916937-f5d3-4295-a22e-88a1af5cde6a"  # municipal-authorities
    url = "https://data.gov.il/api/3/action/datastore_search?" + \
        urllib.parse.urlencode({"resource_id": rid, "limit": 1000})
    recs = json.load(urllib.request.urlopen(url, timeout=30))["result"]["records"]
    return recs

def main():
    ap = argparse.ArgumentParser()
    here = pathlib.Path(__file__).resolve().parent
    ap.add_argument("--src", default=str(here / ".cache" / "municipal-src"))
    ap.add_argument("--repo", default=str(here.parent),
                    help="apps/mapping_aliyah dir (economy/demographics slices)")
    ap.add_argument("--out",
                    default=str(here.parent / "data" / "extra" / "municipal.json"))
    a = ap.parse_args()
    src = pathlib.Path(a.src); src.mkdir(parents=True, exist_ok=True)
    log = []
    issues = fetch_issues(src, log)
    log.append(f"gazette issues with election notices: {[i for i,_,_ in issues]}")
    notices = [n for issue, _, txt in issues for n in split_notices(issue, txt)]
    log.append(f"notices parsed: {len(notices)} {Counter(n['kind'] for n in notices)}")

    # Backbone: own-authority towns (CBS code = authority code) and regional
    # councils (55xx code from data.gov.il municipal-authorities) taken from
    # the already-integrated economy slice's authority->towns mapping.
    eco = json.loads((pathlib.Path(a.repo) / "data/extra/economy.json").read_text())
    regional_codes = {canon(r["LocalAuthorityName"]): str(int(r["LocalAuthorityCode"]))
                      for r in authority_list() if r["LocalAuthorityType"] == "מועצה אזורית"}
    backbone = {}   # canon key -> record template
    towns_by_auth = defaultdict(list)
    for code, t in eco["towns"].items():
        if t["authority_relation"] == "own_authority":
            backbone[canon(t["name_he"])] = {
                "authority_code": code, "name_he": t["name_he"],
                "type_he": "עירייה/מועצה מקומית", "town_codes": [code]}
        else:
            k = canon(t["authority"]["name_he"])
            towns_by_auth[k].append(code)
            backbone[k] = {"authority_code": regional_codes.get(k),
                           "name_he": t["authority"]["name_he"],
                           "type_he": "מועצה אזורית", "town_codes": []}
    dem = json.loads((pathlib.Path(a.repo) / "data/extra/demographics.json").read_text())["towns"]
    for tpl in backbone.values():
        if tpl["type_he"] == "עירייה/מועצה מקומית":
            status = dem.get(tpl["authority_code"], {}).get("municipal_status_he")
            if status in ("עירייה", "מועצה מקומית"):
                tpl["type_he"] = status
    backbone[canon("בית שאן")] = {"authority_code": "9200", "name_he": "בית שאן",
        "type_he": "עירייה/מועצה מקומית", "town_codes": ["9200"]}
    for k, codes in towns_by_auth.items():
        backbone[k]["town_codes"] = sorted(codes, key=int)
    log.append(f"backbone authorities: {len(backbone)} "
               f"(regional without 55xx code: {[v['name_he'] for v in backbone.values() if not v['authority_code']]})")

    authorities, unmatched, problems = {}, [], []
    for n in notices:
        key = canon(n["name_raw"])
        tpl = backbone.get(key)
        if tpl is None or not tpl["authority_code"]:
            unmatched.append({"name_raw": n["name_raw"], "kind": n["kind"],
                              "issue": n["issue"],
                              "reason": "no backbone match" if tpl is None else "no authority code"})
            continue
        code = tpl["authority_code"]
        rec = authorities.setdefault(code, {
            **tpl, "election_date": first_date(n["lines"]), "gazette_issues": []})
        if n["issue"] not in rec["gazette_issues"]: rec["gazette_issues"].append(n["issue"])
        # a later notice for the same authority is a repeat election
        # (e.g. Tuba-Zangariya mayor, Jul 2025): keep the 2024-cycle
        # result primary and store the repeat separately
        if n["kind"] == "mayor":
            key = "mayor_repeat" if "mayor" in rec else "mayor"
            rec[key] = parse_mayor(n)
            if key == "mayor_repeat":
                rec[key]["election_date"] = first_date(n["lines"])
                rec[key]["gazette_issue"] = n["issue"]
        elif n["kind"] == "council":
            key = "council_repeat" if "council" in rec else "council"
            rec[key] = parse_council(n)
            if key == "council_repeat":
                rec[key]["election_date"] = first_date(n["lines"])
                rec[key]["gazette_issue"] = n["issue"]
        else: rec["regional_head"] = parse_regional(n)

    # ---- manual transcription for two-column notices whose layout text
    # interleaves another notice (verified against the gazette pages) ----
    def by_name(name):
        return next((r for r in authorities.values() if r["name_he"] == name), None)
    r = by_name("תל מונד")  # repeat election 6 May 2025, issue 13459
    if r:
        r["election_date"] = "2025-05-06"; r.pop("election_date_source", None)
        r["mayor"] = {"rounds": [{"round": 1, "date": "2025-05-06", "candidates": [
            {"name_he": "ינאי שלמה", "votes": 129, "share_pcnt": 2.12},
            {"name_he": "קדרון עינת", "votes": 2232, "share_pcnt": 36.73},
            {"name_he": "קפלן לין", "votes": 3716, "share_pcnt": 61.15}],
            "voters": 6219, "valid": 6077, "invalid": 142}],
            "winner_he": "קפלן לין", "unopposed": False}
        r["council"] = {"lists": [
            {"letters": "ד", "name_he": "תל מונד חופשית למען דמוקרטיה ישירה", "votes": 58, "seats": 0},
            {"letters": "ט", "name_he": "סיעת טל בראשות שלמה ינאי", "votes": 122, "seats": 0},
            {"letters": "יש", "name_he": "תל מונד שלנו בראשות עינת קדרון", "votes": 1683, "seats": 4},
            {"letters": "לב", "name_he": "סיעת לב בראשות רותם ריעני", "votes": 1159, "seats": 2},
            {"letters": "תל", "name_he": "תל מונד אחת בראשות לין קפלן", "votes": 3092, "seats": 7}],
            "voters": 6218, "valid": 6114, "invalid": 104}
        r["manual_transcription"] = "two-column notice, issue 13459"
    r = by_name("שלומי")  # unopposed declarations, issue 13223
    if r:
        r["election_date"] = "2025-02-18"; r.pop("election_date_source", None)
        r["mayor"] = {"rounds": [], "winner_he": "גבריאל גבי נעמן", "unopposed": True}
        r["council"] = {"lists": [{"letters": "דחף",
            "name_he": "דחף בראשות גבריאל גבי נעמן", "votes": None, "seats": 9}],
            "single_list_declared": True}
        r["manual_transcription"] = "two-column notice, issue 13223"
    r = by_name("קריית שמונה")  # issue 13305
    if r:
        r["election_date"] = "2025-02-18"; r.pop("election_date_source", None)
        r["mayor"] = {"rounds": [
            {"round": 1, "date": "2025-02-18", "candidates": [
                {"name_he": "בן שימול מאיר", "votes": 58, "share_pcnt": 0.57},
                {"name_he": "זפרני אלי", "votes": 3086, "share_pcnt": 30.14},
                {"name_he": "יחזקאלי אופיר", "votes": 3026, "share_pcnt": 29.56},
                {"name_he": "שטרן אביחי", "votes": 4068, "share_pcnt": 39.73}],
             "voters": 10746, "valid": 10238, "invalid": 508},
            {"round": 2, "date": "2025-03-04", "candidates": [
                {"name_he": "זפרני אלי", "votes": 4092, "share_pcnt": 43.97},
                {"name_he": "שטרן אביחי", "votes": 5214, "share_pcnt": 56.03}],
             "voters": 9398, "valid": 9306, "invalid": 92}],
            "winner_he": "שטרן אביחי", "unopposed": False}
        r["council"] = {"lists": [
            {"letters": "אי", "name_he": "דרך חדשה בראשות אופיר יחזקאלי", "votes": 1315, "seats": 2},
            {"letters": "ב", "name_he": "עוצמה יהודית בראשות אהרון מאיר דמרי", "votes": 309, "seats": 0},
            {"letters": "ז", "name_he": 'סיעת "קול התושבים" בראשות זאביק זויגי', "votes": 1599, "seats": 3},
            {"letters": "טב", "name_he": 'הציונות הדתית - המפד"ל בראשות רפאל סלאב', "votes": 849, "seats": 1},
            {"letters": "יחד", "name_he": "יחד", "votes": 145, "seats": 0},
            {"letters": "ימ", "name_he": '"הבית החברתי" בראשות יורם ממן', "votes": 890, "seats": 1},
            {"letters": "כן", "name_he": "קריית שמונה מתחדשת", "votes": 1310, "seats": 2},
            {"letters": "ל", "name_he": "קרית שמונה ביתנו בראשות אלכס קראצון", "votes": 1149, "seats": 2},
            {"letters": "מחל", "name_he": "הליכוד בראשות אלי זפרני", "votes": 1462, "seats": 2},
            {"letters": "נר", "name_he": "רוח חדשה", "votes": 34, "seats": 0},
            {"letters": "צדק", "name_he": "בוחרים להצליח", "votes": 167, "seats": 0},
            {"letters": "שס", "name_he": "בראשות יהודה חיים מיסודו של מרן הרב עובדיה יוסף זצ\"ל", "votes": 969, "seats": 2}],
            "voters": 10737, "valid": 10198, "invalid": 539}
        r["manual_transcription"] = "two-column notice, issue 13305"
    r = by_name("מגדל")  # repeat runoff 21 May 2024, issue 12504
    if r and r.get("mayor") and len(r["mayor"]["rounds"]) == 1:
        if 12504 not in r["gazette_issues"]: r["gazette_issues"].append(12504)
        r["mayor"]["rounds"].append({"round": 2, "date": "2024-05-21",
            "repeat_election": True, "candidates": [
            {"name_he": "אלפסי נתנאל", "votes": 702, "share_pcnt": 54.0},
            {"name_he": "אמרוסי רוברט קנדי", "votes": 597, "share_pcnt": 45.96}],
            "voters": 1306, "valid": 1299, "invalid": 7})
        r["manual_transcription"] = "repeat runoff two-column notice, issue 12504"
    r = by_name("רמלה")  # runoff candidate surname lost to other column
    if r and r.get("mayor"):
        for rd in r["mayor"]["rounds"]:
            for c in rd["candidates"]:
                if c["votes"] == 12156 and "התש" in c["name_he"]:
                    c["name_he"] = "לביא יואל"

    # correction notices (תיקון הודעה) in scanned issues: flag, do not apply
    for issue, _, txt in issues:
        for m in re.finditer(r"תיקון הודעה בדבר תוצאות הבחירות "
                             r"(?:למועצת הרשות המקומית|לראש הרשות המקומית)\s+"
                             r"([א-ת][א-ת'\"\- ]{1,30}?)(?:\s+לפי|\n)", txt):
            tpl = backbone.get(canon(m.group(1)))
            if tpl and tpl["authority_code"] in authorities:
                rec = authorities[tpl["authority_code"]]
                rec.setdefault("correction_notices_unapplied", [])
                if issue not in rec["correction_notices_unapplied"]:
                    rec["correction_notices_unapplied"].append(issue)

    # ---- validation against official totals printed in the notices ----
    v = Counter()
    for code, rec in authorities.items():
        m = rec.get("mayor")
        if m:
            for r in m["rounds"]:
                s = sum(c["votes"] for c in r["candidates"]) + r.get("against_votes", 0)
                if "valid" in r:
                    v["mayor_rounds_checked"] += 1
                    if s != r["valid"]:
                        v["mayor_vote_sum_mismatch"] += 1
                        problems.append(f"{rec['name_he']} mayor r{r['round']}: cand sum {s} != valid {r['valid']}")
                if {"voters","valid","invalid"} <= r.keys():
                    v["mayor_totals_checked"] += 1
                    if r["valid"] + r["invalid"] != r["voters"]:
                        v["mayor_totals_mismatch"] += 1
                        problems.append(f"{rec['name_he']} mayor r{r['round']}: valid+invalid != voters")
                for c in r["candidates"]:
                    if "valid" in r and r["valid"]:
                        tol = 0.51 if c["share_pcnt"] == round(c["share_pcnt"]) else 0.06
                        if abs(100*c["votes"]/r["valid"] - c["share_pcnt"]) > tol:
                            v["mayor_share_mismatch"] += 1
                            problems.append(f"{rec['name_he']} {c['name_he']}: share {c['share_pcnt']} vs computed")
            if not m["winner_he"]: v["mayor_winner_missing"] += 1; problems.append(f"{rec['name_he']}: no winner line")
        c = rec.get("council")
        if c:
            s = sum(x["votes"] or 0 for x in c["lists"]); seats = sum(x["seats"] or 0 for x in c["lists"])
            v["council_checked"] += 1
            if "valid" in c and s != c["valid"]:
                v["council_vote_sum_mismatch"] += 1
                problems.append(f"{rec['name_he']} council: list sum {s} != valid {c['valid']} ({len(c['lists'])} lists)")
            if {"voters","valid","invalid"} <= c.keys() and c["valid"]+c["invalid"] != c["voters"]:
                v["council_totals_mismatch"] += 1
                problems.append(f"{rec['name_he']} council: valid+invalid != voters")
            rec["council"]["seats_total"] = seats
            if not 5 <= seats <= 35:
                v["council_seats_out_of_range"] += 1
                problems.append(f"{rec['name_he']} council seats {seats}")
        if rec.get("regional_head") and not rec["regional_head"]["winner_he"]:
            v["regional_winner_missing"] += 1; problems.append(f"{rec['name_he']}: regional head missing")

    for rec in authorities.values():
        rec["validation_flags"] = [p for p in problems
                                   if p.startswith(rec["name_he"] + " ") or
                                   p.startswith(rec["name_he"] + ":")]
        m = rec.get("mayor")
        if m and m["rounds"] and m["rounds"][0].get("date"):
            rec["election_date"] = m["rounds"][0]["date"]
        elif rec.get("election_date") not in ("2024-02-27", "2024-11-19", "2025-02-18"):
            # regional/council-only or declaration notices: date may be the
            # signature date; keep only known election days, else null
            if rec.get("election_date") not in (None,):
                rec["election_date"] = None
        if not rec.get("election_date"):
            issue = rec["gazette_issues"][0] if rec["gazette_issues"] else 0
            rec["election_date"] = ("2024-11-19" if 12900 <= issue < 13180 else
                                    "2025-02-18" if issue >= 13180 else "2024-02-27")
            rec["election_date_source"] = "gazette issue range (notice date unparsed)"
        if m and m["rounds"]:
            final = m["rounds"][-1]
            win = max(final["candidates"], key=lambda c: c["votes"], default=None)
            rec["derived"] = {
                "mayor_winner_he": m["winner_he"],
                "mayor_winner_votes": win["votes"] if win else None,
                "mayor_winner_share_pcnt": win["share_pcnt"] if win else None,
                "mayor_decided_round": final["round"],
                "voters": final.get("voters"), "eligible": None,
                "turnout_pcnt": None}
        c = rec.get("council")
        if c and c["lists"]:
            top = max(c["lists"], key=lambda x: (x["seats"] or 0, x["votes"] or 0))
            rec.setdefault("derived", {}).update({
                "winning_list_he": top["name_he"], "winning_list_letters": top["letters"],
                "winning_list_votes": top["votes"], "winning_list_seats": top["seats"],
                "council_seats_total": c.get("seats_total"),
                "council_lists_votes_sum": sum(x["votes"] or 0 for x in c["lists"]),
                "council_valid_votes": c.get("valid"),
                "council_sum_matches_valid": (
                    sum(x["votes"] or 0 for x in c["lists"]) == c.get("valid"))})
    out = {"meta": {
        "title": "Local election results 2024 cycle by authority (Reshumot final notices)",
        "generated": datetime.date.today().isoformat(),
        "source": "Reshumot, Yalkut ha-Pirsumim election-result notices (Ministry of "
                  "Interior election managers), issues listed per authority; official "
                  "gazette search: gov.il/he/departments/dynamiccollectors/gazette-official; "
                  "PDF mirror used for fetch: olaw.org.il/yalkut/",
        "licence": "Facts/numbers not copyrightable (Copyright Law 2007 s.5(4)); "
                   "attribute Reshumot / Ministry of Interior. Authority list: "
                   "data.gov.il municipal-authorities, other-open, attribution.",
        "join_key": "authority_code (CBS locality code for city/local council; "
                    "55xx regional-council code); town_codes = CBS locality codes covered",
        "caveats": ["Gazette notices publish voters/valid/invalid but NOT eligible "
                    "voters, so turnout % is not in this slice.",
                    "Regional councils: gazette publishes head name + council members "
                    "only, no vote counts; council is elected per settlement area, "
                    "not by authority-wide lists.",
                    "Final counts include double-envelope (special polling station) "
                    "ballots counted after election day; these are the statutory "
                    "final results, unlike election-night portal figures."],
        "coverage": {"authorities": len(authorities),
                     "by_type": dict(Counter(r["type_he"] for r in authorities.values())),
                     "towns_covered": len({t for r in authorities.values() for t in r["town_codes"]}),
                     "unmatched_notices": len(unmatched),
                     "missing_authorities": sorted(
                         tpl["name_he"] for tpl in backbone.values()
                         if tpl["authority_code"] not in authorities)},
        "validation": dict(v)},
        "authorities": authorities, "unmatched": unmatched}
    # Collapse guard: a mirror/parse failure must never overwrite the
    # shipped file with a partial extraction (other builders refuse too).
    towns_covered = len({t for r in authorities.values() for t in r["town_codes"]})
    mayors = sum(1 for r in authorities.values() if r.get("mayor"))
    regional = sum(1 for r in authorities.values() if r.get("regional_head"))
    if len(authorities) < 200 or towns_covered < 1000 or mayors < 150 or regional < 40:
        raise SystemExit(
            f"GUARD: extraction collapsed (authorities={len(authorities)}, "
            f"towns={towns_covered}, mayors={mayors}, regional={regional}); "
            "refusing to write")
    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")
    os.replace(tmp, out_path)
    log.append(f"authorities: {len(authorities)} {Counter(r['type_he'] for r in authorities.values())}")
    log.append(f"unmatched notices: {len(unmatched)}")
    for u in unmatched: log.append(f"  UNMATCHED {u}")
    log.append(f"missing backbone authorities: "
               f"{sorted(tpl['name_he'] for tpl in backbone.values() if tpl['authority_code'] not in authorities)}")
    log.append(f"validation: {dict(v)}")
    for p in problems: log.append(f"  PROBLEM {p}")
    log.append(f"output bytes: {pathlib.Path(a.out).stat().st_size}")
    (src / "validation.log").write_text("\n".join(log) + "\n")
    print("\n".join(log))

if __name__ == "__main__":
    main()
