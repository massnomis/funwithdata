"""First-screen chrome strings in English and Hebrew, in one place.

The site's audience is Israeli transit riders, so the chrome a visitor meets
first — headline, freshness line, main controls, legends, banner, footer —
can render in Hebrew with right-to-left layout, chosen by a visible toggle.
English stays the default: nothing changes for existing visitors until they
tap עברית. Deeper pages still render their body in English for now; their
names in the phone menu do translate (PAGE_TITLES / SECTION_TITLES).

This module is deliberately dependency-free (no Streamlit) so the string
coverage and the freshness wording are unit-testable, and so another app can
copy the pattern: one STRINGS dict, `t()` lookup with English fallback, and
`dir_for()` for the document direction.
"""

from __future__ import annotations

LANGS = ("en", "he")
DEFAULT_LANG = "en"
SESSION_KEY = "lang"

# Bidi isolates keep times and counts reading left-to-right inside Hebrew.
_LRI, _PDI = "\u2066", "\u2069"


def normalize_lang(value: object) -> str:
    """Anything that is not a known language code falls back to English."""
    return value if value in LANGS else DEFAULT_LANG


def dir_for(lang: str) -> str:
    return "rtl" if normalize_lang(lang) == "he" else "ltr"


def html_lang(lang: str) -> str:
    return "he" if normalize_lang(lang) == "he" else "en"


STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "brand_tagline": "Israel's transit, live",
        "banner": "✨ [Bus Map](https://bus2.ziondata.link) is the main everyday "
        "version. This deeper explorer stays for lines, transfers, corridors "
        "and delays.",
        "language": "Language",
        "headline": "Every vehicle, live",
        "options": "Options",
        "find_a_line": "Find a line",
        "plan_a_trip": "Plan a trip",
        "show_the_last": "Show the last",
        "minutes_short": "{m} min",
        "pause_live_updates": "Pause live updates",
        "traffic_speed": "Traffic speed from vehicles",
        "reset_map_view": "Reset map view",
        "reset_view": "Reset view",
        "area": "Area",
        "area_help": "Type to search, in English or Hebrew.",
        "follow_a_line": "Follow a line",
        "follow_a_line_help": "Highlights that line's vehicles and draws its route. "
        "You can also tap a vehicle on the map.",
        "filter": "Filter",
        "loading_live": "Loading live vehicles…",
        "loading_live_sub": "The first load can take a few seconds.",
        "use_location_prompt": "Tap **Use my location** to see the vehicles and stops "
        "around you. Your location isn't saved.",
        "drag_hint": "Drag to pan · wheel scrolls the page · Ctrl/⌘ + wheel zooms · "
        "pinch on touch",
        "map_key": "Map key",
        "map_key_full": "Map key — operator colours and speed sizes",
        "colour_is_operator": "<b>Colour</b> = operator",
        "speed": "Speed",
        "stopped_to_fast": " stopped (red, small) → fast (green, big)",
        "fainter_older": "fainter = older report",
        "operator": "Operator",
        "other_operators": "Other operators",
        "routes_gtfs": "Routes (GTFS street shapes)",
        "tap_vehicle_caption": "Tap a vehicle to follow its line; its card says how "
        "long ago it reported. Fainter pins are older reports (fainter = older "
        "report). Line numbers label vehicles at city zoom; across the country, "
        "numbered circles count vehicles in each area.",
        "menu": "Menu",
        "you_are_here": "you are here",
        "footer": "Live positions run a minute or two behind. Data: "
        "<a href='https://open-bus-stride-api.hasadna.org.il/docs' target='_blank'>"
        "Open Bus Stride API</a> by <a href='https://www.hasadna.org.il/' "
        "target='_blank'>Hasadna</a>, <a href='https://gtfs.mot.gov.il/gtfsfiles/' "
        "target='_blank'>Ministry of Transport GTFS</a>. "
        "<a href='https://ziondata.link/' target='_blank'>All projects</a>",
    },
    "he": {
        "brand_tagline": "התחבורה הציבורית בישראל, בזמן אמת",
        "banner": "✨ [מפת האוטובוסים](https://bus2.ziondata.link) היא הגרסה "
        "העיקרית ליום־יום. האתר הזה נשאר ככלי מעמיק לקווים, מעברים, "
        "צירים ועיכובים.",
        "language": "שפה",
        "headline": "כל הרכבים, בזמן אמת",
        "options": "אפשרויות",
        "find_a_line": "חיפוש קו",
        "plan_a_trip": "תכנון נסיעה",
        "show_the_last": "להציג את",
        "minutes_short": "{m} דק׳",
        "pause_live_updates": "השהיית עדכונים חיים",
        "traffic_speed": "מהירות תנועה מהרכבים",
        "reset_map_view": "איפוס תצוגת המפה",
        "reset_view": "איפוס תצוגה",
        "area": "אזור",
        "area_help": "הקלידו לחיפוש, בעברית או באנגלית.",
        "follow_a_line": "מעקב אחר קו",
        "follow_a_line_help": "מדגיש את רכבי הקו ומצייר את מסלולו. אפשר גם להקיש "
        "על רכב במפה.",
        "filter": "סינון",
        "loading_live": "טוען רכבים חיים…",
        "loading_live_sub": "הטעינה הראשונה עשויה לקחת כמה שניות.",
        "use_location_prompt": "הקישו על **המיקום שלי** כדי לראות את הרכבים והתחנות "
        "סביבכם. המיקום שלכם לא נשמר.",
        "drag_hint": "גרירה להזזה · גלגלת גוללת את הדף · Ctrl/⌘ + גלגלת לזום · "
        "צביטה במגע",
        "map_key": "מקרא המפה",
        "map_key_full": "מקרא המפה — צבעי מפעילים וגדלי מהירות",
        "colour_is_operator": "<b>צבע</b> = מפעיל",
        "speed": "מהירות",
        "stopped_to_fast": " עומד (אדום, קטן) ← מהיר (ירוק, גדול)",
        "fainter_older": "בהיר יותר = דיווח ישן יותר",
        "operator": "מפעיל",
        "other_operators": "מפעילים אחרים",
        "routes_gtfs": "מסלולים (צורות רחוב מ־GTFS)",
        "tap_vehicle_caption": "הקישו על רכב כדי לעקוב אחר הקו שלו; הכרטיס שלו אומר "
        "לפני כמה זמן הוא דיווח. סיכות בהירות יותר הן דיווחים ישנים יותר. מספרי "
        "קווים מסמנים רכבים בזום עירוני; בכל הארץ, עיגולים ממוספרים סופרים רכבים "
        "בכל אזור.",
        "menu": "תפריט",
        "you_are_here": "אתם כאן",
        "footer": "המיקומים החיים מפגרים בדקה או שתיים. נתונים: "
        "<a href='https://open-bus-stride-api.hasadna.org.il/docs' target='_blank'>"
        "Open Bus Stride API</a> מאת <a href='https://www.hasadna.org.il/' "
        "target='_blank'>הסדנא לידע ציבורי</a>, "
        "<a href='https://gtfs.mot.gov.il/gtfsfiles/' target='_blank'>GTFS של משרד "
        "התחבורה</a>. <a href='https://ziondata.link/' target='_blank'>כל הפרויקטים</a>",
    },
}

# Phone-menu names. Keys are the English page/section titles app.py declares;
# an unlisted title renders as itself, so a new page never breaks the menu.
PAGE_TITLES_HE = {
    "Live map": "מפה חיה",
    "Lines": "קווים",
    "Transfer": "החלפה",
    "Route planner": "מתכנן מסלול",
    "Race": "מרוץ",
    "Busy corridors": "מסדרונות עמוסים",
    "Busiest corridors": "המסדרונות העמוסים ביותר",
    "Busiest stations": "התחנות העמוסות ביותר",
    "Unusual delays": "עיכובים חריגים",
    "Data cache": "מטמון נתונים",
    "API explorer": "סייר API",
}
SECTION_TITLES_HE = {
    "Plan a trip": "תכנון נסיעה",
    "Explore the network": "גילוי הרשת",
    "Data tools": "כלי נתונים",
}


def t(key: str, lang: str = DEFAULT_LANG, **fmt: object) -> str:
    """The string for `key` in `lang`, English if that language lacks it."""
    lang = normalize_lang(lang)
    text = STRINGS[lang].get(key) or STRINGS[DEFAULT_LANG][key]
    return text.format(**fmt) if fmt else text


def page_title(title: str, lang: str = DEFAULT_LANG) -> str:
    return PAGE_TITLES_HE.get(title, title) if normalize_lang(lang) == "he" else title


def section_title(title: str, lang: str = DEFAULT_LANG) -> str:
    return SECTION_TITLES_HE.get(title, title) if normalize_lang(lang) == "he" else title


def age_text(seconds: float, lang: str = DEFAULT_LANG) -> str:
    """'45 s ago' / 'לפני 45 שניות' — same rounding as data_processor.humanize_age."""
    seconds = max(0, int(seconds))
    if normalize_lang(lang) == "he":
        if seconds < 60:
            return f"לפני {_LRI}{seconds}{_PDI} שניות"
        return f"לפני {_LRI}{seconds // 60}{_PDI} דקות"
    if seconds < 60:
        return f"{seconds} s ago"
    return f"{seconds // 60} min ago"


def freshness_text(
    *,
    newest_hms: str,
    age_s: float,
    checked_hms: str,
    lookback_min: int,
    paused: bool,
    refresh_s: str,
    active_max_min: int,
    tail_max_min: int,
    typical_age_s: float | None = None,
    tail_n: int = 0,
    older_n: int = 0,
    widened: bool = False,
    lang: str = DEFAULT_LANG,
) -> str:
    """The one freshness line, in English (unchanged wording) or Hebrew.

    One snapshot, one clock: reported-up-to, the age beside it and the checked
    time all derive from the same fetch. A report timestamped ahead of the
    check is flagged, never clipped to "0 s ago".
    """
    lang = normalize_lang(lang)
    if age_s < 0:
        ahead_s = int(round(-age_s))
        if lang == "he":
            ahead = (
                f"{_LRI}{ahead_s}{_PDI} שניות"
                if ahead_s < 60
                else f"{_LRI}{ahead_s // 60}{_PDI} דקות"
            )
            age = f"הדיווח החדש ביותר מתויג {ahead} בעתיד – שעון המקור מקדים"
        else:
            ahead = f"{ahead_s} s" if ahead_s < 60 else f"{ahead_s // 60} min"
            age = f"newest report timestamped {ahead} in the future - feed clock ahead"
    else:
        age = age_text(age_s, lang)
    if lang == "he":
        line = (
            f"המיקומים דווחו עד {_LRI}{newest_hms}{_PDI} שעון ישראל ({age})"
        )
        if typical_age_s is not None and typical_age_s > max(age_s, 0.0) + 60:
            line += f", בדרך כלל {age_text(typical_age_s, lang)}"
        if tail_n:
            line += (
                f" · +{_LRI}{tail_n:,}{_PDI} לא נשמעו כבר "
                f"{_LRI}{active_max_min}–{tail_max_min}{_PDI} דקות"
            )
        if older_n:
            line += (
                f" · +{_LRI}{older_n:,}{_PDI} לא נשמעו כבר מעל "
                f"{_LRI}{tail_max_min}{_PDI} דקות"
            )
        line += (
            f" · נבדק {_LRI}{checked_hms}{_PDI} · "
            f"{_LRI}{lookback_min}{_PDI} הדקות האחרונות"
        )
        if widened:
            line += " (הורחב אוטומטית)"
        if paused:
            line += " · העדכונים האוטומטיים מושהים"
        else:
            line += f" · מתעדכן אוטומטית כל {_LRI}{refresh_s}{_PDI} שניות"
        return line
    line = f"Positions reported up to {newest_hms} Israel time ({age})"
    if typical_age_s is not None and typical_age_s > max(age_s, 0.0) + 60:
        line += f", typically {age_text(typical_age_s, lang)}"
    if tail_n:
        line += f" · +{tail_n:,} not heard from in {active_max_min}–{tail_max_min} min"
    if older_n:
        line += f" · +{older_n:,} not heard from in over {tail_max_min} min"
    line += f" · checked {checked_hms} · last {lookback_min} min"
    if widened:
        line += " (widened automatically)"
    if paused:
        line += " · auto-updates paused"
    else:
        line += f" · updates automatically every {refresh_s} seconds"
    return line
