"""The Streamlit version of weather.ziondata.link: same data, same rules.

All fetching, caching, backoff and parsing come from apps/weather/weather_core.py,
so the two versions cannot disagree about what the sources said.
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "weather")]

import pandas as pd  # noqa: E402
import pydeck as pdk  # noqa: E402
import site_polish  # noqa: E402
import streamlit as st  # noqa: E402
import weather_core as core  # noqa: E402

TEXT = {
    "en": {
        "title": "Israel Weather", "town": "Town (type to search, Hebrew or English)",
        "now": "Now", "feels": "Feels like", "humidity": "Humidity", "wind": "Wind (km/h)",
        "map": "Temperature now, town by town", "legend": "Colours compare towns right now: "
        "green is coolest ({lo}), red warmest ({hi}). Grey means no reading.",
        "hourly": "Next 24 hours", "daily": "7 days", "day": "Day", "time": "Time",
        "sky": "Sky", "low": "Low", "high": "High", "rain": "Rain %", "temp": "°C",
        "extremes": "Heat and cold today", "hottest": "Warmest highs",
        "coldest": "Coldest lows", "sea": "Sea", "coast": "Coast", "waves": "Waves (m)",
        "water": "Water", "sea_note": "From a marine model offshore. Not a bathing flag: "
        "follow lifeguards.", "shabbat": "Shabbat times", "candles": "Candle lighting",
        "havdalah": "Havdalah",
        "approx": "Approximate. Candle lighting is {n} minutes before sunset. Source: "
        "Hebcal.com. Check your community’s calendar.",
        "fetched": "Fetched {time}", "stale": "The source is not answering. This is older "
        "data, fetched {time}", "down": "Not available right now.", "retry": "Try again",
        "radar": "Rain radar and location are on the main site:",
        "footer": "Forecasts are model output, not official warnings; for warnings use the "
        "Israel Meteorological Service.",
    },
    "he": {
        "title": "מזג האוויר בישראל", "town": "יישוב (הקלידו לחיפוש, בעברית או באנגלית)",
        "now": "עכשיו", "feels": "מרגיש כמו", "humidity": "לחות", "wind": "רוח (קמ״ש)",
        "map": "הטמפרטורה עכשיו, יישוב אחר יישוב", "legend": "הצבעים משווים בין יישובים "
        "עכשיו: ירוק הקריר ביותר ({lo}), אדום החם ביותר ({hi}). אפור: אין נתון.",
        "hourly": "24 השעות הקרובות", "daily": "7 ימים", "day": "יום", "time": "שעה",
        "sky": "שמיים", "low": "מינ׳", "high": "מקס׳", "rain": "גשם %", "temp": "°C",
        "extremes": "חום וקור היום", "hottest": "המקסימום הגבוה",
        "coldest": "המינימום הנמוך", "sea": "הים", "coast": "חוף", "waves": "גלים (מ׳)",
        "water": "מים", "sea_note": "ממודל ימי מול החוף. אינו תחליף לדגל החוף: הישמעו "
        "למצילים.", "shabbat": "זמני שבת", "candles": "הדלקת נרות", "havdalah": "הבדלה",
        "approx": "זמנים משוערים. הדלקת נרות {n} דקות לפני השקיעה. מקור: Hebcal.com. "
        "בדקו בלוח הקהילה שלכם.",
        "fetched": "נמשך {time}", "stale": "המקור לא עונה. אלה נתונים ישנים יותר, שנמשכו {time}",
        "down": "לא זמין כרגע.", "retry": "נסו שוב",
        "radar": "מכ״ם הגשם והמיקום נמצאים באתר הראשי:",
        "footer": "התחזיות הן תוצר של מודל ולא אזהרות רשמיות; לאזהרות פנו לשירות המטאורולוגי.",
    },
}
SKY = {
    0: ("Clear", "בהיר"), 1: ("Mostly clear", "בהיר ברובו"),
    2: ("Partly cloudy", "מעונן חלקית"), 3: ("Cloudy", "מעונן"), 45: ("Fog", "ערפל"),
    51: ("Drizzle", "טפטוף"), 61: ("Rain", "גשם"), 71: ("Snow", "שלג"),
    80: ("Showers", "ממטרים"), 95: ("Thunderstorm", "סופת רעמים"),
}
# WMO codes that share a description with a base code above.
SKY_ALIAS = {48: 45, 53: 51, 55: 51, 56: 51, 57: 51, 63: 61, 65: 61, 66: 61, 67: 61,
             73: 71, 75: 71, 77: 71, 81: 80, 82: 80, 85: 71, 86: 71, 96: 95, 99: 95}
RAMP = ((27, 138, 78), (143, 191, 63), (242, 207, 46), (238, 131, 34), (196, 39, 31))
NO_DATA = [185, 194, 204, 200]


def sky(code, lang: str) -> str:
    names = SKY.get(SKY_ALIAS.get(code, code))
    return names[lang == "he"] if names else "—"


def deg(value) -> str:
    return "—" if value is None else f"{round(value)}°"


def whole(value) -> str:
    return "—" if value is None else f"{round(value)}"


def scale(temps: list[float]) -> tuple[float, float] | None:
    if not temps:
        return None
    lo, hi = min(temps), max(temps)
    if hi - lo < 8:  # don't dramatise tiny gaps
        lo, hi = (lo + hi) / 2 - 4, (lo + hi) / 2 + 4
    return lo, hi


def colour(temp, span) -> list[int]:
    if temp is None or span is None:
        return NO_DATA
    x = max(0.0, min(1.0, (temp - span[0]) / (span[1] - span[0]))) * (len(RAMP) - 1)
    i = min(int(x), len(RAMP) - 2)
    return [round(a + (b - a) * (x - i)) for a, b in zip(RAMP[i], RAMP[i + 1], strict=True)] + [215]


def local_time(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(ZoneInfo(core.TIMEZONE)).strftime("%H:%M")


def day_label(day: str, lang: str) -> str:
    d = date.fromisoformat(day[:10])
    names = ("ב׳", "ג׳", "ד׳", "ה׳", "ו׳", "שבת", "א׳") if lang == "he" else (
        "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    return f"{names[d.weekday()]} {d.day}.{d.month}"


@st.cache_resource
def area_features() -> list[dict]:
    return json.loads(core.areas_bytes())["features"]


def town_map(values: dict, picked: dict, lang: str, span) -> pdk.Deck:
    features = []
    for feature in area_features():
        p = feature["properties"]
        temp = values.get(p["area_id"], {}).get("t")
        name = p["name_he"] if lang == "he" else (p.get("name_en") or p["name_he"])
        features.append(
            {
                "type": "Feature",
                "geometry": feature["geometry"],
                "properties": {
                    "label": f"{name} {deg(temp)}",
                    "fill": colour(temp, span),
                    "line": [20, 34, 47] if p["area_id"] == picked["id"] else [255, 255, 255],
                    "width": 500 if p["area_id"] == picked["id"] else 60,
                },
            }
        )
    layer = pdk.Layer(
        "GeoJsonLayer",
        {"type": "FeatureCollection", "features": features},
        pickable=True,
        stroked=True,
        filled=True,
        get_fill_color="properties.fill",
        get_line_color="properties.line",
        get_line_width="properties.width",
        line_width_min_pixels=0.5,
    )
    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=31.45, longitude=35.0, zoom=6.4),
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_LIGHT_NO_LABELS,
        tooltip={"text": "{label}"},
    )


def fetch(t: dict, key: str, call):
    """Run one feed. A feed that fails says so in its own place; others carry on."""
    try:
        return call()
    except core.UpstreamError:
        st.error(t["down"])
        st.button(t["retry"], key=f"retry-{key}")
        return None


def freshness(t: dict, doc: dict) -> None:
    time = local_time(doc["fetched_at"])
    if doc["stale"]:
        st.warning(t["stale"].format(time=time))
    else:
        st.caption(t["fetched"].format(time=time))


def main() -> None:
    st.set_page_config(page_title="Israel Weather", page_icon="🌤", layout="centered")
    site_polish.apply(
        site_polish.Preview(
            title="Israel Weather · town by town",
            description="Temperature map by town, hourly and 7-day forecast, sea and "
            "Shabbat times, in Hebrew and English.",
            url="https://weather-app.ziondata.link",
            shell="Israel weather town by town: a map shaded by temperature, hourly and "
            "7-day forecasts, sea conditions and Shabbat times.\n\n"
            "Weather data by Open-Meteo.com (CC BY 4.0). Shabbat times from Hebcal.com. "
            "Town boundaries © OpenStreetMap contributors.",
        )
    )
    qp = st.query_params
    # The URL only seeds the widgets; after that their state is the truth.
    if "lang" not in st.session_state:
        st.session_state["lang"] = "עברית" if qp.get("lang") == "he" else "English"
    choice = st.radio("Language · שפה", ["English", "עברית"], horizontal=True,
                      label_visibility="collapsed", key="lang")
    lang = "he" if choice == "עברית" else "en"
    t = TEXT[lang]
    css = "button, [role=radio] {min-height: 44px;} [data-testid=stRadio] label {min-height: 44px;}"
    if lang == "he":
        css += (" .block-container, [data-testid=stTable] {direction: rtl; text-align: right;}"
                " [data-testid=stDeckGlJsonChart] {direction: ltr;}")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.title(t["title"])

    by_id = {town["id"]: town for town in core.towns()}
    ids = sorted(by_id, key=lambda i: by_id[i]["en"])
    wanted = st.session_state.get("town", qp.get("town"))
    # Re-assigned each run so the choice survives the label changing language.
    st.session_state["town"] = wanted if wanted in by_id else core.default_town()["id"]
    town_id = st.selectbox(t["town"], ids,
                           format_func=lambda i: f"{by_id[i]['he']} · {by_id[i]['en']}",
                           key="town")
    picked = by_id[town_id]
    qp["town"], qp["lang"] = town_id, lang

    st.subheader(f"{t['now']} · {picked[lang]}")
    forecast = fetch(t, "forecast", lambda: core.forecast(town_id))
    if forecast:
        current = forecast["current"]
        cols = st.columns(2)
        cols[0].metric(t["temp"], deg(current["temperature_2m"]))
        cols[0].caption(sky(current["weather_code"], lang))
        cols[1].metric(t["feels"], deg(current["apparent_temperature"]))
        cols[0].metric(t["humidity"], whole(current["relative_humidity_2m"]))
        cols[1].metric(t["wind"], whole(current["wind_speed_10m"]))
        freshness(t, forecast)

    st.subheader(t["map"])
    overview = fetch(t, "overview", core.overview)
    if overview:
        span = scale([v["t"] for v in overview["towns"].values() if v["t"] is not None])
        st.pydeck_chart(town_map(overview["towns"], picked, lang, span), height=460)
        if span:
            st.caption(t["legend"].format(lo=deg(span[0]), hi=deg(span[1])))
        freshness(t, overview)

    if forecast:
        st.subheader(t["hourly"])
        st.dataframe(
            pd.DataFrame(
                [{t["time"]: h["time"][11:16], t["temp"]: deg(h["temperature_2m"]),
                  t["sky"]: sky(h["weather_code"], lang),
                  t["rain"]: whole(h["precipitation_probability"])}
                 for h in forecast["hourly"]]
            ),
            hide_index=True, height=260,
        )
        st.subheader(t["daily"])
        st.table(
            pd.DataFrame(
                [{t["day"]: day_label(d["time"], lang), t["sky"]: sky(d["weather_code"], lang),
                  t["low"]: deg(d["temperature_2m_min"]), t["high"]: deg(d["temperature_2m_max"]),
                  t["rain"]: whole(d["precipitation_probability_max"])}
                 for d in forecast["daily"]]
            ).set_index(t["day"])
        )

    if overview:
        st.subheader(t["extremes"])
        cols = st.columns(2)
        for col, key in zip(cols, ("hottest", "coldest"), strict=True):
            col.markdown(f"**{t[key]}**")
            for row in overview[key]:
                col.markdown(f"{by_id[row['id']][lang]} — {deg(row['value'])}")

    st.subheader(t["shabbat"])
    shabbat = fetch(t, "shabbat", lambda: core.shabbat(town_id))
    if shabbat:
        for item in shabbat["items"]:
            if item["category"] in ("candles", "havdalah"):
                label = t[item["category"]]
            else:
                label = (lang == "he" and item["he"]) or item["en"]
            time = f"{item['date'][11:16]} · " if len(item["date"]) > 10 else ""
            st.markdown(f"**{label}:** {time}{day_label(item['date'], lang)}")
        st.caption(t["approx"].format(n=shabbat["candle_minutes"]))
        freshness(t, shabbat)

    st.subheader(t["sea"])
    sea = fetch(t, "sea", core.sea)
    if sea:
        st.table(
            pd.DataFrame(
                [{t["coast"]: p[lang],
                  t["waves"]: "—" if p["wave_height"] is None else f"{p['wave_height']:.1f}",
                  t["water"]: deg(p["sea_surface_temperature"])}
                 for p in sea["places"]]
            ).set_index(t["coast"])
        )
        st.caption(t["sea_note"])
        freshness(t, sea)

    st.markdown(f"{t['radar']} [weather.ziondata.link](https://weather.ziondata.link/)")
    st.caption(
        f"{t['footer']}  \n[Weather data by Open-Meteo.com](https://open-meteo.com/) "
        "(CC BY 4.0) · [Hebcal](https://www.hebcal.com/) · "
        "[© OpenStreetMap contributors](https://www.openstreetmap.org/copyright)"
    )


if __name__ == "__main__":
    main()
