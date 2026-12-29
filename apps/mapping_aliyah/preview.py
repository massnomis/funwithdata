"""Mapping Aliyah's link preview + first-screen shell, in one place.

app.py applies this on every session; serve.py installs it in the server
process before Streamlit starts, so the served page carries the title,
description and shell from the moment the unit is up -- not only after
the first visitor session runs the app script.
"""

from __future__ import annotations

import site_polish

# What the page says before its JavaScript runs (site_polish shell): what the
# map shows, where the figures come from and how they are dated, in the same
# words the caption, trust strip and Sources text use after load. No count or
# date is hardcoded here: the page dates its localities file when it loads.
SHELL_TEXT = (
    "When each locality in Israel, the Golan Heights, the West Bank and the "
    "Gaza Strip was founded, and who lives there now: people, voting, money "
    "and work, housing, health, transport and place. Jewish, Arab, Druze, "
    "Bedouin and Palestinian towns, kibbutzim and moshavim, on one map.\n\n"
    "Founding year, kind of place, settlement movement, religion and "
    "population come from the CBS localities file via data.gov.il. CBS gives "
    "a year, not a date, and most Arab, Druze and Palestinian towns have no "
    "recorded founding year: many are centuries old. Years marked Wikidata, "
    "and 'founded by', come from Wikidata (CC0). Place outlines and "
    "Palestinian towns, villages and refugee camps are from OpenStreetMap "
    "(\u00a9 OpenStreetMap contributors, ODbL).\n\n"
    "The page dates its localities file when it loads, and every figure "
    "carries its own source vintage \u2014 see the data catalogue in the app. "
    "A dash means that figure is not published for that place, never zero."
)

PREVIEW = site_polish.Preview(
    title="Mapping Aliyah",
    description="When each of 1,708 localities was founded: Jewish, Arab, Druze, Bedouin "
    "and Palestinian towns, kibbutzim and moshavim in Israel, the Golan, the West Bank "
    "and Gaza.",
    url="https://mappingaliya.ziondata.link",
    shell=SHELL_TEXT,
)
