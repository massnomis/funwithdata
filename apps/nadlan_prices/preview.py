"""What this site says before its JavaScript runs: link preview and static shell.

Kept apart from app.py so serve.py can install it before Streamlit starts
serving. app.py only runs once a visitor's browser opens a session, so a
preview installed from app.py arrives too late for the first page served
after a restart, for link-preview crawlers, and for visitors without
JavaScript: all of them got Streamlit's bare shell, titled "Streamlit".
serve.py installs this preview first, then starts Streamlit; app.py applies
the same preview again on each session (a no-op once installed).

The shell text says what the site shows, where the figures come from and how
they are dated, in the same words the trust line, footer and About text use
after load. No date, count or figure is hardcoded here: the page dates its
release when it loads.
"""

from __future__ import annotations

import site_polish

SHELL_TEXT = (
    "What homes in Israel really sold for: average sale prices and rents by "
    "town and neighbourhood, a map, rankings, town comparison, resale deals, "
    "history since 1998, urban renewal and discounted-lottery homes.\n\n"
    "Figures are averages of declared closed sale prices and reported rents "
    "from the Israel Tax Authority (nadlan.gov.il), with resale deals as "
    "republished by over.org.il. Asking prices are not closing prices, and "
    "an average is not an appraisal. Town outlines are from OpenStreetMap "
    "contributors (ODbL), urban-renewal data from mitar.co.il (CC BY 4.0), "
    "and price indices from the Central Bureau of Statistics. Places with "
    "too few sales are shown without a figure, never guessed.\n\n"
    "The Tax Authority refreshes its figures about once a month; the page "
    "shows the release and data-as-of dates when it loads, so check the "
    "date shown with a figure. A newer main version, Nadlan 2, is at "
    "nadlan2.ziondata.link and shows medians instead of averages, so its "
    "figures will not match these. This site stays available."
)

PREVIEW = site_polish.Preview(
    title="Israel Property Prices",
    description="Home prices across Israel: map, town rankings, rents, resale deals, "
    "history since 1998, urban renewal and discounted-lottery homes.",
    url="https://nadlan.ziondata.link",
    shell=SHELL_TEXT,
)
