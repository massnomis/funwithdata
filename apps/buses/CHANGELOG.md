# Changelog

All notable changes to Zion Transport (`buses/`). Newest first.

## Unreleased

### Added
- Busy corridors page (`/busy-corridors`) under "Plan a trip", after Route planner and Race (Transfer follows them): the top morning stop-to-stop corridors for an area and morning window, with lines, scheduled departures, frequency and a corridor score (70% frequency, 30% line choice, relative to the list), a map and a highlight picker. Scheduled timetable only, both directions combined, labelled as such. Reads bus2 `/api/corridors` when it answers with usable scheduled rows, otherwise counts the local GTFS timetable store (Stride stop-by-stop fallback for a city while it builds), and says which source served.

- Location typeahead everywhere a place is typed or picked. The planner's From/To boxes and "Show stops around" now suggest as you type — recent places, stops near you (with distance), every town and the big stations (each stop suggestion now shows its stop code), in English or Hebrew — and any other stop can be typed in full: partial words, any word order, Hebrew final letters in either form and a typo or two still find it, with an honest no-match message. The Area boxes (Live map, Busiest corridors, Busiest stations, Unusual delays) and the Transfer boarding-stop box now show Hebrew beside English so typing Hebrew filters them; area values and shared links are unchanged.

- Race page under "Plan a trip": two trips side by side, with the earlier arrival named the winner. Leaving now is judged on live-adjusted arrivals (one shared vehicle fetch for both racers, the planner's delay maths and confidence score); a fixed future start stays on the timetable and says so. Head start (handicap) with a fair-handicap suggestion, rematch (swap racers, reverse both trips, rematch now), direction on a map (route polyline per racer, arrows the way each bus travels, GTFS street shapes with an honest straight stop-to-stop fallback count, terminus and next stops in order per ride, live vehicle position and heading when it reports), in-page alerts while the tab stays open (no push), and a shareable link that carries the head start and re-judges live times when opened. Older race links still open.

### Changed
- Renamed from Stride Explorer to Zion Transport. Same address (bus.ziondata.link), pages and data sources; the upstream Open Bus Stride API credit is unchanged.

### Fixed
- Live freshness, measured against the feed on 2026-12-24 (newest ping seconds old, a typical vehicle's latest report about 1.5–2.5 min old): the live map now defaults to a 10-minute window instead of 20, widens on its own to 20/30 only when the window is empty or the newest ping is over 5 min old (with a banner stating the measured age), and counts the headline and "typically" age from vehicles heard from in the last 5 minutes, with the older tail named separately and dropped from the map past 10 minutes unless the feed looks stalled. Area and country fetches are one newest-first 15,000-row page instead of sequential 5,000-row pages; the wrong "feed normally runs 15–20 min late" wording is gone; Lines, Transfer and Planner widen the same way, and the Lines page refreshes its live section every 15 seconds like Live.

### Added
- Arrival estimate for live buses (`predict.py`): an "Expected" time on the Near me board, the Lines page's "Your stop" line and the Transfer cards, and a live distance moved on for the age of the bus's last report. On lines left out of the fit the median miss was 2.3 minutes (timetable plus lateness: 3.7).

### Fixed (final audit pass)
- Phone page menu lists all seven public pages; Unusual delays was missing (L5).
- The "Use my location" button no longer carries `aria-live`; the status line announces changes (M6).
- Reference payloads are checked row by row, so one short row is caught (M8).
- Three broad `except` clauses that silently swallowed errors now log them (M7).

### Documentation
- Audit second pass: dependency scan clean (pip-audit), all pages checked in a browser, phone-width check, contrast figures (M9, L6 added; see AUDIT.md).

### Changed
- Dependencies pinned to the tested versions in `requirements.txt` (streamlit 1.68.0, pandas 3.1.2, and others). Builds are now reproducible (H2).

### Security
- Shared `?trip=` links are checked before use: both places must be present, coordinates must fall inside Israel, labels are capped at 120 characters, and refused links are logged (M4).
- Busiest stations legend escapes line labels before they reach HTML (M3).
- Container runs as a non-root user (uid 10001); only `/app/data` is writable (M2).
- Container has a health check on Streamlit's `/_stcore/health` endpoint.

### Changed
- `MUTED` grey raised from `#5c5c5c` to `#6e6e6e`: the legend item and de-emphasised map lines now reach 3.5:1 on both backgrounds (M9).

### Fixed
- Transfer planner escapes departure text (stop names, time strings) before it reaches HTML (M3).
- Saved route and stop files are refused, with a logged error, if their first row lacks a field the tables read by name (M8).
- Unusual delays parses scheduled start times once per scan instead of once per bus (L4).
- Paged list reads drop rows that are not JSON objects and log how many, instead of passing them on (M8, partial).
- Legends have a group label, and colour swatches are hidden from screen readers because the text beside them carries the meaning (M6).
- Argument-keyed data caches are capped at 128 entries each, so memory no longer grows with every distinct line or stop viewed (M5).
- Share-link host comes only from a known list; the Host header is client-supplied (M4).
- Share-link and trip-link failures are logged instead of swallowed (M7, partial).
- Live map: "Moving right now" and "Typical speed" show "–" with a note when fewer than 10 buses are in view, instead of a percentage from one bus (M1).
- Live map: "1 bus on the road" (singular) instead of "1 buses" (L1).
- Test suite no longer hangs: `test_site_polish` now ends the fake ASGI connection after the body is sent (H1).
