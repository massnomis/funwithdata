# Hebrew and right-to-left

The rules every site here follows when it shows Hebrew.

## Rules

- **English is the default.** This is settled. A visitor sees Hebrew only after
  choosing it. The browser's language never switches the page.
- **Order of choice:** `?lang=he` or `?lang=en`, then the stored choice, then English.
- **Toggle:** a visible control reading עברית (English UI) or English (Hebrew UI).
- **Root attributes:** set `lang` and `dir` on the document root together.
- **Charts and maps stay left to right.** Their geometry, time axes and attribution
  do not mirror.
- **Numbers, times and codes** inside Hebrew go in a left-to-right isolate
  (LRI U+2066 … PDI U+2069).
- **Names of unknown direction** go in a first-strong isolate (FSI U+2068 … PDI) or
  `<bdi>`.
- **Direction only on translated content.** Never set `dir="rtl"` on a block whose
  text is English. In a mixed line, mark the Hebrew part alone with
  `lang="he" dir="rtl"`.
- **Keep existing storage keys** (`sky-lang-v1`, `nadlan-lang`, the buses session key
  `lang`), so nobody loses a saved choice.
- **Missing translation:** show the English string. Never show a key or a blank.

## Code

Python apps use `shared/i18n_core.py` (standard library only). An app whose Docker
image is built from its own folder keeps a byte-identical copy
(`apps/buses/i18n_core.py`); `shared/tests/test_i18n_core.py` fails if they differ.

Static apps (hub, planes, nadlan2, govmap) keep their inline string tables and
follow the rules above.

## Status

| App | Visible toggle | Notes |
|---|---|---|
| hub | yes | Cards, chrome and the server's fixed status notes; a project's free-text note stays as sent. |
| buses | yes | First-screen chrome, nav titles and live-map states; deeper page bodies are English. |
| planes | yes | Headings, trust line, feed age and card subtitles; live row text is English. |
| nadlan2 | yes | Hebrew phases 1–3. |
| govmap | yes | |
| flight_radar | no | Shows English and Hebrew side by side; Hebrew parts are marked. |