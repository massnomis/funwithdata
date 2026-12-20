# Changelog

All notable changes to Stride Explorer (`buses/`). Newest first.

## Unreleased

### Changed
- Dependencies pinned to the tested versions in `requirements.txt` (streamlit 1.68.0, pandas 3.1.2, and others). Builds are now reproducible (H2).

### Security
- Shared `?trip=` links are checked before use: both places must be present, coordinates must fall inside Israel, labels are capped at 120 characters, and refused links are logged (M4).
- Busiest stations legend escapes line labels before they reach HTML (M3).
- Container runs as a non-root user (uid 10001); only `/app/data` is writable (M2).
- Container has a health check on Streamlit's `/_stcore/health` endpoint.

### Fixed
- Live map: "Moving right now" and "Typical speed" show "–" with a note when fewer than 10 buses are in view, instead of a percentage from one bus (M1).
- Live map: "1 bus on the road" (singular) instead of "1 buses" (L1).
- Test suite no longer hangs: `test_site_polish` now ends the fake ASGI connection after the body is sent (H1).
