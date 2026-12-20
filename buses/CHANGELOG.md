# Changelog

All notable changes to Stride Explorer (`buses/`). Newest first.

## Unreleased

### Changed
- Dependencies pinned to the tested versions in `requirements.txt` (streamlit 1.68.0, pandas 3.1.2, and others). Builds are now reproducible (H2).

### Fixed
- Test suite no longer hangs: `test_site_polish` now ends the fake ASGI connection after the body is sent (H1).
