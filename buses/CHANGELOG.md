# Changelog

All notable changes to Stride Explorer (`buses/`). Newest first.

## Unreleased

### Changed
- Dependencies pinned to the tested versions in `requirements.txt` (streamlit 1.68.0, pandas 3.1.2, and others). Builds are now reproducible (H2).

### Security
- Container runs as a non-root user (uid 10001); only `/app/data` is writable (M2).
- Container has a health check on Streamlit's `/_stcore/health` endpoint.

### Fixed
- Test suite no longer hangs: `test_site_polish` now ends the fake ASGI connection after the body is sent (H1).
