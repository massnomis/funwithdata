# Changelog

All notable changes to the Supermarket Explorer. Newest first.

## Unreleased

### Fixed
- Price history: a 429 whose `Retry-After` is an HTTP date no longer crashes the fetch; the wait is parsed, capped at 10 s, and defaults to 5 s when unreadable (`over_prices.py`).
