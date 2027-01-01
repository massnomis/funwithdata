# iOS phone installs: the one install record

This file is the **only** source of truth for which iOS builds are on Samuel's
iPhone. [`README.md`](README.md) and [`REGISTRY.md`](../REGISTRY.md) point here and
do not repeat install facts.

Nothing in this repo signs, installs or publishes an app. An entry is written only
after someone has checked the phone or Xcode. Never fill a row from memory or from
a simulator run.

Date checked: **2026-12-31**. No install fact has been verified yet, so every
field below is `UNKNOWN`.

## Format

One row per install event, newest last. The current state of an app is its latest
row. Do not delete rows; if one is wrong, add a row saying so.

| Field | Meaning |
|---|---|
| App | Bus2, BasketMap, Nadlan or SkyRadar |
| Bundle id | As in the project file (`link.ziondata.<app>`) |
| Commit | Git commit the installed build was built from (short SHA) |
| Version | Marketing version and build number |
| Installed | Date the build was put on the phone (YYYY-MM-DD) |
| Expires | Date the free-team signing lapses, as shown in Xcode or on the phone |
| Checked | Date someone looked at the phone or Xcode, and how (for example "Xcode Devices window") |

## Current state

| App | Bundle id | Commit | Version | Installed | Expires | Checked |
|---|---|---|---|---|---|---|
| Bus2 | `link.ziondata.bus2` | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN (not checked 2026-12-31) |
| BasketMap | `link.ziondata.basketmap` | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN (not checked 2026-12-31) |
| Nadlan | `link.ziondata.nadlan` | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN (not checked 2026-12-31) |
| SkyRadar | `link.ziondata.skyradar` | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN (not checked 2026-12-31) |

Which three apps go on the phone is a held decision for Samuel. No row here says a
choice was made.

## Install history

| App | Commit | Version | Installed | Expires | Checked | Note |
|---|---|---|---|---|---|---|
| (none recorded) | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | REGISTRY.md once said the iOS apps were "installed on Samuel's iPhone from his Mac", with no app, build or date. That statement is kept as unverified until a row is added here. |

## Renewal and saved items

Renewing an install is an install over the top, and deleting an app erases its saved
items. See [`README.md`](README.md#phone-installs-renewal-and-saved-items).
