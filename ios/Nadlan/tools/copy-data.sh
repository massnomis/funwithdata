#!/bin/sh
# Refresh the bundled snapshot from the nadlan2 site data. Run after
# rebuilding apps/nadlan2/data, then check the deals_through date the
# app shows (About tab) matches the site.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
src="$here/../../../apps/nadlan2/data"
for f in meta.json towns.json series.json national.json town_shapes.geojson hoods.geojson rent.json rooms.json quarters.json hood_extra.json valuation.json; do
    cp "$src/$f" "$here/../Data/$f"
done
grep -o '"deals_through": "[^"]*"' "$here/../Data/meta.json"
