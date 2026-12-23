#!/bin/sh
# Rebuild the foot graph: ./preprocess.sh /path/to/extract.osm.pbf  then restart the service.
set -e
[ -f "$1" ] || { echo "usage: $0 extract.osm.pbf" >&2; exit 2; }
PBF=$1; case $PBF in /*) ;; *) PBF=$PWD/$PBF ;; esac
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH
cd "$(dirname "$0")"
IMG=ghcr.io/project-osrm/osrm-backend@sha256:e1929ae2818226284d7ef007329098a30851c11528ab3712bc9c8d68da78278b
rm -rf data.new && mkdir data.new
cp "$PBF" data.new/israel.osm.pbf
run() { docker run --rm -v "$PWD/data.new:/data" "$IMG" "$@"; }
run osrm-extract -p /opt/foot.lua /data/israel.osm.pbf
run osrm-partition /data/israel.osrm
run osrm-customize /data/israel.osrm
rm data.new/israel.osm.pbf
rm -rf data && mv data.new data
echo "done; restart: launchctl kickstart -k gui/$(id -u)/com.funwithdata.osrm"
