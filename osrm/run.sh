#!/bin/sh
# Foreground OSRM foot router on 127.0.0.1:5000 (run by com.funwithdata.osrm).
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
cd "$(dirname "$0")" || exit 1
IMG=ghcr.io/project-osrm/osrm-backend@sha256:e1929ae2818226284d7ef007329098a30851c11528ab3712bc9c8d68da78278b
colima status >/dev/null 2>&1 || colima start || exit 1
docker rm -f osrm-foot >/dev/null 2>&1
exec docker run --rm --name osrm-foot -p 127.0.0.1:5000:5000 \
  -v "$PWD/data:/data:ro" "$IMG" osrm-routed --algorithm mld -t 2 /data/israel.osrm
