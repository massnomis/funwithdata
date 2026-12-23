# Local OSRM foot router

Endpoint: http://127.0.0.1:5000 (loopback only; use 127.0.0.1, not localhost: AirPlay holds *:5000 and ::1)

    GET /route/v1/foot/{lon},{lat};{lon},{lat}?overview=full&geometries=geojson
    GET /table/v1/foot/{lon},{lat};...?sources=0&annotations=duration,distance
    GET /nearest/v1/foot/{lon},{lat}

Longitude comes first. Duration is in seconds, distance in metres.

- Restart: `launchctl kickstart -k gui/$(id -u)/com.funwithdata.osrm`
- Stop: `launchctl bootout gui/$(id -u)/com.funwithdata.osrm && docker rm -f osrm-foot`
- Start: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.funwithdata.osrm.plist`
- Logs: `~/Library/Logs/funwithdata-osrm.log`
- New extract: `./preprocess.sh file.osm.pbf`, then restart.

Source: israel-and-palestine-261006.osm.pbf, OSRM v26.11.0, foot profile, MLD. Runs in Colima (started by run.sh if down).
