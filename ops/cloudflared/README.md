# Cloudflare tunnel: Sky Radar API route

The real tunnel config and credentials are private and stay on the PC:

```
~/.cloudflared-funwithdata/config.yml
~/.cloudflared-funwithdata/funwithdata.json
```

Never commit either file. [`flights-api.example.yml`](flights-api.example.yml) is a
credential-free example of the two `flights.ziondata.link` ingress rules with the new
`/api/` rule first.

Cloudflare Tunnel checks ingress rules in order and uses the first match. The
`path: ^/api/` rule must come **before** the existing hostname-only Streamlit rule.
Then `/api/live`, `/api/world`, `/api/board` and `/api/health` go to the API on
`127.0.0.1:8765`, while `/`, `/_stcore/*` and every other path on that hostname still
go to Streamlit on `127.0.0.1:8770` unchanged.

## Go live (on the PC)

1. Start the API unit and install the updated health units (after this change is on
   `main` and the checkout is updated as usual):

```bash
cd ~/funwithdata
cp ops/systemd/ziondata-flights-api.service ops/systemd/ziondata-health.service ops/systemd/ziondata-health.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ziondata-flights-api.service
systemctl --user restart ziondata-health.timer
curl -fsS http://127.0.0.1:8765/api/health
```

The last command must print `{"ok": true}`.

2. Back up the private tunnel config:

```bash
cd ~
STAMP=$(date +%Y%m%d-%H%M%S)
cp -p .cloudflared-funwithdata/config.yml ".cloudflared-funwithdata/config.yml.bak-$STAMP-before-flights-api"
echo "$STAMP"
```

Keep that backup name; it is the undo copy.

3. Edit `~/.cloudflared-funwithdata/config.yml` and insert this rule immediately
   **before** the existing `flights.ziondata.link` rule. Do not change the existing
   flights rule or any other hostname:

```yaml
  - hostname: flights.ziondata.link
    path: ^/api/
    service: http://127.0.0.1:8765
```

4. Validate and check the matched rules:

```bash
cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel ingress validate
cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel ingress rule https://flights.ziondata.link/api/health
cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel ingress rule https://flights.ziondata.link/_stcore/health
```

`validate` must say `OK`. The first `ingress rule` must match
`service: http://127.0.0.1:8765`; the second must match the existing
`http://localhost:8770` (or `127.0.0.1:8770`) Streamlit service.

5. Reload the tunnel and check both paths:

```bash
systemctl --user restart ziondata-tunnel
curl -fsS https://flights.ziondata.link/_stcore/health
curl -fsS https://flights.ziondata.link/api/health
```

`/_stcore/health` must still answer `ok`; `/api/health` must answer `{"ok": true}`.
The hourly health check now checks both the local API and its public `/api/health` path.

## Undo

1. Restore the tunnel backup and check that `/api/` matches the old Streamlit rule
   again:

```bash
cp -p ~/.cloudflared-funwithdata/config.yml.bak-<STAMP>-before-flights-api ~/.cloudflared-funwithdata/config.yml
cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel ingress validate
cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel ingress rule https://flights.ziondata.link/api/health
systemctl --user restart ziondata-tunnel
curl -fsS https://flights.ziondata.link/_stcore/health
```

Replace `<STAMP>` with the value printed in go-live step 2. After undo, `ingress rule`
for `/api/health` must match the old hostname-only flights rule (Streamlit on 8770),
and `/_stcore/health` must still answer `ok`.

2. Stop and remove the API unit so nothing restarts it:

```bash
systemctl --user disable --now ziondata-flights-api.service
rm -f ~/.config/systemd/user/ziondata-flights-api.service
```

3. Remove the API from the health checks by reverting this change in the checkout
   (`git -C ~/funwithdata revert <merge-or-squash-commit>`), then copy the reverted
   health units back and reload systemd:

```bash
cp ~/funwithdata/ops/systemd/ziondata-health.service ~/funwithdata/ops/systemd/ziondata-health.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user restart ziondata-health.timer
```

If the API was never added to the health units, skip step 3. The private tunnel
config and credentials were never in git; restoring the backup is the complete
tunnel undo.
