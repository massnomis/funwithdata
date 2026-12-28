# Runbook: rotate a secret / API token

Secrets never live in git, in unit files, in chat, or in this repo. On the
PC they live in owner-only env files under `~/.config/funwithdata/`
(`osm.env`, read by the two supermarket units; `core.env`, holding the
ziondata-core URL and API token for Basket Map, buses and the sky units)
or in a service's own private config (for example the tunnel config).
Rotating the core token means changing it in core's own `.env` and in
`core.env` together, then restarting core's api and only the units that
read `core.env` — in that order, verifying `/health` on 8805 and one
core-fed page after each side, so a mismatch shows as fallback data,
not an outage. Rotation
always follows the same order: **create new → deploy new → verify →
revoke old**. Never revoke first; that turns rotation into an outage.

## 1. Create the new secret at the provider

- In the provider's dashboard, create a new token/key with the same (or
  narrower) permissions as the old one. Name it with the date so the old
  one is easy to identify later.
- Put it straight into your password manager. Do not paste it into chat,
  an issue, a commit, or a shell command that will sit in shell history
  (avoid `export TOKEN=...` typed by hand; edit the env file instead).

## 2. Update the env file on the PC

```bash
ls -l ~/.config/funwithdata/          # env files should be -rw------- (600)
cp -a ~/.config/funwithdata/osm.env ~/.config/funwithdata/osm.env.bak
chmod 600 ~/.config/funwithdata/osm.env ~/.config/funwithdata/osm.env.bak
nano ~/.config/funwithdata/osm.env    # replace the value; keep the NAME=
```

Edit only the value. If the file did not exist or was readable by others,
fix that now: `chmod 600` on the file and `chmod 700 ~/.config/funwithdata`.

## 3. Restart only the units that read it, then verify

For `osm.env` that is the two supermarket units:

```bash
systemctl --user restart ziondata-supermarkets ziondata-supermarket2
sleep 5
curl -fsS http://127.0.0.1:8730/_stcore/health
curl -fsS http://127.0.0.1:8800/api/pipeline
curl -fsS https://supermarkets.ziondata.link/_stcore/health
curl -fsS https://supermarket2.ziondata.link/api/pipeline
```

Then use the site the way a visitor would (load a page that needs the
upstream data) — a health check passing does not prove the new token is
accepted. Watch the unit logs for auth errors:
`tail -n 50 ~/run-logs/supermarkets.log ~/run-logs/supermarket2-api.log`.
Logs must never print the secret itself; if one does, treat that secret
as exposed and rotate again.

For other secrets, restart only the unit(s) named in that service's unit
file (`grep -rl 'EnvironmentFile\|env' ops/systemd/ apps/*/ops/systemd/`
shows which unit reads which file — names only, never values).

## 4. Revoke the old secret and clean up

- Back in the provider dashboard, revoke/delete the old token.
- Verify the sites still work after revocation (repeat step 3 checks).
  This proves nothing is still using the old secret.
- Delete the backup env file once verified:
  `rm ~/.config/funwithdata/osm.env.bak`
- Note the rotation date in your password manager entry.

## If a secret may have leaked

Treat it as compromised, not merely old: create the replacement, deploy
and verify as above, revoke the leaked one immediately after, and check
the provider's usage logs for activity you do not recognise. If it was
committed to git, removing it from the latest commit is not enough — it
stays in history, so rotation/revocation is the fix; history rewriting is
optional cleanup afterwards.
