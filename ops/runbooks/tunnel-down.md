# Runbook: tunnel down (local works, public does not)

All public hostnames reach the PC through one Cloudflare tunnel, run by
the `ziondata-tunnel` user unit with a private config on the PC
(`~/.cloudflared-funwithdata/config.yml`; the tracked template and ingress
notes are in `ops/cloudflared/README.md`). This tunnel is only for the
ziondata sites — never point it at, or restart, any clinic/leahmass
tunnel from here.

## 1. Confirm it is the tunnel

```bash
curl -fsS http://127.0.0.1:8790/api/health          # local hub: should answer
curl -fsS https://ziondata.link/api/health          # public hub: failing?
systemctl --user status ziondata-tunnel --no-pager
tail -n 50 ~/run-logs/tunnel-funwithdata.log
```

- Local fails too → not (only) the tunnel: [site-down.md](site-down.md),
  or [pc-rebooted.md](pc-rebooted.md) if everything is down.
- One hostname fails publicly, others work → likely that site or its
  ingress rule, not the whole tunnel. Check that site locally first.
- Everything fails publicly with 502/503/1033-style errors → tunnel or
  the PC's internet connection.

## 2. Check the basics before restarting

```bash
ping -c 3 1.1.1.1            # PC has internet at all?
getent hosts ziondata.link   # DNS resolves from the PC?
```

If the PC has no internet, fix that first (router/ISP); the tunnel
reconnects by itself once connectivity returns. Give it a few minutes
after connectivity is back before restarting anything.

## 3. Validate config, then restart only the tunnel unit

```bash
cloudflared --config ~/.cloudflared-funwithdata/config.yml tunnel ingress validate
systemctl --user restart ziondata-tunnel
sleep 10
curl -fsS https://ziondata.link/api/health
curl -fsS https://bus.ziondata.link/_stcore/health
curl -fsS https://flights.ziondata.link/api/health
```

If `ingress validate` fails, fix the config error it names — do not
restart repeatedly against a broken config. The config and its
credentials file are private: never paste them into chat, issues, or the
repo, and keep their permissions owner-only (`chmod 600`).

## 4. Still down?

- Read the newest tunnel log lines for the actual error (auth, connection
  refused to a local port, DNS). "Connection refused" naming a local port
  means that site is down, not the tunnel.
- Check Cloudflare's status and the tunnel's health in the Cloudflare
  dashboard (Zero Trust → Networks → Tunnels) from a browser — is the
  connector shown as connected?
- If credentials were rotated or the tunnel was recreated in the
  dashboard, the PC config must be updated to match; follow
  [rotate-secret.md](rotate-secret.md) habits: update the private file,
  restart only `ziondata-tunnel`, verify publicly, then revoke the old
  credential.
- Do not "fix" an outage by exposing a site port directly to the internet
  or by weakening Cloudflare Access rules. The tunnel is the only public
  path by design.
