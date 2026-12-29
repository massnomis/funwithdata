#!/usr/bin/env bash
# Install R2 off-PC backup on the PC (WSL). Idempotent. Does NOT upload:
# upload stays gated until Samuel copies the age private key to his password
# manager and creates ~/.config/ziondata/r2-upload-enabled.
set -euo pipefail
CFG_DIR="$HOME/.config/ziondata"
mkdir -p "$CFG_DIR"; chmod 700 "$CFG_DIR"

command -v age >/dev/null || { echo "installing age..."; sudo apt-get update -qq && sudo apt-get install -y -qq age; }

if [ ! -f "$CFG_DIR/age-identity.txt" ]; then
  umask 077
  age-keygen -o "$CFG_DIR/age-identity.txt" 2>/dev/null
  chmod 600 "$CFG_DIR/age-identity.txt"
  echo "age keypair generated: $CFG_DIR/age-identity.txt (private, mode 600)"
  echo "ACTION SAMUEL: copy that file's contents into your password manager."
  echo "Then: touch $CFG_DIR/r2-upload-enabled"
fi
RECIPIENT=$(grep -o 'age1[0-9a-z]*' "$CFG_DIR/age-identity.txt" | head -1 || true)
# age-keygen stores recipient in a comment line; derive if absent
[ -n "$RECIPIENT" ] || RECIPIENT=$(age-keygen -y "$CFG_DIR/age-identity.txt")

if [ ! -f "$CFG_DIR/r2-backup.env" ]; then
  umask 077
  cat > "$CFG_DIR/r2-backup.env" <<EOF
R2_ENDPOINT=https://<ACCOUNT_ID>.r2.cloudflarestorage.com
R2_BUCKET=ziondata-backups
R2_ACCESS_KEY_ID=<from Cloudflare R2 API token>
R2_SECRET_ACCESS_KEY=<from Cloudflare R2 API token>
AGE_RECIPIENT=$RECIPIENT
EOF
  chmod 600 "$CFG_DIR/r2-backup.env"
  echo "wrote template $CFG_DIR/r2-backup.env - fill endpoint + token values on the PC only"
fi

# systemd user units (weekly upload Sun 04:45, monthly drill 1st 05:30)
UNIT_DIR="$HOME/.config/systemd/user"; mkdir -p "$UNIT_DIR"
REPO_OPS="$(cd "$(dirname "$0")" && pwd)"
for u in ziondata-r2-backup.service ziondata-r2-backup.timer \
         ziondata-r2-drill.service ziondata-r2-drill.timer; do
  cp "$REPO_OPS/systemd/$u" "$UNIT_DIR/$u"  # units use %h, no substitution
done
systemctl --user daemon-reload
systemctl --user enable --now ziondata-r2-backup.timer ziondata-r2-drill.timer
echo "timers enabled. Upload gate: $([ -f "$CFG_DIR/r2-upload-enabled" ] && echo OPEN || echo CLOSED)"
