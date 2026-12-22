"""Delivery for basket price alerts: ntfy push and one email address.

Both backends are off by default. A backend runs only when secrets.toml lists it in
`alerts_backends` (any of "ntfy", "email") and its settings are there. With none listed
nothing leaves the machine and `send` reports status "off".
"""

from __future__ import annotations

import logging
import smtplib
import urllib.request
from dataclasses import dataclass
from email.message import EmailMessage

log = logging.getLogger(__name__)

BACKENDS = ("ntfy", "email")
TIMEOUT_SEC = 20


@dataclass(frozen=True)
class Result:
    status: str  # "off" (nothing configured), "sent", or "failed"
    detail: str = ""


def enabled(cfg: dict) -> list[str]:
    """The configured backends, in the order listed, that this code knows about."""
    wanted = cfg.get("alerts_backends") or []
    if isinstance(wanted, str):
        wanted = [wanted]
    return [b for b in BACKENDS if b in {str(x).strip() for x in wanted}]


def _ntfy(cfg: dict, title: str, body: str) -> None:
    server = str(cfg.get("alerts_ntfy_server") or "https://ntfy.sh").rstrip("/")
    topic = str(cfg["alerts_ntfy_topic"]).strip("/")
    headers = {"Title": title.encode("ascii", "replace").decode(), "Priority": "default"}
    if cfg.get("alerts_ntfy_token"):
        headers["Authorization"] = f"Bearer {cfg['alerts_ntfy_token']}"
    req = urllib.request.Request(
        f"{server}/{topic}", data=body.encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:  # noqa: S310 (configured URL)
        if resp.status >= 300:
            raise OSError(f"ntfy answered {resp.status}")


def _email(cfg: dict, title: str, body: str) -> None:
    msg = EmailMessage()
    msg["Subject"] = title
    msg["From"] = str(cfg.get("alerts_email_from") or cfg["alerts_email_to"])
    msg["To"] = str(cfg["alerts_email_to"])
    msg.set_content(body)
    host = str(cfg["alerts_smtp_host"])
    port = int(cfg.get("alerts_smtp_port") or 587)
    if port == 465:
        smtp = smtplib.SMTP_SSL(host, port, timeout=TIMEOUT_SEC)
    else:
        smtp = smtplib.SMTP(host, port, timeout=TIMEOUT_SEC)
        smtp.starttls()
    with smtp:
        if cfg.get("alerts_smtp_user"):
            smtp.login(str(cfg["alerts_smtp_user"]), str(cfg.get("alerts_smtp_password", "")))
        smtp.send_message(msg)


_SENDERS = {"ntfy": _ntfy, "email": _email}


def send(cfg: dict, title: str, body: str) -> Result:
    """Send one digest through every configured backend. A backend that fails is
    reported; the others still run."""
    backends = enabled(cfg)
    if not backends:
        return Result("off", "no delivery backend configured")
    errors, sent = [], []
    for name in backends:
        try:
            _SENDERS[name](cfg, title, body)
            sent.append(name)
        except (OSError, KeyError, ValueError, smtplib.SMTPException) as exc:
            log.warning("alert delivery via %s failed: %s", name, exc)
            errors.append(f"{name}: {exc.__class__.__name__}")
    if sent:
        return Result("sent", ", ".join(sent) + (f" (failed: {'; '.join(errors)})" if errors else ""))
    return Result("failed", "; ".join(errors))
