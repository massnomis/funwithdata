"""Start this app so its first served page already carries the static shell.

`streamlit run app.py` serves Streamlit's bare index.html (titled
"Streamlit", no summary) until a visitor's browser opens a session and
app.py runs site_polish.apply(). Link-preview crawlers, no-JavaScript
visitors and the first hit after every restart therefore saw the bare
shell. This launcher installs the preview (preview.py) in this process
first, then hands over to Streamlit's own CLI with the same arguments, so
every page served from the start carries the title, description, shell
summary, loading line and no-JavaScript note.

Usage: python serve.py --server.address 127.0.0.1 --server.port 8760
       --server.headless true
(Arguments are passed to `streamlit run app.py` unchanged.)
"""

from __future__ import annotations

import os
import sys

import health_csp
import preview
import site_polish


def streamlit_argv(argv: list[str]) -> list[str]:
    """The `streamlit run` command line for app.py beside this file."""
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    return ["streamlit", "run", app, *argv]


def main(argv: list[str] | None = None) -> None:
    # A preview must never take the app down: if it cannot install, serve
    # the bare shell as before rather than not serving at all.
    try:
        installed = site_polish.install_preview(preview.PREVIEW)
    except Exception:  # noqa: BLE001 - same guard as site_polish.apply()
        installed = False
    if not installed:
        print(
            "Link preview/static shell off: couldn't install before Streamlit starts.",
            file=sys.stderr,
        )
    # Real /health, honest 404s and a CSP (health_csp.py). Installed
    # after the preview so it wraps it; same never-take-the-app-down guard.
    try:
        health_installed = health_csp.install()
    except Exception:  # noqa: BLE001
        health_installed = False
    if not health_installed:
        print("Health/CSP off: couldn't install before Streamlit starts.", file=sys.stderr)
    sys.argv = streamlit_argv(list(sys.argv[1:] if argv is None else argv))
    from streamlit.web import cli

    cli.main()


if __name__ == "__main__":
    main()
