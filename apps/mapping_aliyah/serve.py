"""Start Mapping Aliyah with its link preview already installed.

The systemd unit runs this instead of `streamlit run app.py` directly.
site_polish.apply() inside app.py only runs on the first visitor session,
so after a restart the served page was bare "Streamlit" (no title, shell
or link preview) until someone visited. Installing the preview here, in
the server process before Streamlit starts, closes that window; app.py
re-applies the same preview per session, which is a no-op once installed.

Usage: python serve.py [--server.address 127.0.0.1] [--server.port 8740]
Extra arguments are passed to `streamlit run app.py` unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import preview  # noqa: E402
import site_polish  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    site_polish.install_preview(preview.PREVIEW)
    from streamlit.web import cli as stcli

    app = str(Path(__file__).resolve().parent / "app.py")
    sys.argv = ["streamlit", "run", app, *(argv if argv is not None else sys.argv[1:])]
    return stcli.main()


if __name__ == "__main__":
    raise SystemExit(main())
