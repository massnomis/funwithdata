"""Run the shared server: ``python3 -m server`` (env FW_GEO_HOST, FW_GEO_PORT, FW_GEO_DB)."""

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "server.app:app",
        host=os.environ.get("FW_GEO_HOST", "127.0.0.1"),
        port=int(os.environ.get("FW_GEO_PORT", "8741")),
        log_level=os.environ.get("FW_GEO_LOG", "info"),
    )


if __name__ == "__main__":
    main()
