"""The one shared server for the ziondata sites. ``python3 -m server`` serves on 127.0.0.1:8741.

Layout: ``app.py`` builds the FastAPI app; ``routers/`` holds one module per API (``geo`` now).
Other APIs become routers here (see ``routers/__init__.py``) instead of their own servers.
"""
