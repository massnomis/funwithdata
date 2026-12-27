"""Routers mounted by ``server.app``.

Each API is one module here with a ``router`` (an APIRouter whose prefix is its namespace):

- ``geo``: polygons and place names (this module). Mounted at /geo.
- nadlan2 (``apps/nadlan2_service/api``): its routes are ``/v1/...`` on its own app, port 8780.
  To join, copy them into ``routers/nadlan.py`` under prefix ``/nadlan/v1`` and use the shared cache.
- bus map (private ``massnomis/bus-map-prototype`` repo, live at bus2): its own
  FastAPI app, not in this repo. Porting its handlers to an APIRouter at
  prefix ``/buses`` would be work in that repo first.
- supermarket2 (``apps/supermarket2/api``): same pattern, prefix ``/supermarkets2``.

None of those is moved yet.
"""

from fastapi import APIRouter

from server.routers.geo import router as geo_router

ROUTERS: tuple[APIRouter, ...] = (geo_router,)
