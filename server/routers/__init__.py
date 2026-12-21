"""Routers mounted by ``server.app``.

Each API is one module here with a ``router`` (an APIRouter whose prefix is its namespace):

- ``geo``: polygons and place names (this module). Mounted at /geo.
- nadlan2 (branch ``nadlan2``, ``service/api``): its routes are ``/v1/...`` on its own app, port 8790.
  To join, copy them into ``routers/nadlan.py`` under prefix ``/nadlan/v1`` and use the shared cache.
- bus map (branch ``feat/bus-map-prototype``, ``bus_map_prototype/server.py``): a stdlib HTTP server.
  Port the handlers to an APIRouter at prefix ``/buses``.
- supermarket2 (``~/supermarket2/api``): same pattern, prefix ``/supermarkets2``.

Nothing from those branches is moved or edited yet.
"""

from fastapi import APIRouter

from server.routers.geo import router as geo_router

ROUTERS: tuple[APIRouter, ...] = (geo_router,)
