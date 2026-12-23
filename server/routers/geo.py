"""The /geo router: layers, single features, point lookup and place names from geo.sqlite."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from shared.geostore import GeoStore

router = APIRouter(prefix="/geo", tags=["geo"])

# A whole layer this big is not cached in memory: it is read from the store each time.
CACHE_MAX_FEATURES = 5000


def _store(request: Request) -> GeoStore:
    return request.app.state.store


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    store = _store(request)
    if not store.exists():
        return {"ok": False, "store": str(store.path), "reason": "store missing"}
    return {"ok": True, "store": str(store.path), "layers": len(store.layers())}


@router.get("/layers")
def layers(request: Request) -> list[dict[str, Any]]:
    return _store(request).layers()


@router.get("/layer")
def layer(
    request: Request,
    name: Annotated[str, Query(min_length=1, max_length=80)],
    minx: float | None = None,
    miny: float | None = None,
    maxx: float | None = None,
    maxy: float | None = None,
    sha256: Annotated[str | None, Query(pattern=r"^[0-9a-f]{64}$")] = None,
) -> JSONResponse:
    """One layer. With ``sha256`` (the fingerprint of the caller's file), 409 when the store was
    built from a different version of it."""
    store = _store(request)
    if sha256 is not None and store.exists():
        built_from = store.digest(name)
        if built_from is not None and built_from != sha256:
            raise HTTPException(409, f"layer {name!r} was built from a different file")
    box = None
    if None not in (minx, miny, maxx, maxy):
        box = (minx, miny, maxx, maxy)
    cache = request.app.state.cache
    key = f"geo:layer:{name}"
    if box is None:
        doc = cache.get(key)
        if doc is not None:
            return JSONResponse(doc, headers={"Cache-Control": "public, max-age=300"})
    try:
        doc = store.layer(name, bbox=box)
    except ValueError as err:  # a layer name that cannot be a table name
        raise HTTPException(400, str(err)) from err
    if doc is None:
        raise HTTPException(404, f"no layer {name!r}")
    if box is None and len(doc["features"]) <= CACHE_MAX_FEATURES:
        cache.set(key, doc, ttl=300)
    return JSONResponse(doc, headers={"Cache-Control": "public, max-age=300"})


@router.get("/feature")
def feature(
    request: Request,
    layer: Annotated[str, Query(min_length=1, max_length=80)],
    id: Annotated[str, Query(min_length=1, max_length=80)],  # noqa: A002 - the URL parameter
) -> dict[str, Any]:
    try:
        found = _store(request).feature(layer, id)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    if found is None:
        raise HTTPException(404, f"no feature {id!r} in {layer!r}")
    return found


@router.get("/lookup")
def lookup(
    request: Request,
    lat: Annotated[float, Query(ge=-90, le=90)],
    lon: Annotated[float, Query(ge=-180, le=180)],
    layers: Annotated[str | None, Query(max_length=400)] = None,
) -> dict[str, Any]:
    wanted = [s for s in layers.split(",") if s] if layers else None
    try:
        hits = _store(request).lookup(lat, lon, wanted)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    return {"lat": lat, "lon": lon, "hits": hits}


@router.get("/names")
def names(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=200)],
    layer: Annotated[str | None, Query(max_length=80)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> dict[str, Any]:
    return {"q": q, "matches": _store(request).names(q, layer=layer, limit=limit)}
