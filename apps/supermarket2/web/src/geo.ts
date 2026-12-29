// Map helpers: Mercator projection, zoom and pan arithmetic, outline loading and colour scales.
// Outlines and points are plain SVG; street tiles come from OpenStreetMap.

export type Ring = [number, number][]
export type Geo = {
  type: 'FeatureCollection'
  // False when the server has no outlines of this kind (neighbourhoods today):
  // the map still draws towns and points, and says so instead of erroring.
  available?: boolean
  // Where these outlines came from, as of when, in one plain-Hebrew line
  // for the map caption (town outlines only; absent on older servers).
  provenance?: { source?: string; as_of?: string | null; status?: string | null; version?: string | null; line_he?: string }
  features: {
    properties: { area_id: string; name_en?: string; name_he?: string; full_he?: string }
    geometry: { type: 'Polygon'; coordinates: Ring[] } | { type: 'MultiPolygon'; coordinates: Ring[][] }
  }[]
}

// Israel, roughly: the default view when a page has no points of its own.
export const ISRAEL = { west: 34.2, east: 35.95, south: 29.45, north: 33.35 }

// Outline sources by URL (the town shapes, or the neighbourhood shapes of a chosen town).
const outlinePromises = new Map<string, Promise<Geo>>()
export function loadOutlines(url: string): Promise<Geo> {
  let promise = outlinePromises.get(url)
  if (!promise) {
    const abort = new AbortController()
    const deadline = setTimeout(() => abort.abort(), 20000)
    promise = fetch(url, { headers: { Accept: 'application/geo+json' }, signal: abort.signal }).then((r) => {
      if (!r.ok) throw new Error(`outlines HTTP ${r.status}`)
      return r.json() as Promise<Geo>
    }).finally(() => clearTimeout(deadline))
    promise.catch(() => outlinePromises.delete(url))
    outlinePromises.set(url, promise)
  }
  return promise
}

export function loadAreas(): Promise<Geo> {
  return loadOutlines('/api/geo/areas')
}

// Mercator, in the same units as longitude/latitude scaled to a 1000-wide canvas.
export function project(lon: number, lat: number): [number, number] {
  const x = ((lon + 180) / 360) * 1000
  const rad = (lat * Math.PI) / 180
  const y = ((1 - Math.log(Math.tan(Math.PI / 4 + rad / 2)) / Math.PI) / 2) * 1000
  return [x, y]
}

// The SVG draws in "local" units: projected units moved next to Israel and scaled up. Raw projected
// values lose too much precision (in path strings and in the renderer) at street zoom.
export const SCALE = 10000
const ORIGIN = project(35, 31.5)
export const localX = (x: number) => (x - ORIGIN[0]) * SCALE
export const localY = (y: number) => (y - ORIGIN[1]) * SCALE

export function ringPath(ring: Ring): string {
  return (
    ring
      .map(([lon, lat], i) => {
        const [x, y] = project(lon, lat)
        return `${i === 0 ? 'M' : 'L'}${localX(x).toFixed(2)},${localY(y).toFixed(2)}`
      })
      .join('') + 'Z'
  )
}

export function featurePath(geometry: Geo['features'][number]['geometry']): string {
  const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates
  return polygons.map((poly) => poly.map(ringPath).join('')).join('')
}

// A view is a centre and a scale (projected units per screen pixel).
export type View = { cx: number; cy: number; upp: number }
export type Box = { minX: number; maxX: number; minY: number; maxY: number }

export const MAX_ZOOM = 19
export const MIN_ZOOM = 6
// Outlines and labels for neighbourhoods appear from this tile zoom.
export const HOOD_ZOOM = 13
export const uppAt = (zoom: number) => 1000 / (256 * 2 ** zoom)
export const zoomOf = (upp: number) => Math.log2(1000 / (256 * upp))
const clampUpp = (upp: number) => Math.min(uppAt(MIN_ZOOM), Math.max(uppAt(MAX_ZOOM), upp))

// Israel is tall and narrow: a wide, short map shows mostly the neighbours, so a wider map is also taller.
export const mapHeight = (width: number) => Math.round(Math.min(600, Math.max(420, width * 0.95)))

export function fitView(box: Box, width: number, height: number): View {
  const upp = clampUpp(Math.max((box.maxX - box.minX) / width, (box.maxY - box.minY) / height))
  return { cx: (box.minX + box.maxX) / 2, cy: (box.minY + box.maxY) / 2, upp }
}

// Zoom by `factor` (above 1 is closer), keeping the map point under screen offset (dx, dy) from the centre.
export function zoomView(view: View, factor: number, dx = 0, dy = 0): View {
  const upp = clampUpp(view.upp / factor)
  return { cx: view.cx + dx * (view.upp - upp), cy: view.cy + dy * (view.upp - upp), upp }
}

// Move by a drag of (dx, dy) screen pixels.
export function panView(view: View, dx: number, dy: number): View {
  return { cx: view.cx - dx * view.upp, cy: view.cy - dy * view.upp, upp: view.upp }
}

export function visibleBox(view: View, width: number, height: number): Box {
  const w = (width * view.upp) / 2
  const h = (height * view.upp) / 2
  return { minX: view.cx - w, maxX: view.cx + w, minY: view.cy - h, maxY: view.cy + h }
}

export const overlaps = (a: Box, b: Box) => a.minX <= b.maxX && a.maxX >= b.minX && a.minY <= b.maxY && a.maxY >= b.minY

export function lonLatBox([west, south, east, north]: number[]): Box {
  const [x0, y0] = project(west, north)
  const [x1, y1] = project(east, south)
  return { minX: x0, maxX: x1, minY: y0, maxY: y1 }
}

// Bounds in projected units, from points plus padding; falls back to Israel.
export function boxOfPoints(points: { lat: number; lon: number }[]): Box {
  if (points.length === 0) return lonLatBox([ISRAEL.west, ISRAEL.south, ISRAEL.east, ISRAEL.north])
  const xs = points.map((p) => project(p.lon, p.lat))
  const minX = Math.min(...xs.map((p) => p[0]))
  const maxX = Math.max(...xs.map((p) => p[0]))
  const minY = Math.min(...xs.map((p) => p[1]))
  const maxY = Math.max(...xs.map((p) => p[1]))
  // Units are 1000 across the world, so 1.2 is about half a degree: enough margin, not a country.
  return pad({ minX, maxX, minY, maxY }, 1.2)
}

export function pad(box: Box, least: number): Box {
  const x = Math.max(least, (box.maxX - box.minX) * 0.08)
  const y = Math.max(least, (box.maxY - box.minY) * 0.08)
  return { minX: box.minX - x, maxX: box.maxX + x, minY: box.minY - y, maxY: box.maxY + y }
}

// Colour scales. Values are fractions in [0, 1]; null is solid grey (no data).
// One canonical ramp, solid fills: green -> red. Cheap/falling green,
// dear/rising red; counts reversed (few red, many green).
export const CANONICAL_RAMP = ['#0f7a45', '#8cc63f', '#f2c14e', '#ef8a4c', '#d63b3b']
export const NO_DATA = '#8a8a8a'
const STOPS = CANONICAL_RAMP.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)))

function ramp(t: number, reverse = false): string {
  const x = Math.min(1, Math.max(0, reverse ? 1 - t : t)) * (STOPS.length - 1)
  const i = Math.min(STOPS.length - 2, Math.floor(x))
  const f = x - i
  const c = STOPS[i].map((v, k) => Math.round(v + (STOPS[i + 1][k] - v) * f))
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`
}

// Cheap (green) to dear (red) through amber; null is solid grey = no data.
export function priceColor(t: number | null): string {
  if (t === null || !Number.isFinite(t)) return NO_DATA
  return ramp(t)
}

// "How many stores": few = red, many = green.
export function countColor(t: number): string {
  return ramp(t, true)
}

// How one area outline is filled. Choropleth (the page passed fills):
// a filled area is solid green-red, a missing one is solid grey =
// no data (the legend says so). Dot map (no fills passed): unfilled
// areas are a translucent dark wash over the tiles, never opaque
// grey -- grey there would read as "no data" when the dots are the
// data. Quiet outlines stay transparent either way.
export function areaFill(
  fill: string | undefined,
  opts: { choropleth: boolean; quiet: boolean; tiles: boolean; close: boolean },
): { fill: string; fillOpacity: number } {
  if (fill !== undefined) return { fill, fillOpacity: 1 }
  if (opts.quiet) return { fill: 'transparent', fillOpacity: 1 }
  if (opts.choropleth) return { fill: NO_DATA, fillOpacity: 1 }
  return {
    fill: opts.tiles ? 'rgb(20, 20, 20)' : '#1b1b1b',
    fillOpacity: opts.close ? 0.18 : opts.tiles ? 0.55 : 1,
  }
}

// A point from a row: the placed dot when the feed gives one, else the store's own location.
export function pointOf(row: Record<string, unknown>): { lat: number; lon: number } | null {
  const pick = (a: unknown, b: unknown) => {
    const lat = Number(a)
    const lon = Number(b)
    return a !== null && a !== undefined && b !== null && b !== undefined && Number.isFinite(lat) && Number.isFinite(lon)
      ? { lat, lon }
      : null
  }
  return pick(row.dot_lat, row.dot_lon) ?? pick(row.lat, row.lon)
}

// OpenStreetMap "standard" raster tiles (they carry place and neighbourhood names), laid out in the
// same projected units as the map. A tile at zoom z covers 1000 / 2^z units.
export type Tile = { key: string; url: string; x: number; y: number; size: number }

export function osmTiles(view: View, width: number, height: number): Tile[] {
  const z = Math.min(MAX_ZOOM, Math.max(1, Math.round(zoomOf(view.upp))))
  const n = 2 ** z
  const size = 1000 / n
  const box = visibleBox(view, width, height)
  const tiles: Tile[] = []
  for (let tx = Math.max(0, Math.floor(box.minX / size)); tx <= Math.min(n - 1, Math.floor(box.maxX / size)); tx++)
    for (let ty = Math.max(0, Math.floor(box.minY / size)); ty <= Math.min(n - 1, Math.floor(box.maxY / size)); ty++)
      tiles.push({ key: `${z}/${tx}/${ty}`, url: `https://tile.openstreetmap.org/${z}/${tx}/${ty}.png`, x: tx * size, y: ty * size, size })
  return tiles
}

const boxes = new WeakMap<Geo['features'][number], Box>()
export function featureBox(f: Geo['features'][number]): Box {
  let box = boxes.get(f)
  if (!box) {
    const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates
    const points = polygons.flatMap((poly) => poly.flatMap((ring) => ring.map(([lon, lat]) => project(lon, lat))))
    box = {
      minX: Math.min(...points.map((p) => p[0])),
      maxX: Math.max(...points.map((p) => p[0])),
      minY: Math.min(...points.map((p) => p[1])),
      maxY: Math.max(...points.map((p) => p[1])),
    }
    boxes.set(f, box)
  }
  return box
}

// The bounding box (in projected units) of the outlines whose area_id is in `ids`, or null.
export function boundsOf(geo: Geo, ids: string[]): Box | null {
  const want = new Set(ids)
  const found = geo.features.filter((f) => want.has(f.properties.area_id)).map(featureBox)
  if (found.length === 0) return null
  return {
    minX: Math.min(...found.map((b) => b.minX)),
    maxX: Math.max(...found.map((b) => b.maxX)),
    minY: Math.min(...found.map((b) => b.minY)),
    maxY: Math.max(...found.map((b) => b.maxY)),
  }
}
