import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type MouseEvent, type PointerEvent, type ReactNode } from 'react'
import {
  HOOD_ZOOM, SCALE, areaFill, boundsOf, boxOfPoints, featureBox, featurePath, fitView, loadOutlines, localX, localY, lonLatBox, mapHeight,
  osmTiles, overlaps, pad, panView, project, visibleBox, zoomOf, zoomView, type Geo, type View,
} from '../geo'

export type Dot = {
  lat: number
  lon: number
  color?: string
  radius?: number
  title?: string
  href?: string
}

type Props = {
  label: string
  dots?: Dot[]
  // Area outlines (town and neighbourhood shapes), each with an optional fill and tooltip.
  outlines?: boolean
  fills?: Record<string, string>
  // Extra text per area (for example a store count), shown after the area's name.
  areaNote?: Record<string, string>
  legend?: ReactNode
  height?: number
  // Draw OpenStreetMap street tiles under the map (on by default).
  tiles?: boolean
  // Clicking an area outline picks it (the page lists the same areas in a control, for keyboard use).
  onAreaClick?: (areaId: string) => void
  selectedArea?: string | null
  // Where the outlines come from (default: the town shapes).
  outlineUrl?: string
  // Frame the map on these outlines (when they are loaded), instead of on the dots.
  focusAreas?: string[]
  // Outlines without a fill are drawn as faint lines, not as dark shapes.
  quiet?: boolean
  // Frame the map on [west, south, east, north] (wins over focusAreas).
  focusBox?: number[] | null
  // Clicking a neighbourhood (shown when zoomed in) picks it. Without this, neighbourhoods only show names.
  onHoodClick?: (hood: number) => void
}

const HOODS_URL = '/api/geo/hoods'
type Feature = Geo['features'][number]
const paths = new WeakMap<Feature, string>()
function pathOf(f: Feature): string {
  let d = paths.get(f)
  if (d === undefined) paths.set(f, (d = featurePath(f.geometry)))
  return d
}

// An SVG map over street tiles: wheel, pinch, double-click and button zoom, drag to move, and
// neighbourhood outlines when close. Dots and outlines have hover titles; the list on the page
// beside the map carries the same numbers for keyboard and screen reader users.
export default function MapView({ label, dots = [], outlines = false, fills, areaNote, legend, height: fixedHeight, tiles = true, onAreaClick, selectedArea, outlineUrl = '/api/geo/areas', focusAreas, quiet = false, focusBox, onHoodClick }: Props) {
  const [geo, setGeo] = useState<Geo | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!outlines) return
    let live = true
    loadOutlines(outlineUrl)
      .then((g) => live && setGeo(g))
      .catch((e: Error) => live && setError(e.message))
    return () => {
      live = false
    }
  }, [outlines, outlineUrl])

  // The drawing size in screen pixels, so tiles and hit points match what is on screen.
  const svgRef = useRef<SVGSVGElement>(null)
  const [width, setWidth] = useState(700)
  useEffect(() => {
    const el = svgRef.current
    if (!el) return
    const observer = new ResizeObserver(([entry]) => entry.contentRect.width && setWidth(entry.contentRect.width))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  const height = fixedHeight ?? mapHeight(width)

  // What the page asks to show. Zooming and panning override it until the page asks for something else.
  const areaBox = geo && focusAreas && focusAreas.length > 0 ? boundsOf(geo, focusAreas) : null
  const target = focusBox ? pad(lonLatBox(focusBox), 0.002) : areaBox ? pad(areaBox, 1.2) : boxOfPoints(dots)
  const targetKey = [target.minX, target.maxX, target.minY, target.maxY].map((v) => v.toFixed(4)).join()
  const [moved, setMoved] = useState<{ key: string; view: View } | null>(null)
  const auto = fitView(target, width, height)
  const view = moved?.key === targetKey ? moved.view : auto
  const latest = useRef({ key: targetKey, auto, width, height })
  useEffect(() => {
    latest.current = { key: targetKey, auto, width, height }
  })
  const change = useCallback((step: (v: View) => View) => {
    setMoved((cur) => {
      const { key, auto } = latest.current
      return { key, view: step(cur?.key === key ? cur.view : auto) }
    })
  }, [setMoved])

  // Screen offset from the middle of the map.
  const offset = (clientX: number, clientY: number): [number, number] => {
    const r = svgRef.current!.getBoundingClientRect()
    return [clientX - r.left - r.width / 2, clientY - r.top - r.height / 2]
  }

  // Wheel and trackpad pinch. Attached by hand because the page must not scroll (not passive).
  useEffect(() => {
    const el = svgRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const delta = e.deltaY * (e.deltaMode === 1 ? 16 : 1)
      const at = offset(e.clientX, e.clientY)
      change((v) => zoomView(v, Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.002)), ...at))
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [change])

  // Drag to move, two fingers to pinch. A drag must not count as a click on what is under it.
  const pointers = useRef(new Map<number, { x: number; y: number }>())
  const dragged = useRef(false)
  const pointerDown = (e: PointerEvent) => {
    if (e.button !== 0) return
    if (pointers.current.size === 0) dragged.current = false
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
  }
  const pointerMove = (e: PointerEvent) => {
    const last = pointers.current.get(e.pointerId)
    if (!last) return
    const other = [...pointers.current].find(([id]) => id !== e.pointerId)?.[1]
    const dx = e.clientX - last.x
    const dy = e.clientY - last.y
    // Small wobbles during a click are not a drag.
    if (!other && !dragged.current && Math.hypot(dx, dy) < 4) return
    dragged.current = true
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.setPointerCapture(e.pointerId)
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (!other) return change((v) => panView(v, dx, dy))
    const before = Math.hypot(last.x - other.x, last.y - other.y)
    const after = Math.hypot(e.clientX - other.x, e.clientY - other.y)
    const mid = offset((e.clientX + other.x) / 2, (e.clientY + other.y) / 2)
    if (before > 0) change((v) => zoomView(panView(v, dx / 2, dy / 2), after / before, ...mid))
  }
  const pointerUp = (e: PointerEvent) => {
    pointers.current.delete(e.pointerId)
  }

  // A single click picks a place; the wait lets a double click zoom instead.
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])
  const pick = (e: MouseEvent, act: () => void) => {
    window.clearTimeout(timer.current)
    if (e.detail < 2) timer.current = window.setTimeout(act, 250)
  }

  // Arrow keys move, + and - zoom, 0 goes back: the same things the mouse does.
  const keys = (e: KeyboardEvent) => {
    const moves: Record<string, [number, number]> = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] }
    if (moves[e.key]) change((v) => panView(v, ...moves[e.key]))
    else if (e.key === '+' || e.key === '=') change((v) => zoomView(v, 2))
    else if (e.key === '-') change((v) => zoomView(v, 0.5))
    else if (e.key === '0') setMoved(null)
    else return
    e.preventDefault()
  }

  const zoom = zoomOf(view.upp)
  const close = tiles && zoom >= HOOD_ZOOM

  // Neighbourhood outlines, loaded the first time the map is close enough to show them.
  const wantHoods = close && !(outlines && outlineUrl === HOODS_URL)
  const [hoods, setHoods] = useState<Geo | null>(null)
  useEffect(() => {
    if (!wantHoods || hoods) return
    let live = true
    loadOutlines(HOODS_URL)
      .then((g) => live && setHoods(g))
      .catch(() => live && setHoods({ type: 'FeatureCollection', features: [] }))
    return () => {
      live = false
    }
  }, [wantHoods, hoods])

  // Sizes are given in screen pixels and converted to drawing units.
  const u = view.upp * SCALE
  const box = visibleBox(view, width, height)
  const seen = (features: Feature[]) => features.filter((f) => overlaps(featureBox(f), box))
  const tileList = tiles ? osmTiles(view, width, height) : []
  const shown = dots.length
  return (
    <figure className={close ? 'map close' : 'map'} role="group" aria-label={label}>
      <div className="map-frame">
        <svg
          ref={svgRef}
          viewBox={`${localX(box.minX)} ${localY(box.minY)} ${width * u} ${height * u}`}
          preserveAspectRatio="xMidYMid meet"
          style={{ height }}
          role={onAreaClick || dots.some((d) => d.href) ? 'group' : 'img'}
          aria-label={`${label}. ${shown} point${shown === 1 ? '' : 's'}. Arrow keys move, plus and minus zoom, zero resets.`}
          tabIndex={0}
          onKeyDown={keys}
          onPointerDown={pointerDown}
          onPointerMove={pointerMove}
          onPointerUp={pointerUp}
          onPointerCancel={pointerUp}
          onPointerLeave={pointerUp}
          onDoubleClick={(e) => {
            e.preventDefault()
            const at = offset(e.clientX, e.clientY)
            change((v) => zoomView(v, e.shiftKey ? 0.5 : 2, ...at))
          }}
          onClickCapture={(e) => {
            if (dragged.current) {
              e.preventDefault()
              e.stopPropagation()
            }
          }}
        >
          {tileList.length > 0 && (
            <g className="map-tiles" aria-hidden="true">
              {tileList.map((t) => (
                <image key={t.key} href={t.url} x={localX(t.x)} y={localY(t.y)} width={t.size * SCALE + 0.5 * u} height={t.size * SCALE + 0.5 * u} preserveAspectRatio="none" />
              ))}
            </g>
          )}
          {geo &&
            seen(geo.features).map((f) => (
              <path
                key={f.properties.area_id}
                d={pathOf(f)}
                {...areaFill(fills?.[f.properties.area_id], {
                  choropleth: fills !== undefined,
                  quiet,
                  tiles,
                  close,
                })}
                stroke={f.properties.area_id === selectedArea ? '#ffffff' : quiet ? '#6a6a6a' : '#3a3a3a'}
                strokeWidth={(f.properties.area_id === selectedArea ? 2.4 : 0.8) * u}
                fillRule="evenodd"
                className={onAreaClick ? 'map-area picks' : 'map-area'}
                onClick={onAreaClick ? (e) => pick(e, () => onAreaClick(f.properties.area_id)) : undefined}
              >
                <title>
                  {(f.properties.name_en || f.properties.name_he || '') +
                    (areaNote?.[f.properties.area_id] ? ` · ${areaNote[f.properties.area_id]}` : '')}
                </title>
              </path>
            ))}
          {wantHoods &&
            hoods &&
            seen(hoods.features).map((f) => (
              <path
                key={f.properties.area_id}
                d={pathOf(f)}
                fill="transparent"
                stroke={f.properties.area_id === selectedArea ? '#ffffff' : '#b58cff'}
                strokeWidth={(f.properties.area_id === selectedArea ? 2.6 : 1.1) * u}
                fillRule="evenodd"
                className={onHoodClick ? 'map-area hood picks' : 'map-area hood'}
                onClick={onHoodClick ? (e) => pick(e, () => onHoodClick(Number(f.properties.area_id.slice(2)))) : undefined}
              >
                <title>{f.properties.name_he}</title>
              </path>
            ))}
          {dots.map((d, i) => {
            const [x, y] = project(d.lon, d.lat)
            const r = (d.radius ?? 3) * u
            const circle = (
              <circle cx={localX(x)} cy={localY(y)} r={r} fill={d.color ?? '#4ccb7a'} stroke="#0b0b0b" strokeWidth={0.4 * u}>
                {d.title && <title>{d.title}</title>}
              </circle>
            )
            return d.href ? (
              <a key={i} href={d.href}>
                {circle}
              </a>
            ) : (
              <g key={i}>{circle}</g>
            )
          })}
        </svg>
        <div className="map-zoom" role="group" aria-label="Map zoom">
          <button type="button" aria-label="Zoom in" title="Zoom in" onClick={() => change((v) => zoomView(v, 2))}>+</button>
          <button type="button" aria-label="Zoom out" title="Zoom out" onClick={() => change((v) => zoomView(v, 0.5))}>−</button>
          <button type="button" aria-label="Reset view" title="Reset view" onClick={() => setMoved(null)}>⟲</button>
        </div>
      </div>
      <figcaption className="map-foot">
        {error && <span className="bad-text">Area outlines are unavailable ({error}). Points are still shown.</span>}
        {!error && geo?.available === false && (
          <span className="muted">Neighbourhood outlines are not on this server yet, so this map shades towns only. The tables hold the same figures.</span>
        )}
        {!error && outlines && !geo && <span className="muted">Loading outlines…</span>}
        {!error && geo?.provenance?.line_he && (
          <span className="muted small" lang="he" dir="rtl">{geo.provenance.line_he}</span>
        )}
        {legend}
        {tiles && (
          <a className="small" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">
            © OpenStreetMap contributors
          </a>
        )}
        <span className="muted small">Scroll, pinch or double-click to zoom; drag to move. Hover for names. The tables on this page hold the same figures.</span>
      </figcaption>
    </figure>
  )
}
