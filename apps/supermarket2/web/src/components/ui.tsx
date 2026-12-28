import { useEffect, useState, type ReactNode } from 'react'
import { listAge, priceAge } from '../lib/age'

export function Stat({ label, value, tone, hint }: { label: string; value: string; tone?: 'good' | 'bad'; hint?: string }) {
  return (
    <div className={`stat ${tone ?? ''}`}>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  )
}

export function Stats({ children }: { children: ReactNode }) {
  return <section className="stats">{children}</section>
}

export function Section({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <section className="section">
      <h2>{title}</h2>
      {note && <p className="muted small">{note}</p>}
      {children}
    </section>
  )
}

export function Notice({ tone = 'warn', children }: { tone?: 'warn' | 'error'; children: ReactNode }) {
  return (
    <div className={`notice ${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
      {children}
    </div>
  )
}

// A wait that says what is happening, and for a slow one how long it has been.
export function Loading({ what, slow }: { what: string; slow?: string }) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setSeconds((n) => n + 1), 1000)
    return () => clearInterval(id)
  }, [])
  return (
    <div className="loading">
      <p role="status">Loading {what}…</p>
      {slow && seconds >= 4 && (
        <p className="muted small">
          {slow} <span aria-hidden="true">({seconds}s so far)</span>
        </p>
      )}
      <div className="skeleton" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
    </div>
  )
}

export function Failed({ what, error, retry }: { what: string; error: Error; retry: () => void }) {
  return (
    <Notice tone="error">
      Couldn't load {what}: {error.message}{' '}
      <button type="button" className="link-button" onClick={retry}>
        Try again
      </button>
    </Notice>
  )
}

// Horizontal bars for a list of labelled values, scaled to the largest value.
export function Bars({
  rows,
  max,
  format,
}: {
  rows: { label: string; value: number; sub?: string }[]
  max?: number
  format: (v: number) => string
}) {
  const top = max ?? Math.max(1, ...rows.map((r) => r.value))
  return (
    <ul className="bars">
      {rows.map((r) => (
        <li key={r.label}>
          <div className="bar-label" dir="auto">
            {r.label}
            {r.sub && <span className="muted"> · {r.sub}</span>}
          </div>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${Math.max(2, (r.value / top) * 100)}%` }} />
          </div>
          <div className="bar-value">{format(r.value)}</div>
        </li>
      ))}
    </ul>
  )
}

// A small line chart in SVG. Points are [label, value]; labels are shown at the ends.
export function Line({
  points,
  label,
  format,
}: {
  points: { x: string; y: number }[]
  label: string
  format: (v: number) => string
}) {
  if (points.length < 2) return <p className="muted small">Not enough history to draw a line.</p>
  const w = 640
  const h = 180
  const pad = 8
  const ys = points.map((p) => p.y)
  const lo = Math.min(...ys)
  const hi = Math.max(...ys)
  const span = hi - lo || 1
  const xy = points.map((p, i) => [
    pad + (i / (points.length - 1)) * (w - 2 * pad),
    pad + (1 - (p.y - lo) / span) * (h - 2 * pad),
  ])
  const path = xy.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ')
  return (
    <figure className="line-chart">
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={label} preserveAspectRatio="none">
        <path d={path} fill="none" stroke="var(--green)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <figcaption className="small muted">
        {points[0].x} to {points[points.length - 1].x}. Lowest {format(lo)}, highest {format(hi)}, latest {format(ys[ys.length - 1])}.
      </figcaption>
    </figure>
  )
}

// The age of the prices on the page, always shown when the source fetch time is known.
export function PriceAge({ iso }: { iso: string | null | undefined }) {
  return (
    <p className="muted small" role="status">
      {priceAge(iso)}
    </p>
  )
}

// When a search's product list was collected. A list is not prices, so it
// never borrows the "Prices as of" wording above.
export function ListAge({ iso }: { iso: string | null | undefined }) {
  return (
    <p className="muted small" role="status">
      {listAge(iso)}
    </p>
  )
}

// A search nobody has collected yet is not a dead end: asking for it queued
// its collection, and the page polls until prices land.
export function NotCollected({ what, retry }: { what: string; retry: () => void }) {
  return (
    <Notice>
      <p>
        <strong>Collecting {what} now.</strong> Nobody had collected this yet, so we queued it — prices from every
        chain will appear here by themselves, usually within a minute.
      </p>
      <p>
        <button type="button" className="secondary" onClick={retry}>
          Check again
        </button>
      </p>
    </Notice>
  )
}
