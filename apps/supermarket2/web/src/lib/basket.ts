// The basket's answer and saved list, made safe to render.
type Row = Record<string, unknown>

export type BasketLine = { kind: 'product' | 'produce'; label: string; qty: number; barcodes: number[]; key?: string }

export type BasketResult = {
  items: Row[]
  typical_total: number
  missing_barcodes: number[]
  stores: Row[]
  banners: Row[]
  pairs: Row[]
  areas: Row[]
  area: string | null
  area_stores: Row[]
  hoods: Row[]
  all_hoods: Row[]
  hood: number | null
  hood_stores: Row[]
  compared_stores: number | null
  eligible_stores: number | null
  prices_as_of: string | null
  prices_newest: string | null
  undated_barcodes: number
  // Headline prices older than the stale threshold (7 days), and how many
  // compared stores are stale. Older servers omit both: treated as fresh/0.
  prices_stale: boolean
  stale_stores: number
  stale_days: number
  // False when the server is an older version that does not send places at all.
  hasPlaces: boolean
}

const list = <T>(v: unknown): T[] => (Array.isArray(v) ? (v as T[]) : [])

export function normalizeBasket(raw: unknown): BasketResult {
  const r = (raw ?? {}) as Row
  return {
    items: list(r.items),
    typical_total: Number(r.typical_total),
    missing_barcodes: list(r.missing_barcodes),
    stores: list(r.stores),
    banners: list(r.banners),
    pairs: list(r.pairs),
    areas: list(r.areas),
    area: typeof r.area === 'string' ? r.area : null,
    area_stores: list(r.area_stores),
    hoods: list(r.hoods),
    all_hoods: list(r.all_hoods),
    hood: typeof r.hood === 'number' ? r.hood : null,
    hood_stores: list(r.hood_stores),
    compared_stores: typeof r.compared_stores === 'number' ? r.compared_stores : null,
    eligible_stores: typeof r.eligible_stores === 'number' ? r.eligible_stores : null,
    prices_as_of: typeof r.prices_as_of === 'string' ? r.prices_as_of : null,
    prices_newest: typeof r.prices_newest === 'string' ? r.prices_newest : null,
    undated_barcodes: typeof r.undated_barcodes === 'number' ? r.undated_barcodes : 0,
    prices_stale: r.prices_stale === true,
    stale_stores: typeof r.stale_stores === 'number' ? r.stale_stores : 0,
    stale_days: typeof r.stale_days === 'number' ? r.stale_days : 7,
    hasPlaces: Array.isArray(r.areas),
  }
}

// No store came back at all: there is no basket to compare, so totals mean nothing.
export function nothingPriced(result: Pick<BasketResult, 'stores'>): boolean {
  return result.stores.length === 0
}

export function readBasket(saved: string | null): BasketLine[] {
  try {
    return list<BasketLine>(JSON.parse(saved ?? '[]')).filter(
      (l) => l && (l.kind === 'product' || l.kind === 'produce') && typeof l.label === 'string' && Number.isFinite(l.qty) && Array.isArray(l.barcodes),
    )
  } catch {
    return []
  }
}

// A list can travel in the address bar (?b=...): the same lines, compact, URL-safe.
// Nothing secret is in it: only what the visitor typed or picked.
export function encodeBasket(lines: BasketLine[]): string {
  const compact = lines.slice(0, 60).map((l) => [l.kind, l.label.slice(0, 120), l.qty, l.barcodes, l.key ?? ''])
  const bytes = new TextEncoder().encode(JSON.stringify(compact))
  let bin = ''
  bytes.forEach((b) => (bin += String.fromCharCode(b)))
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

export function decodeBasket(param: string | null): BasketLine[] {
  if (!param) return []
  try {
    const b64 = param.replace(/-/g, '+').replace(/_/g, '/')
    const bin = atob(b64)
    const arr = JSON.parse(new TextDecoder().decode(Uint8Array.from(bin, (c) => c.charCodeAt(0))))
    if (!Array.isArray(arr)) return []
    const rows = arr.slice(0, 60).map((r) => {
      if (!Array.isArray(r)) return null
      const barcodes = Array.isArray(r[3])
        ? r[3].map(Number).filter((n) => Number.isFinite(n) && n > 0).slice(0, 20)
        : []
      const line: Record<string, unknown> = {
        kind: r[0],
        label: typeof r[1] === 'string' ? r[1].slice(0, 120) : r[1],
        qty: Math.min(50, Math.max(0.25, Number(r[2]) || 1)),
        barcodes,
      }
      if (typeof r[4] === 'string' && r[4]) line.key = r[4].slice(0, 80)
      return line
    })
    return readBasket(JSON.stringify(rows))
  } catch {
    return []
  }
}

const BASKET_KEY = 'supermarket2.basket'

/** Add one product to the saved basket (same storage the Basket page uses). */
export function addToBasket(barcode: string, label: string): BasketLine[] {
  let lines: BasketLine[] = []
  try {
    lines = readBasket(localStorage.getItem(BASKET_KEY))
  } catch {
    lines = []
  }
  const bc = Number(barcode)
  const hit = lines.find((l) => l.kind === 'product' && l.barcodes.length === 1 && l.barcodes[0] === bc)
  if (hit) hit.qty = Math.min(50, hit.qty + 1)
  else lines.push({ kind: 'product', label: label.slice(0, 120), qty: 1, barcodes: [bc] })
  try {
    localStorage.setItem(BASKET_KEY, JSON.stringify(lines))
  } catch {
    /* basket not remembered */
  }
  return lines
}


// How many items of the list a store does not list: those are priced at the typical price.
export function missingCount(store: Row, items: number): number {
  const carried = Number(store.carried)
  // Unknown carried must never read as "lists every item".
  if (!Number.isFinite(carried) || !Number.isFinite(items)) return Math.max(0, items)
  return Math.max(0, items - carried)
}

// A price is only usable when it is a real, positive number. Missing, zero or
// negative is unknown (null), never a free basket.
export function price(v: unknown): number | null {
  if (v === null || v === undefined || v === '') return null
  const n = Number(v)
  return Number.isFinite(n) && n > 0 ? n : null
}

// Items a store prices (items[].stores counts the stores selling each one).
// The rest of the list has no current price at any store.
export function pricedCount(items: Row[]): number {
  return items.filter((i) => i.stores !== 0).length
}

// A store total is only usable when the server sent a real positive number for it.
function estTotal(row: Row): number | null {
  return price(row.est_total)
}

// Complete baskets first: stores that list every item, then the fewest missing
// (never hiding a missing count), then the cheapest, then the one listing more.
// Stale (price file over a week old, or undated) stores stay listed and
// flagged, but rank below fresh stores at the same completeness: a stale
// total must never silently win cheapest.
export function isStale(store: Row): boolean {
  return store.stale === true
}

export function rankCompleteFirst(stores: Row[], items: number): Row[] {
  return [...stores].sort((a, b) => {
    const ma = missingCount(a, items)
    const mb = missingCount(b, items)
    if (ma !== mb) return ma - mb
    if (isStale(a) !== isStale(b)) return isStale(a) ? 1 : -1
    const ta = estTotal(a)
    const tb = estTotal(b)
    if ((ta === null) !== (tb === null)) return ta === null ? 1 : -1
    if (ta !== null && tb !== null && ta !== tb) return ta - tb
    return Number(b.carried) - Number(a.carried)
  })
}

// The answer to the basket: the cheapest store that lists every item; when no store
// lists them all, the cheapest overall, with its missing count attached.
export function cheapestBasket(stores: Row[], items: number): { store: Row; missing: number; complete: boolean } | null {
  if (!Array.isArray(stores) || stores.length === 0) return null
  // Only stores with a usable total can be the answer: a store that lists
  // every item but sent no total must not hide a priced store behind it.
  const ranked = rankCompleteFirst(stores, items).filter((s) => estTotal(s) !== null)
  const complete = ranked.filter((s) => missingCount(s, items) === 0)
  const store = complete[0] ?? ranked[0]
  if (!store) return null
  const missing = missingCount(store, items)
  return { store, missing, complete: missing === 0 }
}

// The date a store row's prices were collected, when the server sends one;
// otherwise the basket-wide oldest date, which is not a date for that branch alone.
export function branchPriceDate(store: Row, fallback: string | null): string | null {
  for (const key of ['prices_as_of', 'price_date', 'price_at']) {
    const v = store[key]
    if (typeof v === 'string' && v.length > 0) return v
  }
  return fallback && fallback.length > 0 ? fallback : null
}
