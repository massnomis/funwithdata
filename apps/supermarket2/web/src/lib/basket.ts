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
  undated_barcodes: number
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
    undated_barcodes: typeof r.undated_barcodes === 'number' ? r.undated_barcodes : 0,
    hasPlaces: Array.isArray(r.areas),
  }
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
