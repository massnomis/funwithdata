// Typed calls to the supermarket2 API. Every value rendered is plain data; React escapes it.
import { normalizeBasket } from './lib/basket'
import { israelWhen } from './lib/age'

export type Json = Record<string, unknown>

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init: RequestInit, timeoutMs = 25000): Promise<T> {
  let r: Response
  const abort = new AbortController()
  const deadline = setTimeout(() => abort.abort(), timeoutMs)
  try {
    r = await fetch(path, { ...init, signal: abort.signal })
  } catch {
    throw new ApiError(0, 'The server did not answer in time. Check your connection and try again.')
  } finally {
    clearTimeout(deadline)
  }
  if (!r.ok) {
    let detail = `HTTP ${r.status}`
    try {
      const body = (await r.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      /* keep the status text */
    }
    throw new ApiError(r.status, detail)
  }
  return (await r.json()) as T
}

const getJson = <T,>(path: string) => request<T>(path, { headers: { Accept: 'application/json' } })

export type Overview = {
  chains: number
  live_chains: number
  stores: number
  towns: number
  pipeline_status: string
  stale_feeds: number
  live_days: number
  newest_file: string | null
}

export type SearchItem = {
  barcode: string; name: string; manufacturer: string; feeds: number
  stores?: number | null; banners?: number | null
  typical?: number | null; min?: number | null; max?: number | null
}
export type PopularItem = {
  rank: number; barcode: string; name: string; category: string | null
  stores: number; banners: number
  typical: number | null; min: number | null; max: number | null
  spread_pct: number | null
  cheapest_banner: string | null; cheapest_store: string | null; cheapest_city: string | null
}
export type HoodCost = {
  hood: number; hood_name: string; settlement: string; stores: number
  median_total: number; cheapest_total: number; vs_typical_pct: number | null
}

export type Banner = {
  banner: string
  brand: string
  stores: number
  min: number | null
  median: number | null
  max: number | null
  vs_typical: number | null
}

export type ProductStore = {
  store_id: string
  banner: string
  brand: string
  store_name: string
  city_en: string
  city_key: string
  price: number
  address?: string
}

export type Product = {
  state?: string
  note?: string
  barcode: string
  prices_as_of?: string | null
  name: string
  manufacturer: string
  stats: { typical: number; min: number; max: number; stores: number; banners: number }
  cheapest: { banner: string; store: string; city: string; price: number }
  banners: Banner[]
  stores: ProductStore[]
  source?: string
}

export type DealFilters = { minOff: number; kind: string; area: string | null; hood: number | null; q: string; sort: string; maxAge: string; offset: number; limit: number }

export type Deal = {
  store_id: string
  dot_lat?: number | null
  dot_lon?: number | null
  lat?: number | null
  lon?: number | null
  barcode: string
  name: string
  name_en: string
  category: string
  price: number
  typical: number
  off: number
  save: number
  banner: string
  store_name: string
  city_en: string
  city: string
  unit: string
  kind: string
  updated: string | null
}

// A town or neighbourhood that can be picked. `bbox` is [west, south, east, north].
export type Place = {
  kind: 'town' | 'hood'
  area_id: string | null
  hood: number | null
  name: string
  name_he: string
  town: string
  town_en: string
  stores: number
  bbox: number[]
}

export type IndexRow = {
  banner: string
  brand: string
  items: number
  stores: number
  index: number
  vs_typical: number
}

export type Brand = {
  brand: string
  stores: number
  banners: number
  cities: number
  per_store: number
  last_update: string | null
  live: boolean
}

export type Feed = {
  banner: string
  status: string
  hours: number | null
  last_update: string | null
  stores: number
  listings_now: number
  price_rows: number
  promo_rows: number
}

export type StoreRow = {
  store_id: string
  banner: string
  brand: string
  store_name: string
  address: string
  city: string
  city_en: string
  postal: number | null
  store_number: number | null
  lat: number | null
  lon: number | null
  last_seen: string | null
  location_how: string
}

export type WholesaleItem = { product_id: number; item: string; variety: string; grade: string; basis: string; price: number; change: number; vs_year: number; name: string; key: string; category: string }

export type StoreFilters = { town?: string; brand?: string; q?: string; area?: string | null; hood?: number | null }

function storeQuery(f: StoreFilters): URLSearchParams {
  const qs = new URLSearchParams()
  if (f.town) qs.set('town', f.town)
  if (f.brand) qs.set('brand', f.brand)
  if (f.q) qs.set('q', f.q)
  if (f.area) qs.set('area', f.area)
  if (f.hood !== null && f.hood !== undefined) qs.set('hood', String(f.hood))
  return qs
}

export const api = {
  overview: () => getJson<Overview>('/api/overview'),
  // `offset` comes back only from servers that can page; older ones always send the first 60.
  search: (q: string, offset = 0) =>
    getJson<{ state?: string; note?: string; query: string; count: number; offset?: number; results: SearchItem[]; source?: string; results_as_of?: string | null; prices_as_of?: string | null }>(
      `/api/search?q=${encodeURIComponent(q)}${offset ? `&offset=${offset}` : ''}`,
    ),
  product: (barcode: string) => getJson<Product>(`/api/products/${encodeURIComponent(barcode)}`),
  popular: (limit = 100, category?: string) =>
    getJson<{ count: number; items: PopularItem[]; categories: string[]; prices_as_of: string | null; note: string }>(
      `/api/popular?limit=${limit}${category ? `&category=${encodeURIComponent(category)}` : ''}`,
    ),
  neighbourhoods: (items = 20) =>
    getJson<{
      ready: boolean; items: PopularItem[]; item_count: number; typical_total: number
      hoods: HoodCost[]; hood_count: number; stores_unmapped: number
      prices_as_of: string | null; note: string
    }>(`/api/neighbourhoods?items=${items}`),
  productDeals: (barcode: string) =>
    getJson<{ deals: Json[] }>(`/api/products/${encodeURIComponent(barcode)}/deals`),
  storePrice: (storeId: string, barcode: string) =>
    getJson<Json>(`/api/stores/${encodeURIComponent(storeId)}/price?barcode=${encodeURIComponent(barcode)}`),
  index: (minStores: number) =>
    getJson<{ count: number; rows: IndexRow[] }>(`/api/index?min_stores=${minStores}`),
  places: () => getJson<{ places: Place[] }>('/api/places'),
  deals: (f: DealFilters) => {
    const qs = new URLSearchParams({ min_off: String(f.minOff), kind: f.kind, limit: String(f.limit), offset: String(f.offset) })
    if (f.area) qs.set('area', f.area)
    if (f.hood !== null) qs.set('hood', String(f.hood))
    if (f.q) qs.set('q', f.q)
    if (f.sort) qs.set('sort', f.sort)
    if (f.maxAge) qs.set('max_age_days', f.maxAge)
    return getJson<{ count: number; offset?: number; deals: Deal[] }>(`/api/deals?${qs.toString()}`)
  },
  brands: () => getJson<{ count: number; live_days: number; brands: Brand[] }>('/api/brands'),
  brand: (name: string) =>
    getJson<{
      brand: string
      stores: number
      banners_count: number
      towns_count: number
      per_store: number
      last_update: string | null
      live: boolean
      banners: Json[]
      towns: { area: string; stores: number; places: string; lat: number | null; lon: number | null }[]
      staples_index: IndexRow[]
      warnings: string[]
    }>(`/api/brands/${encodeURIComponent(name)}`),
  stores: (params: StoreFilters) => {
    const qs = storeQuery(params)
    return getJson<{
      // Present when the server could limit the list to the chosen place.
      placed?: boolean
      count: number
      towns_count: number
      chains_count: number
      banners_count: number
      town_options: { city: string; city_en: string; count: number }[]
      by_banner: { banner: string; stores: number }[]
      stores: StoreRow[]
      truncated: boolean
    }>(`/api/stores?${qs.toString()}`)
  },
  meat: (aisle: string) =>
    getJson<{
      aisle: string
      aisles: { key: string; label: string }[]
      products_count: number
      min_products?: number
      generated_at?: string
      prices_as_of?: string | null
      refreshing?: boolean
      partial?: boolean
      not_collected?: string[]
      banners: Json[]
      products: Json[]
      towns: Json[]
    }>(`/api/meat?aisle=${encodeURIComponent(aisle)}`),
  assortment: () =>
    getJson<
      | { ready: false; message: string }
      | {
          ready: true
          prices_as_of: string | null
          items_compared: number | null
          banners_profiled: number
          stores_profiled: number
          min_profile_stores: number
          tiers: Record<string, number>
          tier_rules: { discount_at: number; premium_at: number }
          has_store_prices: boolean
          differences: string[]
          banners: (Json & { banner: string; ranked: boolean })[]
          aisles: string[]
          grid: { banner: string; cells: Record<string, number | null> }[]
          stores: Json[]
          map: Json[]
        }
    >('/api/assortment'),
  wholesale: () =>
    getJson<
      | { ready: false; message: string }
      | {
          ready: true
          survey_date: string | null
          items: number
          up: number
          down: number
          latest: WholesaleItem[]
          movers_up: WholesaleItem[]
          movers_down: WholesaleItem[]
          index: { date: string; index: number; products: number }[]
          markup: Json[]
        }
    >('/api/wholesale'),
  wholesaleHistory: (productId: number) =>
    getJson<{ points: Json[] }>(`/api/wholesale/${productId}/history?period=monthly`),
  season: (kind: string) =>
    getJson<
      | { ready: false; building: boolean; message: string }
      | {
          ready: true
          prices_as_of: string | null
          month: string
          kind: string
          cheapest_kg: Json | null
          biggest_drop: Json | null
          falling_count: number
          items: Json[] & { key: string; item: string; typical: number; basis: string; months: string[] }[]
        }
    >(`/api/season?kind=${kind}`),
  seasonItem: (key: string) =>
    getJson<{
      prices_as_of: string | null
      item: Json & { key: string; item: string; emoji: string }
      history: { date: string; typical: number; cheapest_chain: string; stores: number }[]
      brands: Json[]
      varieties: Json[]
      map: Json[]
    }>(`/api/season/${encodeURIComponent(key)}`),
  exotic: () =>
    getJson<
      | { ready: false; message: string }
      | {
          ready: true
          prices_as_of: string | null
          wholesale_as_of: string | null
          fruits_priced: number
          fruits_total: number
          not_priced: Json[]
          stores_selling: number
          lineup: Json[] & { key: string; item: string; priced: boolean; typical: number; basis: string }[]
          markups: Json[] & { key: string; markup: number; wholesale: number; shelf: number; basis: string }[]
          chains: Json[]
        }
    >('/api/exotic'),
  exoticItem: (key: string) =>
    getJson<{ key: string; prices_as_of: string | null; chains: Json[]; stores: Json[]; map: Json[] }>(`/api/exotic/${encodeURIComponent(key)}`),
  basket: (
    items: { kind: string; label: string; qty: number; barcodes: number[]; key?: string }[],
    area?: string | null,
    hood?: number | null,
  ) =>
    request<unknown>('/api/basket', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ items, area: area ?? null, hood: hood ?? null }),
    }, 90000).then(normalizeBasket),
  shelfSearch: (q: string) =>
    getJson<{ query: string; items: Json[] }>(`/api/history/shelf/search?q=${encodeURIComponent(q)}`),
  shelfHistory: (code: string) =>
    getJson<{
      item_code: string
      truncated: boolean
      current: Json[]
      steps: Json[] & { chain: string; date: string; price: number; band: string }[]
      record_start: string | null
      promotions: Json[]
    }>(`/api/history/shelf/${encodeURIComponent(code)}`),
  staples: () => getJson<{ items: { barcode: string; label: string; emoji: string }[] }>('/api/history/staples'),
  popularHistory: () =>
    getJson<{ items: PopularItem[] }>('/api/history/popular?limit=100'),
  stapleHistory: (barcode: string) =>
    getJson<{ barcode: string; points: Json[]; stores_now: number; error: string | null }>(
      `/api/history/staples/${encodeURIComponent(barcode)}`,
    ),
  mapStores: (f: StoreFilters) => {
    const qs = storeQuery(f)
    return getJson<{ count: number; points: { id: string; lat: number; lon: number; banner: string; brand: string }[] }>(
      `/api/map/stores?${qs.toString()}`,
    )
  },
  mapAreas: (f: StoreFilters) => {
    const qs = storeQuery(f)
    return getJson<{ max: number; areas: { area_id: string; stores: number }[] }>(`/api/map/areas?${qs.toString()}`)
  },
  pipeline: () =>
    getJson<{
      status: string
      newest_file: string | null
      last_processed: string | null
      total_chains: number
      counts: Record<string, number>
      live_days: number
      totals: { price_rows: number; listings_now: number; promo_rows: number; stores: number }
      feeds: Feed[]
      stale: Json[]
      files_per_hour: Json[]
      rows_per_hour: Json[]
      timeline_errors: string[]
    }>('/api/pipeline'),
}

const shekel = new Intl.NumberFormat('he-IL', { style: 'currency', currency: 'ILS' })
export const money = (v: number | null | undefined) =>
  v === null || v === undefined || !Number.isFinite(v) ? '—' : shekel.format(v)
export const pct = (v: number | null | undefined) =>
  v === null || v === undefined || !Number.isFinite(v) ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(1)}%`
export const count = (v: number | null | undefined) =>
  v === null || v === undefined ? '—' : v.toLocaleString('en')
// Collection/file times read in Israel time, labelled — see lib/age.
export const when = (iso: string | null | undefined) => israelWhen(iso) ?? '—'

export const notCollected = (error: Error) => error.message.startsWith('Not collected yet')
