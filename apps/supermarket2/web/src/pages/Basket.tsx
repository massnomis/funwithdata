import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { Failed, Loading, NotCollected, Notice, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import PlaceBar from '../components/PlaceBar'
import {
  branchPriceDate,
  cheapestBasket,
  decodeBasket,
  encodeBasket,
  missingCount,
  nothingPriced,
  isStale, rankCompleteFirst,
  pricedCount,
  readBasket,
  type BasketLine,
  type BasketResult as Result,
} from '../lib/basket'
import { useAsync } from '../lib/useAsync'
import { usePlaceParam } from '../lib/place'
import { api, count, money, notCollected, when, type Json } from '../api'
import MapView from '../components/MapView'
import { findHood, usePlaces } from '../places'
import { pointOf, priceColor } from '../geo'
import { priceAge, priceRange } from '../lib/age'

const STORAGE = 'supermarket2.basket'

function load(): BasketLine[] {
  try {
    return readBasket(localStorage.getItem(STORAGE))
  } catch {
    return []
  }
}

// A shared link (?b=...) carries its own list; the visitor's saved list is left alone.
function initial(): { lines: BasketLine[]; shared: boolean } {
  const b = new URLSearchParams(window.location.search).get('b')
  if (b) {
    const lines = decodeBasket(b)
    if (lines.length > 0) return { lines, shared: true }
  }
  return { lines: load(), shared: false }
}

export default function Basket() {
  const [start] = useState(initial)
  const [lines, setLines] = useState<BasketLine[]>(start.lines)
  const [fromLink, setFromLink] = useState(start.shared)
  const [query, setQuery] = useState('')
  const [term, setTerm] = useState('')
  const [asked, setAsked] = useState(start.shared ? 1 : 0)
  const [shareUrl, setShareUrl] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)
  const { area, hood, set: setPlace } = usePlaceParam()
  const places = usePlaces()

  useEffect(() => {
    if (fromLink) return
    try {
      localStorage.setItem(STORAGE, JSON.stringify(lines))
    } catch {
      /* the list still works for this visit */
    }
  }, [lines, fromLink])

  useEffect(() => {
    const id = setTimeout(() => setTerm(query.trim()), 300)
    return () => clearTimeout(id)
  }, [query])

  const produce = useAsync('produce', () => api.season('both'))
  const produceItems = produce.data?.ready ? produce.data.items.map((i) => ({ key: String(i.key), item: String(i.item) })) : []
  const search = useAsync(term.length >= 2 && !/^\d{8,14}$/.test(term) ? term : null, () => api.search(term))
  const found = query.trim() === term ? (search.data?.results.slice(0, 8) ?? []) : []

  // Prices the basket at every store. Once asked, it follows the list and the chosen place.
  const comparison = useAsync(asked && lines.length > 0 ? JSON.stringify([asked, lines, area, hood]) : null, () => api.basket(lines, area, hood))
  const result = comparison.data
  const busy = comparison.loading

  const add = (line: BasketLine) => {
    setAsked(0)
    setShareUrl(null)
    setFromLink(false)
    setLines((cur) => [...cur, line])
  }
  const setQty = (i: number, qty: number) => {
    setAsked(0)
    setShareUrl(null)
    setFromLink(false)
    setLines((cur) => cur.map((l, j) => (j === i ? { ...l, qty } : l)))
  }
  const remove = (i: number) => {
    setAsked(0)
    setShareUrl(null)
    setFromLink(false)
    setLines((cur) => cur.filter((_, j) => j !== i))
  }
  const compare = () => setAsked((n) => n + 1)
  // The list lives in the address bar: same page, same place, with ?b= carrying the items.
  const share = () => {
    const params = new URLSearchParams(window.location.search)
    params.set('b', encodeBasket(lines))
    const url = `${window.location.origin}${window.location.pathname}?${params.toString()}`
    setShareUrl(url)
    setCopied(false)
    navigator.clipboard?.writeText(url).then(
      () => setCopied(true),
      () => {
        /* no clipboard: the link is still shown to copy by hand */
      },
    )
  }
  const choose = (pickArea: string | null, pickHood: number | null) => setPlace(pickArea, pickHood)

  const totalItems = lines.reduce((n, l) => n + l.qty, 0)

  return (
    <>
      <h1 className="page-title">Basket</h1>
      <p className="lede">
        Build a shopping list and see what it costs at every store. Items you don't find at a store are estimated at the
        typical price, so stores that list less don't look cheaper by default. Items no store prices are left out.
      </p>

      <PlaceBar />

      <Section title="Add products">
        <div className="controls">
          <label className="grow">
            Search by name
            <input type="search" dir="auto" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Product name" />
          </label>
        </div>
        {search.loading && <p className="muted small" role="status">Searching…</p>}
        {search.error && (notCollected(search.error) ? <NotCollected what={`prices for “${term}”`} retry={search.retry} /> : <Failed what="matches" error={search.error} retry={search.retry} />)}
        {search.data && search.data.results.length === 0 && query.trim() === term && <p className="empty">Nothing found for “{term}”.</p>}
        {found.length > 0 && (
          <ul className="plain">
            {found.map((f) => (
              <li key={f.barcode}>
                <button
                  type="button"
                  className="link-button"
                  onClick={() => {
                    add({ kind: 'product', label: f.name, qty: 1, barcodes: [Number(f.barcode)] })
                    setQuery('')
                    setTerm('')
                  }}
                >
                  + <span dir="auto">{f.name}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
        {produceItems.length > 0 && (
          <>
            <h3>Fruit and vegetables</h3>
            <div className="chips">
              {produceItems.slice(0, 40).map((p) => (
                <button
                  key={p.key}
                  type="button"
                  className="chip"
                  onClick={() => add({ kind: 'produce', label: p.item, qty: 1, barcodes: [], key: p.key })}
                >
                  + {p.item}
                </button>
              ))}
            </div>
          </>
        )}
      </Section>

      <Section title={`Your list (${lines.length} items, ${count(totalItems)} units)`}>
        {lines.length === 0 ? (
          <p className="muted">Nothing yet. Add products above, or <Link to="/search">search prices</Link> first.</p>
        ) : (
          <div className="table-wrap" role="region" aria-label="Basket items" tabIndex={0}>
          <table>
            <thead>
              <tr>
                <th scope="col">Item</th>
                <th scope="col">Qty</th>
                <th scope="col"><span className="visually-hidden">Remove</span></th>
              </tr>
            </thead>
            <tbody>
              {lines.map((l, i) => (
                <tr key={`${l.label}-${i}`}>
                  <th scope="row" dir="auto">{l.label} <span className="muted small">{l.kind === 'produce' ? '/kg or unit' : ''}</span></th>
                  <td>
                    <label className="visually-hidden" htmlFor={`qty-${i}`}>Quantity for {l.label}</label>
                    <input
                      id={`qty-${i}`}
                      type="number"
                      min={0.25}
                      max={50}
                      step={0.25}
                      value={l.qty}
                      onChange={(e) => setQty(i, Math.min(50, Math.max(0.25, Number(e.target.value) || 1)))}
                      className="qty"
                    />
                  </td>
                  <td>
                    <button type="button" className="link-button" onClick={() => remove(i)}>Remove</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
        )}
        <div className="controls">
          <button type="button" className="primary" disabled={lines.length === 0 || busy} onClick={compare}>
            {busy ? 'Comparing…' : 'Compare at every store'}
          </button>
          <button type="button" className="secondary" disabled={lines.length === 0} onClick={share}>
            Share this list
          </button>
        </div>
        {!fromLink && (
          <p className="muted small">
            Your list is saved in this browser, not in an account. Comparing sends its items to Basket Map to price
            them, and a share link carries the list in the link itself.
          </p>
        )}
        {fromLink && <p className="muted small">This list came from a link. It is not saved in this browser until you change it.</p>}
        {shareUrl && (
          <div className="controls">
            <label className="grow">
              Link to this list (no account needed; anyone with the link sees this list)
              <input
                type="text"
                readOnly
                dir="ltr"
                value={shareUrl}
                onFocus={(e) => e.currentTarget.select()}
              />
            </label>
            <span className="small" role="status">{copied ? 'Copied to the clipboard.' : 'Copy the link to share it.'}</span>
          </div>
        )}
      </Section>

      {comparison.error && <Failed what="the comparison" error={comparison.error} retry={comparison.retry} />}
      {busy && <Loading what="prices for every store" slow="A new list is priced at every store." />}
      {result && (
        <Results
          result={result}
          lines={lines}
          onPickArea={(id) => choose(id, null)}
          onPickHood={(h) => choose(area, h)}
          onPickHoodOf={(a, h) => choose(a, h)}
          onPickHoodOnMap={(h) => {
            const found = findHood(places, h)
            if (found?.area_id) choose(found.area_id, h)
          }}
        />
      )}
    </>
  )
}

function Results({
  result,
  lines,
  onPickArea,
  onPickHood,
  onPickHoodOf,
  onPickHoodOnMap,
}: {
  result: Result
  lines: BasketLine[]
  onPickArea: (area: string | null) => void
  onPickHood: (hood: number | null) => void
  onPickHoodOf: (area: string, hood: number) => void
  onPickHoodOnMap: (hood: number) => void
}) {
  const chosen = result.area ? result.areas.find((a) => String(a.area_id) === result.area) : undefined
  const chosenName = chosen ? String(chosen.city_en || chosen.city || result.area) : ''
  // The gate below still uses the full item count: an unpriced item blocks any "cheapest" claim.
  const answer = cheapestBasket(result.stores, result.items.length)
  const best = answer ? (answer.store as Json) : undefined
  // Visitor-facing counts use priced items; unpriced ones have no current price at any store.
  const priced = pricedCount(result.items)
  const unpriced = result.items.length - priced
  const undated = Math.max(0, result.undated_barcodes - unpriced)
  const pricedMissing = answer ? Math.max(0, priced - Number(answer.store.carried)) : 0
  const unpricedNoun = unpriced === 1 ? 'item has' : 'items have'
  const unpricedVerb = unpriced === 1 ? 'is' : 'are'
  const hoodRow = result.hood !== null ? result.hoods.find((h) => Number(h.hood) === result.hood) : undefined
  const hoodName = hoodRow ? String(hoodRow.hood_name || '') : ''
  const listed = result.hood !== null ? result.hood_stores : result.area_stores
  const listTitle =
    result.hood !== null ? `Stores in ${hoodName || 'this neighbourhood'}, ${chosenName}` : `Stores in ${chosenName}`
  const hoodView = result.area !== null && result.hoods.length > 0
  return (
    <>
      {answer && (
        <p className="answer" role="status">
          <strong>
            {answer.complete ? 'Cheapest basket that lists every item, among the stores shown' : 'Cheapest basket among the stores shown'}: {money(Number(answer.store.est_total))}
          </strong>{' '}
          at {String(answer.store.banner)}, {String(answer.store.store_name)}.{' '}
          {answer.complete
            ? `It lists all ${count(priced)} priced items of your list.`
            : `It lists ${count(Number(answer.store.carried))} of ${count(priced)} priced items; ${count(pricedMissing)} missing ${
                pricedMissing === 1 ? 'is' : 'are'
              } estimated at the typical price.`}{' '}
          {unpriced > 0 &&
            `${count(unpriced)} ${unpricedNoun} no current price at any store and ${unpricedVerb} left out; this is not a store gap.`}{' '}
          {lines.some((l) => l.kind === 'product') ? 'Promotion conditions are shown separately and are not in the total.' : ''}{' '}
          <strong>Prices as of {result.prices_as_of ? when(result.prices_as_of) : 'date not published'}</strong>{' '}
          {priceAge(result.prices_as_of)} {priceRange(result.prices_as_of, result.prices_newest)}
        </p>
      )}
      {result.prices_stale && (
        <Notice>
          Stale prices: the cheapest basket above rests on a price file more than {result.stale_days} days old
          {result.prices_as_of ? ` (as of ${when(result.prices_as_of)})` : ''}. Shelf prices may have changed since.
          {result.stale_stores > 0 &&
            ` ${count(result.stale_stores)} compared store(s) are stale; they stay listed, flagged, below fresh stores.`}
        </Notice>
      )}
      {nothingPriced(result) && (
        <Notice>
          No store could be priced for this list. Try removing an item, or add a different product and compare again.
        </Notice>
      )}
      <Stats>
        <Stat label="Typical total" value={result.typical_total > 0 ? money(result.typical_total) : '—'} hint="Median price for each item" />
        {best && (
          <Stat
            label="Cheapest basket"
            value={money(Number(best.est_total))}
            tone="good"
            hint={`${String(best.banner)}, ${String(best.store_name)} · ${
              answer && answer.complete
                ? 'lists every item'
                : `lists ${count(Number(best.carried))} of ${count(priced)}; ${count(pricedMissing)} estimated`
            }`}
          />
        )}
        <Stat label="Items priced" value={count(priced)} />
        {result.compared_stores !== null && (
          <Stat
            label="Stores compared"
            value={count(result.compared_stores)}
            hint={
              result.eligible_stores !== null && result.eligible_stores < result.compared_stores
                ? `${count(result.eligible_stores)} carry most of the list and can headline as cheapest`
                : undefined
            }
          />
        )}
      </Stats>
      <p className="muted small" role="status">
        {!answer && `${priceAge(result.prices_as_of)} `}
        {undated > 0 && ` ${count(undated)} item(s) have no collection date.`}{' '}
        Shelf prices for pickup; delivery fees are not in the price data.
      </p>
      <p className="small muted">
        Source: Open Israeli Supermarkets chain price feeds, collected by the Supermarket Explorer app · Prices as of:{' '}
        {result.prices_as_of ? when(result.prices_as_of) : 'collection time not published'} (oldest price behind the cheapest basket above,
        not a date for each branch) · Coverage:{' '}
        {count(result.compared_stores ?? result.stores.length)} stores compared · Caveat: an item a store does not list is
        estimated at the typical price, items no store prices are left out, and promotions at the till are not included.
      </p>
      {result.missing_barcodes.length > 0 && (
        <Notice>No current price for {result.missing_barcodes.length} barcode(s): they are left out of the totals.</Notice>
      )}
      {!result.hasPlaces && <Notice>This server is an older version: it compares stores but can't break the totals down by town or neighbourhood.</Notice>}
      {lines.some((l) => l.kind === 'product' && l.barcodes.length > 0) && (
        <Section
          title="Promotions (not in the totals)"
          note="Current promotions the chains list for these products, shown as conditions. They are never subtracted from the totals above."
        >
          <Promotions lines={lines} />
        </Section>
      )}
      <Section
        title="Cheapest stores"
        note="Complete lists first, fresh stores before stale ones (price file over 7 days old, flagged stale and never silently cheapest), then cheapest. Missing items are estimated at the typical price. Prices as of is each store's own oldest price-file date behind its total."
      >
        <StoreTotals
          label="Cheapest stores"
          rows={rankCompleteFirst(result.stores, result.items.length)}
          items={priced}
          pricesAsOf={result.prices_as_of}
          empty="No store could be compared for this list."
        />
      </Section>
      <Section title="On the map" note={hoodView ? 'Neighbourhoods of the chosen town. Click one to list its stores.' : 'Each dot is a store: green cheapest, red dearest by estimated total.'}>
        <div className="controls">
          <label>
            Town
            <select value={result.area ?? ''} onChange={(e) => onPickArea(e.target.value || null)}>
              <option value="">All of Israel</option>
              {result.areas.map((a) => (
                <option key={String(a.area_id)} value={String(a.area_id)} dir="auto">
                  {String(a.city_en || a.city || a.area_id)} · {money(Number(a.est_total))}
                </option>
              ))}
            </select>
          </label>
          {hoodView && (
            <label>
              Neighbourhood
              <select value={result.hood ?? ''} onChange={(e) => onPickHood(e.target.value === '' ? null : Number(e.target.value))}>
                <option value="">Whole town</option>
                {result.hoods.map((h) => (
                  <option key={String(h.hood)} value={String(h.hood)} dir="auto">
                    {String(h.hood_name || h.hood)} · {money(Number(h.est_total))}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
        {hoodView ? (
          <BasketMap
            points={result.hood !== null ? result.hood_stores : result.area_stores}
            areas={result.hoods.map((h) => ({ ...h, area_id: `h:${String(h.hood)}` }))}
            selected={result.hood !== null ? `h:${result.hood}` : null}
            outlineUrl="/api/geo/hoods"
            focusAreas={result.hoods.map((h) => `h:${String(h.hood)}`)}
            quiet
            onPick={(id) => onPickHood(id === null ? null : Number(id.slice(2)))}
          />
        ) : (
          <BasketMap
            points={result.area ? result.area_stores : result.stores}
            areas={result.areas}
            selected={result.area}
            onPick={onPickArea}
            onPickHoodOnMap={onPickHoodOnMap}
          />
        )}
      </Section>
      {!result.area && result.all_hoods.length > 0 && (
        <Section title="Neighbourhoods in Israel" note="Each neighbourhood with compared stores is shaded by its cheapest basket. Click one to see its stores.">
          <BasketMap
            points={[]}
            areas={result.all_hoods.map((h) => ({ ...h, area_id: `h:${String(h.hood)}` }))}
            selected={null}
            outlineUrl="/api/geo/hoods"
            quiet
            onPick={(id) => {
              const row = id === null ? undefined : result.all_hoods.find((h) => `h:${String(h.hood)}` === id)
              if (row) onPickHoodOf(String(row.area_id), Number(row.hood))
            }}
          />
        </Section>
      )}
      {result.area && result.hasPlaces && (
        <Section title={listTitle} note="The same estimated totals, for this place only.">
          <StoreTotals
            label={listTitle}
            rows={rankCompleteFirst(listed, result.items.length)}
            items={priced}
            pricesAsOf={result.prices_as_of}
            empty="No compared store here carries the basket."
          />
        </Section>
      )}
      <Section title="Usual price per item" note="The typical shelf price for each item (median across the chains that publish it) and the cheapest current listing, for reference beside the totals.">
        <DataTable<Json>
          label="Usual price per item"
          rows={result.items}
          empty="No items were priced."
          rowKey={(it, i) => `${String(it.label)}-${i}`}
          columns={[
            { header: 'Item', dir: 'auto', search: true, value: (it) => String(it.label), render: (it) => String(it.label) },
            { header: 'Qty', num: true, value: (it) => Number(it.qty), render: (it) => `${count(Number(it.qty))} ${String(it.unit ?? '')}`.trim() },
            {
              header: 'Usual unit price',
              num: true,
              value: (it) => (it.typical == null ? null : Number(it.typical)),
              render: (it) => {
                if (it.typical == null) return <span className="muted">price unknown — left out of totals</span>
                const u = String(it.unit ?? '')
                return (
                  <>
                    <bdi dir="ltr">{money(Number(it.typical))}</bdi>{' '}
                    <span className="muted small">{u === 'kg' ? 'per kg' : u === 'unit' ? 'per unit' : 'each'}</span>
                  </>
                )
              },
            },
            {
              header: 'Line at usual',
              num: true,
              value: (it) => (it.line_typical == null ? null : Number(it.line_typical)),
              render: (it) => (it.line_typical == null ? <span className="muted">unknown</span> : <bdi dir="ltr">{money(Number(it.line_typical))}</bdi>),
            },
            {
              header: 'Cheapest listed now',
              num: true,
              value: (it) => (it.cheapest_price == null ? null : Number(it.cheapest_price)),
              render: (it) =>
                it.cheapest_price == null ? (
                  '—'
                ) : (
                  <>
                    <bdi dir="ltr">{money(Number(it.cheapest_price))}</bdi>{' '}
                    <span className="muted small" dir="auto">{String(it.cheapest_banner ?? '')}</span>
                  </>
                ),
            },
          ]}
        />
      </Section>
      <Section title="By banner">
        <DataTable<Json>
          label="By banner"
          rows={result.banners}
          rowKey={(b, i) => `${String(b.banner)}-${i}`}
          columns={[
            { header: 'Banner', dir: 'auto', search: true, value: (b) => String(b.banner), render: (b) => String(b.banner) },
            { header: 'Stores', num: true, value: (b) => Number(b.stores), render: (b) => count(Number(b.stores)) },
            { header: 'Cheapest', num: true, value: (b) => Number(b.min), render: (b) => money(Number(b.min)) },
            { header: 'Dearest', num: true, value: (b) => Number(b.max), render: (b) => money(Number(b.max)) },
          ]}
        />
      </Section>
      {result.pairs.length > 0 && (
        <Section title="Split between two stores" note="Two stores in one town, buying each item where it is cheaper.">
          <ul className="results">
            {result.pairs.map((p, i) => (
              <li key={i} className="pair">
                <strong dir="auto">{String(p.city)}: {money(Number(p.total))}</strong>
                <span className="good-text">Saves {money(Number(p.save))} on the cheapest single store there</span>
                <span className="result-meta" dir="auto">{String(p.store_a)}: {String(p.list_a ?? '')}</span>
                <span className="result-meta" dir="auto">{String(p.store_b)}: {String(p.list_b ?? '')}</span>
              </li>
            ))}
          </ul>
        </Section>
      )}
      <Section title="About this data">
        <ul className="small muted">
          <li>Source: Open Israeli Supermarkets chain price feeds, collected by the Supermarket Explorer app.</li>
          <li>
            Vintage: {result.prices_as_of ? `oldest price behind the cheapest basket collected ${when(result.prices_as_of)}` : 'collection time not published'}.{' '}
            {priceRange(result.prices_as_of, result.prices_newest)} The oldest date is not a separate date for each branch.
          </li>
          <li>Unit: shekels per item as each chain lists it, times the quantity you entered; no per-kilo normalisation.</li>
          <li>Caveats: a store total includes the typical price for items that store does not list, so stores that list less are not made to look cheaper; items no store prices are left out; promotion conditions are shown separately and are never subtracted from the totals.</li>
          <li>Citation: ZionData Basket Map, {count(priced)} items compared at {count(result.compared_stores ?? result.stores.length)} stores, based on Open Israeli Supermarkets data.</li>
          <li>What this can&apos;t tell you: whether an item is in stock, delivery or loyalty prices, or prices at chains that do not publish this feed.</li>
        </ul>
      </Section>
    </>
  )
}

function Promotions({ lines }: { lines: BasketLine[] }) {
  const products = lines.filter((l) => l.kind === 'product' && l.barcodes.length > 0).slice(0, 8)
  const [wanted, setWanted] = useState(false)
  const promos = useAsync(wanted ? products.map((l) => String(l.barcodes[0])).join(',') : null, async () => {
    const out: { label: string; banner: string; text: string }[] = []
    for (const l of products) {
      const d = await api.productDeals(String(l.barcodes[0]))
      for (const row of d.deals.slice(0, 3)) {
        out.push({ label: l.label, banner: String(row.banner ?? ''), text: String(row.description ?? row.text ?? '') })
      }
    }
    return out
  })
  return (
    <>
      {!wanted && (
        <button type="button" className="secondary" onClick={() => setWanted(true)}>
          Check promotions for these products
        </button>
      )}
      {promos.loading && <Loading what="promotions" slow="Each banner is checked." />}
      {promos.error && <Failed what="promotions" error={promos.error} retry={promos.retry} />}
      {promos.data && (
        <DataTable<{ label: string; banner: string; text: string }>
          label="Promotions"
          rows={promos.data}
          empty={`No promotions found checking the first ${products.length} product${products.length === 1 ? '' : 's'} (up to 3 each).`}
          rowKey={(_, i) => String(i)}
          columns={[
            { header: 'Item', dir: 'auto', search: true, value: (p) => p.label, render: (p) => p.label },
            { header: 'Banner', dir: 'auto', search: true, value: (p) => p.banner, render: (p) => p.banner },
            { header: 'Condition', dir: 'auto', search: true, value: (p) => p.text, render: (p) => p.text },
          ]}
        />
      )}
    </>
  )
}

function StoreTotals({
  label,
  rows,
  items,
  pricesAsOf,
  empty,
}: {
  label: string
  rows: Json[]
  items: number
  pricesAsOf: string | null
  empty: string
}) {
  return (
    <DataTable<Json>
      label={label}
      rows={rows}
      empty={empty}
      rowKey={(s, i) => `${String(s.store_id)}-${i}`}
      columns={[
        { header: 'Store', dir: 'auto', search: true, value: (s) => `${String(s.store_name)} ${String(s.city_en ?? '')}`, render: (s) => <>{String(s.store_name)}{s.city_en ? <span className="muted">, {String(s.city_en)}</span> : null}</> },
        { header: 'Banner', dir: 'auto', search: true, value: (s) => String(s.banner), render: (s) => String(s.banner) },
        {
          header: 'Estimated total',
          num: true,
          value: (s) => (s.est_total == null ? null : Number(s.est_total)),
          render: (s) =>
            s.est_total == null ? <span className="muted">price unknown</span> : <bdi dir="ltr">{money(Number(s.est_total))}</bdi>,
        },
        { header: 'Items listed', num: true, value: (s) => Number(s.carried), render: (s) => `${count(Number(s.carried))} of ${count(items)}` },
        {
          header: 'Missing (estimated)',
          num: true,
          value: (s) => missingCount(s, items),
          render: (s) => {
            const m = missingCount(s, items)
            return m === 0 ? 'none' : count(m)
          },
        },
        {
          header: 'Prices as of',
          value: (s) => branchPriceDate(s, pricesAsOf) ?? '',
          render: (s) => {
            const d = branchPriceDate(s, pricesAsOf)
            return (
              <>
                {d ? when(d) : <span className="muted">not published</span>}
                {isStale(s) && <span className="stale-badge"> stale</span>}
              </>
            )
          },
        },
        {
          header: 'Directions',
          value: (s) => String(s.address ?? ''),
          render: (s) => {
            // Basket-row coordinates are a town-level dot, not the shop:
            // route by street address, else by store name + town search.
            const dest =
              [s.address, s.city_en || s.city].filter(Boolean).join(', ') ||
              [s.banner, s.store_name, s.city_en || s.city].filter(Boolean).join(' ')
            return dest ? (
              <a href={`https://www.google.com/maps/dir/?api=1&destination=${encodeURIComponent(dest)}`} target="_blank" rel="noopener noreferrer">
                Directions
              </a>
            ) : (
              <span className="muted">—</span>
            )
          },
        },
      ]}
    />
  )
}

// Towns (or, once a town is chosen, its neighbourhoods) shaded by the cheapest basket there.
// Clicking one picks it; clicking the picked one again goes back up a level.
function BasketMap({
  points,
  areas,
  selected,
  outlineUrl,
  focusAreas,
  quiet,
  onPick,
  onPickHoodOnMap,
}: {
  onPickHoodOnMap?: (hood: number) => void
  points: Json[]
  areas: Json[]
  selected: string | null
  outlineUrl?: string
  focusAreas?: string[]
  quiet?: boolean
  onPick: (id: string | null) => void
}) {
  const priced = points.flatMap((s) => {
    const p = pointOf(s)
    return p ? [{ p, total: Number(s.est_total), s }] : []
  })
  const totals = areas.map((a) => Number(a.est_total))
  if (priced.length === 0 && areas.length === 0) return <p className="muted">No store locations for this list.</p>
  const lo = totals.length ? Math.min(...totals) : 0
  const hi = totals.length ? Math.max(...totals) : 0
  const span = hi - lo || 1
  const fills: Record<string, string> = {}
  const notes: Record<string, string> = {}
  for (const a of areas) {
    const id = String(a.area_id)
    fills[id] = priceColor((Number(a.est_total) - lo) / span)
    const name = a.hood_name ? `${String(a.hood_name)} · ` : ''
    notes[id] = `${name}${money(Number(a.est_total))} at ${String(a.banner)} · ${count(Number(a.stores))} stores`
  }
  const dotPrices = priced.map((x) => x.total)
  const dlo = dotPrices.length ? Math.min(...dotPrices) : 0
  const dspan = (dotPrices.length ? Math.max(...dotPrices) : 0) - dlo || 1
  return (
    <MapView
      label="Cheapest basket by place"
      outlines
      outlineUrl={outlineUrl}
      focusAreas={focusAreas}
      quiet={quiet}
      fills={fills}
      areaNote={notes}
      selectedArea={selected}
      onHoodClick={onPickHoodOnMap}
      onAreaClick={(id) => onPick(id === selected ? null : id)}
      dots={priced.map((x) => ({
        lat: x.p.lat,
        lon: x.p.lon,
        radius: 2.8,
        color: priceColor((x.total - dlo) / dspan),
        title: `${String(x.s.banner)} · ${String(x.s.store_name)}: ${money(x.total)}`,
      }))}
      legend={
        <span className="small">
          <bdi dir="ltr">
            cheaper {money(lo)}{' '}
            <span className="legend-bar" style={{ background: 'linear-gradient(90deg, #0f7a45, #8cc63f, #f2c14e, #ef8a4c, #d63b3b)' }} />{' '}
            {money(hi)} dearer
          </bdi>
          ; grey = no data. Click a place to see its stores.
        </span>
      }
    />
  )
}
