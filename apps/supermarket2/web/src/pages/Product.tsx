import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router'
import { Bars, Failed, Loading, Notice, NotCollected, PriceAge, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import { useAsync } from '../lib/useAsync'
import MapView from '../components/MapView'
import { pointOf, priceColor } from '../geo'
import { api, ApiError, count, money, notCollected, pct, when, type Banner, type Json, type ProductStore, type Product as ProductData } from '../api'
import { gapPct } from '../lib/gap'

export default function Product() {
  const { barcode = '' } = useParams()
  return <ProductPage key={barcode} barcode={barcode} />
}

function ProductPage({ barcode }: { barcode: string }) {
  const { data, error, retry } = useAsync(barcode, () => api.product(barcode))
  const polls = useRef(0)
  const collecting = data?.state === 'collecting'
  useEffect(() => {
    if (!collecting || polls.current >= 36) return
    const t = setTimeout(() => { polls.current += 1; retry() }, 5000)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collecting, data])
  const [wantDeals, setWantDeals] = useState(false)
  const deals = useAsync(wantDeals ? barcode : null, () => api.productDeals(barcode))

  const towns = useMemo(() => {
    if (!data) return []
    const map = new Map<string, { label: string; value: number; min: number }>()
    for (const s of data.stores ?? []) {
      const key = s.city_en || s.city_key || '—'
      const cur = map.get(key)
      if (!cur) map.set(key, { label: key, value: 1, min: s.price })
      else {
        cur.value += 1
        cur.min = Math.min(cur.min, s.price)
      }
    }
    return [...map.values()].sort((a, b) => b.value - a.value).slice(0, 15)
  }, [data])

  if (error) {
    if (notCollected(error)) return <NotCollected what="prices for this barcode" retry={retry} />
    if (!(error instanceof ApiError) || error.status !== 404) return <Failed what="this product" error={error} retry={retry} />
    return (
      <Notice tone="error">
        <strong>No chain has published a price for this barcode.</strong> <Link to="/search">Search by name instead</Link>
      </Notice>
    )
  }
  if (!data) return <Loading what="prices" slow="Every store's price is being collected for the first time." />
  if (collecting && !data.stats) return <NotCollected what="prices for this barcode" retry={retry} />

  return (
    <article>
      <Link to="/search" className="back">← Back to search</Link>
      <header className="product-head">
        <h1 className="page-title" dir="auto">{data.name || data.barcode}</h1>
        <p className="muted small">Barcode {data.barcode}</p>
        {data.manufacturer && <p className="muted" dir="auto">{data.manufacturer}</p>}
        <PriceAge iso={data.prices_as_of} />
        <p className="muted small trust-strip">
          Source: chain price feeds collected by the Supermarket Explorer app · Updated:{' '}
          {data.prices_as_of ? when(data.prices_as_of) : 'unknown'} · Coverage: {count(data.stats.stores)} stores,{' '}
          {count(data.stats.banners)} banners · Caveat:{' '}
          {data.source === 'catalogue'
            ? 'most-sold subset already collected; no store list yet'
            : 'prices as the chains published them, promotions as listed'}
        </p>
        <p className="muted small">
          Shareable link: <a href={`/products/${data.barcode}`}>/products/{data.barcode}</a>
        </p>
      </header>

      <Stats>
        <Stat label="Lowest price" value={money(data.stats.min)} tone="good" />
        <Stat label="Typical price" value={money(data.stats.typical)} hint="median across stores" />
        <Stat label="Highest price" value={money(data.stats.max)} tone="bad" />
        <Stat
          label="Lowest to highest gap"
          value={gapPct(data.stats.min, data.stats.max) === null ? '—' : `${gapPct(data.stats.min, data.stats.max)!.toFixed(1)}%`}
          hint="spread between cheapest and dearest store"
        />
        <Stat label="Stores" value={count(data.stats.stores)} hint={`${data.stats.banners} banners`} />
      </Stats>

      <p className="callout">
        Cheapest right now: <strong>{money(data.cheapest.price)}</strong> at{' '}
        <span dir="auto">{data.cheapest.banner}</span>, <span dir="auto">{data.cheapest.store}</span>
        {data.cheapest.city && (
          <>
            {' '}· <span dir="auto">{data.cheapest.city}</span>
          </>
        )}
        {/eilat|אילת/i.test(data.cheapest.city ?? '') &&
          ' — Eilat prices carry no VAT, so an Eilat store often looks cheapest nationally.'}
      </p>

      <Section title="Banners, cheapest first">
        <DataTable<Banner>
          label="Banners"
          rows={data.banners}
          rowKey={(b) => b.banner}
          columns={[
            { header: 'Banner', dir: 'auto', search: true, value: (b) => b.banner, render: (b) => <Link to={`/chains/${encodeURIComponent(b.brand)}`}>{b.banner}</Link> },
            { header: 'Stores', num: true, value: (b) => b.stores, render: (b) => count(b.stores) },
            { header: 'Median', num: true, value: (b) => b.median, render: (b) => money(b.median) },
            { header: 'Range', num: true, value: (b) => b.min, render: (b) => <span dir="ltr">{money(b.min)} – {money(b.max)}</span> },
            { header: 'Vs typical', num: true, value: (b) => b.vs_typical, render: (b) => pct(b.vs_typical) },
          ]}
        />
      </Section>

      <Section title="Map of prices" note="Each dot is a store, green cheapest to red dearest.">
        <ProductMap stores={data.stores} />
      </Section>

      <Section title="Towns with the most stores" note="How many of this product's stores each town has.">
        <Bars rows={towns} format={(v) => count(v)} />
      </Section>

      <Section title="Deals on this product" note="Current promotions, checked banner by banner. This takes a little longer.">
        {!wantDeals && (
          <button type="button" className="secondary" onClick={() => setWantDeals(true)}>
            Check deals
          </button>
        )}
        {deals.loading && <Loading what="deals" slow="Each banner is checked." />}
        {deals.error && <Failed what="deals" error={deals.error} retry={deals.retry} />}
        {deals.data && (
          <DataTable<Json>
            label="Deals"
            rows={deals.data.deals}
            empty="No current deals on this product."
            rowKey={(_, i) => String(i)}
            columns={[
              { header: 'Banner', dir: 'auto', search: true, value: (d) => String(d.banner ?? ''), render: (d) => String(d.banner ?? '') },
              { header: 'Deal', dir: 'auto', search: true, value: (d) => String(d.description ?? d.text ?? ''), render: (d) => String(d.description ?? d.text ?? '') },
            ]}
          />
        )}
      </Section>

      <Section title="Every store" note="Sorted by price. Open a store to see its shelf and how this price ranks.">
        <DataTable<ProductStore>
          label="Every store"
          rows={data.stores}
          rowKey={(s) => s.store_id}
          sort={[0, 'asc']}
          columns={[
            { header: 'Price', num: true, value: (s) => s.price, render: (s) => money(s.price) },
            { header: 'Store', dir: 'auto', search: true, value: (s) => s.store_name, render: (s) => <Link to={`/stores/${encodeURIComponent(s.store_id)}?barcode=${data.barcode}`}>{s.store_name}</Link> },
            { header: 'Banner', dir: 'auto', search: true, value: (s) => s.banner, render: (s) => s.banner },
            { header: 'Town', dir: 'auto', search: true, value: (s) => s.city_en || s.city_key, render: (s) => s.city_en || s.city_key },
            { header: 'Address', dir: 'auto', search: true, value: (s) => s.address ?? '', render: (s) => (s.address ? s.address : '—') },
          ]}
        />
      </Section>

      <Section title="About this data">
        <ul className="small muted">
          <li>Source: Open Israeli Supermarkets chain price feeds, collected by the Supermarket Explorer app from its cache.</li>
          <li>Vintage: {data.prices_as_of ? `collected ${when(data.prices_as_of)}` : 'collection time not published'}.</li>
          <li>Unit: shekels per item as the chain publishes it; no per-kilo normalisation.</li>
          <li>Caveats: only chains that publish this barcode appear; a chain without a price may still sell it. Store names, towns and addresses are as the chain published them.</li>
          <li>Citation: ZionData Basket Map, product {data.barcode}, based on Open Israeli Supermarkets data.</li>
          <li>What this can&apos;t tell you: whether the item is in stock, whether a promotion applies at the till, or prices at chains that do not publish this feed.</li>
        </ul>
      </Section>
    </article>
  )
}

function ProductMap({ stores }: { stores: ProductData['stores'] }) {
  const priced = stores.filter((s) => pointOf(s as unknown as Record<string, unknown>))
  const lo = Math.min(...priced.map((s) => s.price))
  const hi = Math.max(...priced.map((s) => s.price))
  const span = hi - lo || 1
  const dots = priced.map((s) => {
    const p = pointOf(s as unknown as Record<string, unknown>)!
    return {
      lat: p.lat,
      lon: p.lon,
      radius: 2.6,
      color: priceColor((s.price - lo) / span),
      title: `${s.banner} · ${s.store_name} · ${money(s.price)}`,
    }
  })
  return (
    <MapView
      label="Stores by price"
      dots={dots}
      legend={<span className="small">cheaper {money(lo)} <span className="legend-bar" style={{ background: 'linear-gradient(90deg, #0f7a45, #8cc63f, #f2c14e, #ef8a4c, #d63b3b)' }} /> {money(hi)} dearer; grey = no data</span>}
    />
  )
}
