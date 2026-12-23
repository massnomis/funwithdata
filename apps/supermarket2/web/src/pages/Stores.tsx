import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { Bars, Failed, Loading, Section, Stat, Stats } from '../components/ui'
import PlaceBar from '../components/PlaceBar'
import DataTable from '../components/DataTable'
import StoreMap from '../components/StoreMap'
import { api, count, when, type StoreRow } from '../api'
import { usePlaceParam } from '../lib/place'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'

type Result = Awaited<ReturnType<typeof api.stores>>

export default function Stores() {
  const [town, setTown] = useParam('town')
  const [brand, setBrand] = useParam('brand')
  const [query, setQuery] = useParam('q')
  const [text, setText] = useState(query)
  const { area, hood } = usePlaceParam()

  useEffect(() => {
    if (text.trim() === query) return
    const id = setTimeout(() => setQuery(text.trim()), 300)
    return () => clearTimeout(id)
  }, [text, query, setQuery])

  const filters = { town, brand, q: query, area, hood }
  const { data, error, loading, retry } = useAsync(JSON.stringify(filters), () => api.stores(filters))
  // The last answer keeps the filter menus filled while the next one loads.
  const [last, setLast] = useState<Result>()
  if (data && data !== last) setLast(data)

  const banners = [...new Set(last?.by_banner.map((b) => b.banner) ?? [])]
  const chosen = area !== null || hood !== null

  return (
    <>
      <h1 className="page-title">Store finder</h1>
      <p className="lede">
        Every store that publishes its prices. Filter by place or chain, or search by name or street. Feeds with no new
        file for a week are left out.
      </p>
      <PlaceBar />
      <div className="controls">
        <label>
          Town as the chain writes it
          <select value={town} onChange={(e) => setTown(e.target.value)}>
            <option value="">All towns</option>
            {town && !last?.town_options.some((t) => t.city === town) && <option value={town}>{town}</option>}
            {last?.town_options.map((t) => (
              <option key={t.city} value={t.city} dir="auto">
                {t.city_en && t.city_en !== t.city ? `${t.city_en} (${t.city})` : t.city} · {t.count}
              </option>
            ))}
          </select>
        </label>
        <label>
          Chain
          <select value={brand} onChange={(e) => setBrand(e.target.value)}>
            <option value="">All chains</option>
            {brand && !banners.includes(brand) && <option value={brand}>{brand}</option>}
            {banners.map((b) => (
              <option key={b} value={b}>{b}</option>
            ))}
          </select>
        </label>
        <label className="grow">
          Name or street
          <input type="search" dir="auto" value={text} onChange={(e) => setText(e.target.value)} placeholder="Store name or street" />
        </label>
      </div>
      {error && <Failed what="stores" error={error} retry={retry} />}
      {loading && <Loading what="stores" />}
      {data && (
        <>
          {chosen && !data.placed && <p className="notice">This server can't narrow the store list to a chosen place yet, so it shows every store.</p>}
          <Stats>
            <Stat label="Stores" value={count(data.count)} />
            <Stat label="Towns" value={count(data.towns_count)} />
            <Stat label="Chains" value={count(data.chains_count)} />
            <Stat label="Banners" value={count(data.banners_count)} />
          </Stats>
          {data.count === 0 ? (
            <p className="empty">No stores match these filters. Remove one to see more.</p>
          ) : (
            <>
              <Section title="Directory" note="Open a store to see how its price for a product ranks.">
                <StoreTable rows={data.stores} />
                {data.truncated && <p className="muted small">Only the first 3,000 stores are listed. Narrow the filters to see the rest.</p>}
              </Section>
              <Section title="On the map" note="Towns are shaded by how many of these stores they have.">
                <StoreMap label="Stores on the map" filters={filters} areas />
              </Section>
              <Section title="Stores by banner">
                <Bars rows={data.by_banner.map((b) => ({ label: b.banner, value: b.stores }))} format={(v) => count(v)} />
              </Section>
            </>
          )}
        </>
      )}
    </>
  )
}

function StoreTable({ rows }: { rows: StoreRow[] }) {
  return (
    <DataTable
      label="Stores"
      rows={rows}
      rowKey={(s) => s.store_id}
      columns={[
        {
          header: 'Store',
          dir: 'auto',
          search: true,
          value: (s) => s.store_name || s.banner,
          render: (s) => (
            <>
              <Link to={`/stores/${encodeURIComponent(s.store_id)}`}>{s.store_name || s.banner}</Link>
              {s.store_number !== null && <span className="muted small"> #{s.store_number}</span>}
            </>
          ),
        },
        { header: 'Banner', dir: 'auto', search: true, value: (s) => s.banner, render: (s) => s.banner },
        { header: 'Town', dir: 'auto', search: true, value: (s) => s.city_en || s.city, render: (s) => s.city_en || s.city || '—' },
        { header: 'Address', dir: 'auto', search: true, value: (s) => s.address, render: (s) => s.address || '—' },
        { header: 'Last file', value: (s) => s.last_seen, render: (s) => <span className="small">{when(s.last_seen)}</span> },
      ]}
    />
  )
}
