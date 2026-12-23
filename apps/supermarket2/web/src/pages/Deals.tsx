import { useEffect, useState } from 'react'
import { Bilingual, Failed, Loading, Section } from '../components/ui'
import Choice from '../components/Choice'
import PlaceBar from '../components/PlaceBar'
import DataTable from '../components/DataTable'
import MapView from '../components/MapView'
import { api, detailOf, money, pct, count, when, type Deal } from '../api'
import { findHood, findTown, placeName, usePlaces } from '../places'
import { usePlaceParam } from '../lib/place'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'
import { ageDays, ageLabel } from '../lib/age'
import { pointOf, priceColor } from '../geo'

const PAGE = 300
// A price set this long ago is flagged: the chain has not changed it since, but check before travelling.
const OLD_DAYS = 30

export default function Deals() {
  const [minOff, setMinOff] = useParam('min_off', '20')
  const [kind, setKind] = useParam('kind', 'all')
  const [sort, setSort] = useParam('sort', '')
  const [maxAge, setMaxAge] = useParam('max_age', '')
  const [q, setQ] = useParam('q', '')
  const [text, setText] = useState(q)
  const { area, hood, set: setPlace } = usePlaceParam()
  const places = usePlaces()
  const place = (hood !== null ? findHood(places, hood) : area ? findTown(places, area) : undefined) ?? null

  useEffect(() => {
    if (text.trim() === q) return
    const id = setTimeout(() => setQ(text.trim()), 350)
    return () => clearTimeout(id)
  }, [text, q, setQ])

  const filters = { minOff: Number(minOff) || 20, kind, area, hood, q, sort, maxAge, limit: PAGE }
  const key = JSON.stringify(filters)
  const first = useAsync(key, () => api.deals({ ...filters, offset: 0 }))

  // Rows loaded after the first page, kept only while the filters stay the same.
  const [extra, setExtra] = useState<{ key: string; rows: Deal[]; busy: boolean; error: Error | null }>({ key: '', rows: [], busy: false, error: null })
  const more = extra.key === key ? extra : { key, rows: [], busy: false, error: null }
  const data = first.data
  const pages = data?.offset !== undefined
  const rows = data ? [...data.deals, ...more.rows] : []
  const loadMore = () => {
    setExtra({ ...more, busy: true, error: null })
    api.deals({ ...filters, offset: rows.length }).then(
      (d) => setExtra((cur) => (cur.key === key ? { key, rows: [...cur.rows, ...d.deals], busy: false, error: null } : cur)),
      (e: Error) => setExtra((cur) => (cur.key === key ? { ...cur, busy: false, error: e } : cur)),
    )
  }

  const old = rows.filter((d) => (ageDays(d.updated) ?? 0) > OLD_DAYS).length

  return (
    <>
      <h1 className="page-title">Deals</h1>
      <p className="lede">
        Store prices far under the typical price that at least two other stores back up. A lone price that low is more
        often a typo than a bargain, so it is left out.
      </p>
      <PlaceBar />
      <div className="controls">
        <label>
          Discount at least
          <select value={minOff} onChange={(e) => setMinOff(e.target.value)}>
            {['10', '20', '30', '40', '50'].map((v) => (
              <option key={v} value={v}>{v}%</option>
            ))}
          </select>
        </label>
        <label>
          Price set
          <select value={maxAge} onChange={(e) => setMaxAge(e.target.value)} disabled={data !== undefined && !pages}>
            <option value="">Any time</option>
            <option value="7">In the last week</option>
            <option value="30">In the last 30 days</option>
          </select>
        </label>
        <label>
          Sort by
          <select value={sort} onChange={(e) => setSort(e.target.value)} disabled={data !== undefined && !pages}>
            <option value="">Biggest discount</option>
            <option value="price">Lowest price</option>
            <option value="save">Biggest saving in ₪</option>
            <option value="updated">Newest price</option>
          </select>
        </label>
        <label className="grow">
          Product, chain or store
          <input type="search" dir="auto" value={text} onChange={(e) => setText(e.target.value)} disabled={data !== undefined && !pages} placeholder="Search these deals" />
        </label>
      </div>
      <Choice label="Kind of goods" name="kind" value={kind} onChange={setKind} options={[['all', 'Everything'], ['product', 'Packaged goods'], ['produce', 'Produce']]} />

      {first.error && <Failed what="deals" error={first.error} retry={first.retry} />}
      {first.loading && <Loading what="deals" slow="The first load after a restart prices the whole catalogue." />}
      {data && (
        <Section title={`${count(data.count)} bargains${place ? ` in ${placeName(place)}` : ''}`}>
          {old > 0 && (
            <p className="notice">
              {count(old)} of the {count(rows.length)} shown have a price set more than {OLD_DAYS} days ago. They are marked “old price”.
            </p>
          )}
          {rows.length === 0 ? (
            <p className="empty">No bargains match. Lower the discount, widen the dates or choose a wider area.</p>
          ) : (
            <>
              <DataTable
                label="Bargains"
                rows={rows}
                rowKey={(d, i) => `${d.barcode}-${d.store_id}-${i}`}
                pageSize={50}
                cards
                columns={[
                  { header: 'Product', card: 'title', dir: 'auto', value: pages ? undefined : (d) => d.name_en || d.name, search: !pages, render: (d) => d.name_en || d.name },
                  { header: 'Price', card: 'price', num: true, value: pages ? undefined : (d) => d.price, render: (d) => <>{money(d.price)} <span className="muted small">{d.unit}</span></> },
                  { header: 'Typical', card: 'typical', num: true, render: (d) => money(d.typical) },
                  { header: 'Off', card: 'off', num: true, value: pages ? undefined : (d) => d.off, render: (d) => <span className="good-text">{pct(-d.off)}</span> },
                  { header: 'Where', card: 'where', dir: 'auto', search: !pages, value: pages ? undefined : (d) => `${d.banner} ${d.store_name} ${d.city_en}`, render: (d) => <>{d.banner} · {d.store_name}{d.city_en && <span className="muted">, {d.city_en}</span>}</> },
                  { header: 'Price set', card: 'age', value: pages ? undefined : (d) => d.updated, render: (d) => <Age iso={d.updated} /> },
                ]}
              />
              {rows.length < data.count && (
                <div className="load-more">
                  {pages ? (
                    <button type="button" className="secondary" disabled={more.busy} onClick={loadMore}>
                      {more.busy ? 'Loading…' : `Load more (${count(rows.length)} of ${count(data.count)} loaded)`}
                    </button>
                  ) : (
                    <p className="muted small">This server sends only the first {count(rows.length)} of {count(data.count)}. Narrow the filters to see others.</p>
                  )}
                  {more.error && (
                    <p className="bad-text small" role="alert">
                      Couldn't load more: <Bilingual text={detailOf(more.error)} />
                    </p>
                  )}
                </div>
              )}
              <h3>Where these bargains are</h3>
              <MapView
                label="Where the bargains are"
                outlines
                quiet
                focusBox={place?.bbox}
                selectedArea={hood !== null ? `h:${hood}` : area}
                onAreaClick={(id) => {
                  const town = findTown(places, id)
                  if (town) setPlace(town.area_id, null)
                }}
                onHoodClick={(id) => {
                  const found = findHood(places, id)
                  if (found) setPlace(found.area_id, found.hood)
                }}
                dots={rows.slice(0, 500).flatMap((d) => {
                  const p = pointOf(d as unknown as Record<string, unknown>)
                  return p ? [{ lat: p.lat, lon: p.lon, radius: 3.8, color: priceColor(1 - Math.min(1, d.off / 60)), title: `${d.banner} · ${d.store_name}: ${money(d.price)} (${pct(-d.off)})` }] : []
                })}
                legend={<span className="small">Greener = deeper discount. Click a town; zoom in to pick a neighbourhood.</span>}
              />
            </>
          )}
        </Section>
      )}
    </>
  )
}

function Age({ iso }: { iso: string | null }) {
  const days = ageDays(iso)
  if (days === null) return <span className="muted">Date unknown</span>
  return (
    <span className="small" title={when(iso)}>
      {ageLabel(days)}
      {days > OLD_DAYS && <span className="tag warn">old price</span>}
    </span>
  )
}
