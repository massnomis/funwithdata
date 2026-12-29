import { Failed, Line, Loading, Notice, PriceAge, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import Choice from '../components/Choice'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'
import { api, count, money, pct, type Json } from '../api'
import MapView from '../components/MapView'
import { pointOf, priceColor } from '../geo'

const KINDS = [
  { value: 'fruit', label: 'Fruit' },
  { value: 'veg', label: 'Vegetables' },
  { value: 'both', label: 'Both' },
]

export default function Season() {
  const [kind, setKind] = useParam('kind', 'fruit')
  const [key, setKey] = useParam('item')
  const list = useAsync(kind, () => api.season(kind))
  const item = useAsync(key || null, () => api.seasonItem(key))
  const data = list.data
  const detail = item.data

  return (
    <>
      <h1 className="page-title">In season</h1>
      <p className="lede">
        What's cheap in the produce aisle right now. Fresh fruit and vegetables priced per kilo at every store. A crop in
        season is plentiful, so its price is low and falling.
      </p>
      <Choice label="Show" name="kind" value={kind} onChange={setKind} options={KINDS.map((k) => [k.value, k.label])} />
      {list.error && <Failed what="produce prices" error={list.error} retry={list.retry} />}
      {list.loading && <Loading what="produce prices" slow="Prices are being collected from every store." />}
      {data && !data.ready && <Notice>{data.message}</Notice>}
      {data && data.ready && (
        <>
          <PriceAge iso={data.prices_as_of} />
          <Stats>
            {data.cheapest_kg && (
              <Stat
                label={`Cheapest per kg this ${data.month}`}
                value={`${money(Number(data.cheapest_kg.typical))}/kg`}
                tone="good"
                hint={`${String(data.cheapest_kg.emoji ?? '')} ${String(data.cheapest_kg.item)}`}
              />
            )}
            {data.biggest_drop && (
              <Stat
                label="Most price cuts, last 3 weeks"
                value={count(Number(data.biggest_drop.cuts_21d))}
                hint={`${String(data.biggest_drop.emoji ?? '')} ${String(data.biggest_drop.item)}`}
              />
            )}
            <Stat label="Items falling sharply" value={count(data.falling_count)} hint="Down 30% or more over recent weeks" />
            <Stat label="Items listed" value={count(data.items.length)} />
          </Stats>

          <Section title="Items" note="Typical price is the median across stores. Select an item for its history and brands.">
            <DataTable<Json>
              label="Produce items"
              rows={data.items}
              rowKey={(it) => String(it.key)}
              columns={[
                {
                  header: 'Item',
                  search: true,
                  value: (it) => String(it.item),
                  render: (it) => (
                    <>
                      <button type="button" className="link-button" aria-pressed={key === String(it.key)} onClick={() => setKey(String(it.key))}>
                        {String(it.emoji ?? '')} {String(it.item)}
                      </button>
                      {it.in_season === true && it.year_round !== true && <span className="tag">in season</span>}
                    </>
                  ),
                },
                { header: 'Typical', num: true, value: (it) => Number(it.typical), render: (it) => <>{money(Number(it.typical))} <span className="muted small">/{String(it.basis)}</span></> },
                { header: 'Cheapest brand', num: true, value: (it) => Number(it.cheapest_brand_price), render: (it) => <>{money(Number(it.cheapest_brand_price))} <span className="muted small" dir="auto">{String(it.cheapest_brand)}</span></> },
                { header: 'Stores', num: true, value: (it) => Number(it.stores), render: (it) => count(Number(it.stores)) },
                { header: 'Months', render: (it) => <span className="small">{it.year_round === true ? 'All year' : (it.months as string[]).join(' ')}</span> },
              ]}
            />
          </Section>

          {key && (
            <Section title={detail ? String(detail.item.item) : 'Selected item'}>
              <button type="button" className="link-button" onClick={() => setKey('')}>Close</button>
              {item.loading && <Loading what="this item" />}
              {item.error && <Failed what="this item" error={item.error} retry={item.retry} />}
              {detail && (
                <>
                  <PriceAge iso={detail.prices_as_of} />
                  <Line
                    label={`Typical price history for ${String(detail.item.item)}`}
                    points={detail.history.map((h) => ({ x: String(h.date).slice(0, 10), y: Number(h.typical) })).filter((p) => Number.isFinite(p.y))}
                    format={(v) => money(v)}
                  />
                  <ItemMap rows={detail.map as Json[]} />
                  <h3>By brand</h3>
                  <DataTable<Json>
                    label="By brand"
                    rows={detail.brands}
                    rowKey={(b, i) => `${String(b.brand)}-${i}`}
                    columns={[
                      { header: 'Brand', dir: 'auto', search: true, value: (b) => String(b.brand), render: (b) => String(b.brand) },
                      { header: 'Price', num: true, value: (b) => Number(b.price), render: (b) => money(Number(b.price)) },
                      { header: 'Vs typical', num: true, value: (b) => Number(b.vs_typical), render: (b) => <span className={Number(b.vs_typical) < 0 ? 'good-text' : 'bad-text'}>{pct(Number(b.vs_typical))}</span> },
                      { header: 'Stores', num: true, value: (b) => Number(b.stores), render: (b) => count(Number(b.stores)) },
                    ]}
                  />
                  {detail.varieties.length > 0 && (
                    <>
                      <h3>Varieties</h3>
                      <VarietyTable rows={detail.varieties as Json[]} />
                    </>
                  )}
                </>
              )}
            </Section>
          )}
        </>
      )}
    </>
  )
}

function VarietyTable({ rows }: { rows: Json[] }) {
  return (
    <DataTable<Json>
      label="Varieties"
      rows={rows}
      rowKey={(_, i) => String(i)}
      columns={[
        { header: 'Variety', dir: 'auto', search: true, value: (r) => String(r.name), render: (r) => String(r.name) },
        { header: 'Brand', dir: 'auto', search: true, value: (r) => String(r.brand), render: (r) => String(r.brand) },
        { header: 'Price', num: true, value: (r) => Number(r.price), render: (r) => money(Number(r.price)) },
        { header: 'Stores', num: true, value: (r) => Number(r.stores), render: (r) => count(Number(r.stores)) },
      ]}
    />
  )
}

export function ItemMap({ rows }: { rows: Json[] }) {
  const priced = rows.flatMap((r) => {
    const p = pointOf(r)
    return p ? [{ p, price: Number(r.price), r }] : []
  })
  if (priced.length === 0) return null
  const lo = Math.min(...priced.map((x) => x.price))
  const hi = Math.max(...priced.map((x) => x.price))
  const span = hi - lo || 1
  return (
    <MapView
      label="Stores by price for this item"
      dots={priced.map((x) => ({
        lat: x.p.lat,
        lon: x.p.lon,
        radius: 2.4,
        color: priceColor((x.price - lo) / span),
        title: `${String(x.r.banner)} · ${String(x.r.store_name)}: ${money(x.price)}`,
      }))}
      legend={<span className="small">cheaper {money(lo)} <span className="legend-bar" style={{ background: 'linear-gradient(90deg, #0f7a45, #8cc63f, #f2c14e, #ef8a4c, #d63b3b)' }} /> {money(hi)} dearer; grey = no data</span>}
    />
  )
}
