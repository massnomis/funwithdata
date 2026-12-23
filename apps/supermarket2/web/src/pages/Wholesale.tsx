import { Failed, Line, Loading, Notice, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'
import { api, count, money, pct, type Json, type WholesaleItem } from '../api'

export default function Wholesale() {
  const [pickedId, setPickedId] = useParam('item')
  const all = useAsync('wholesale', api.wholesale)
  const past = useAsync(pickedId || null, () => api.wholesaleHistory(Number(pickedId)))
  const data = all.data
  const history = past.data

  if (all.error) return <Failed what="wholesale prices" error={all.error} retry={all.retry} />
  if (!data) return <Loading what="wholesale prices" />
  if (!data.ready) return <Notice>{data.message}</Notice>
  const picked = data.latest.find((i) => String(i.product_id) === pickedId)

  return (
    <>
      <h1 className="page-title">Wholesale</h1>
      <p className="lede">
        What greengrocers and supermarkets pay for fruit and vegetables at Tzrifin, Israel's main wholesale market, surveyed
        every market morning, and how far the supermarket shelf sits above it.
      </p>
      <Stats>
        <Stat label="Latest survey" value={data.survey_date ?? '—'} hint="Tzrifin, Sunday to Thursday" />
        <Stat label="Items priced" value={count(data.items)} hint="Fruit, vegetables and citrus, by variety and size" />
        <Stat label="Up · down since last survey" value={`${data.up} ▲ · ${data.down} ▼`} hint="Moved more than 0.5%" />
      </Stats>

      <Section title="Index" note="Average of all items against their long-run average. 100 is the average.">
        {data.index.length > 0 ? (
          <Line
            label="Wholesale index"
            points={data.index.map((p) => ({ x: String(p.date).slice(0, 10), y: Number(p.index) }))}
            format={(v) => v.toFixed(1)}
          />
        ) : (
          <p className="muted">No index yet.</p>
        )}
      </Section>

      <Section title="Biggest movers since the last survey">
        <div className="two-col">
          <MoverList title="Climbs" rows={data.movers_up} />
          <MoverList title="Drops" rows={data.movers_down} />
        </div>
      </Section>

      <Section title="Shelf markup" note="Median supermarket price over the wholesale price, for items sold both ways.">
        {data.markup.length === 0 ? (
          <p className="muted">No shelf prices matched yet.</p>
        ) : (
          <DataTable<Json>
            label="Shelf markup"
            rows={data.markup}
            rowKey={(m, i) => `${String(m.key)}-${i}`}
            columns={[
              { header: 'Item', dir: 'auto', search: true, value: (m) => String(m.item), render: (m) => String(m.item) },
              { header: 'Wholesale', num: true, value: (m) => Number(m.wholesale), render: (m) => money(Number(m.wholesale)) },
              { header: 'Shelf', num: true, value: (m) => Number(m.shelf), render: (m) => money(Number(m.shelf)) },
              { header: 'Markup', num: true, value: (m) => Number(m.markup), render: (m) => pct(Number(m.markup)) },
              { header: 'Stores', num: true, value: (m) => Number(m.stores), render: (m) => count(Number(m.stores)) },
            ]}
          />
        )}
      </Section>

      <Section title="All items" note="Choose an item to see its price history.">
        <DataTable<WholesaleItem>
          label="Items"
          rows={data.latest}
          rowKey={(i) => `${i.product_id}-${i.grade}`}
          columns={[
            { header: 'Item', dir: 'auto', search: true, value: (i) => `${i.item} ${i.name}`, render: (i) => <button type="button" className="link-button" aria-pressed={pickedId === String(i.product_id)} onClick={() => setPickedId(String(i.product_id))}>{i.item}</button> },
            { header: 'Variety', dir: 'auto', search: true, value: (i) => i.variety, render: (i) => i.variety },
            { header: 'Grade', value: (i) => i.grade, render: (i) => i.grade },
            { header: 'Price', num: true, value: (i) => i.price, render: (i) => <>{money(i.price)} <span className="muted small">/{i.basis}</span></> },
            { header: 'Change', num: true, value: (i) => i.change, render: (i) => <span className={i.change > 0 ? 'bad-text' : i.change < 0 ? 'good-text' : ''}>{pct(i.change)}</span> },
            { header: 'Vs last year', num: true, value: (i) => i.vs_year, render: (i) => pct(i.vs_year) },
          ]}
        />
      </Section>

      {picked && (
        <Section title={`${picked.item} · ${picked.variety}`} note="Monthly wholesale price, Tzrifin.">
          <button type="button" className="link-button" onClick={() => setPickedId('')}>Close</button>
          {past.loading && <Loading what="this item's history" />}
          {past.error && <Failed what="this history" error={past.error} retry={past.retry} />}
          {history && history.points.length === 0 && <p className="muted">No history for this item.</p>}
          {history && history.points.length > 0 && (
            <Line
              label={`Wholesale price history for ${picked.item}`}
              points={history.points.map((p) => ({ x: String(p.date).slice(0, 7), y: Number(p.price_a ?? p.price_m ?? 0) }))}
              format={(v) => money(v)}
            />
          )}
        </Section>
      )}
    </>
  )
}

function MoverList({ title, rows }: { title: string; rows: WholesaleItem[] }) {
  return (
    <div>
      <h3>{title}</h3>
      <ul className="plain">
        {rows.map((r) => (
          <li key={`${r.product_id}-${r.grade}`}>
            <span dir="auto">{r.item}</span> {r.variety && <span className="muted" dir="auto">· {r.variety}</span>}{' '}
            <span className={r.change > 0 ? 'bad-text' : 'good-text'}>{pct(r.change)}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
