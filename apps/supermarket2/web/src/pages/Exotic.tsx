import { Failed, Loading, Notice, PriceAge, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'
import { api, count, money, pct, type Json } from '../api'
import { ItemMap } from './Season'

export default function Exotic() {
  const [key, setKey] = useParam('item')
  const all = useAsync('exotic', api.exotic)
  const item = useAsync(key || null, () => api.exoticItem(key))
  const data = all.data
  const detail = item.data

  if (all.error) return <Failed what="exotic fruit prices" error={all.error} retry={all.retry} />
  if (!data) return <Loading what="exotic fruit prices" slow="Prices are being collected from every store." />
  if (!data.ready) return <Notice>{data.message}</Notice>

  const top = data.markups[0]
  return (
    <>
      <h1 className="page-title">Exotic fruit</h1>
      <p className="lede">
        Dragon fruit, mango, passion fruit, lychee and the rest: every chain's and store's price, the wholesale market price
        and the markup, who carries what, and where each is cheapest right now.
      </p>
      <PriceAge iso={data.prices_as_of} />
      {data.wholesale_as_of && (
        <p className="muted small">Wholesale prices are from the Tzrifin market survey of {data.wholesale_as_of}.</p>
      )}
      <Stats>
        <Stat label="Fruits priced" value={`${data.fruits_priced} of ${data.fruits_total}`} hint={data.not_priced.length ? `Not in today's files: ${data.not_priced.map((n) => String(n.item)).join(', ')}` : undefined} />
        <Stat label="Stores selling any" value={count(data.stores_selling)} />
        {top && <Stat label="Biggest markup" value={pct(Number(top.markup))} hint={`${String(top.key)}: market to shelf`} tone="bad" />}
      </Stats>

      <Section title="Prices" note="Select a fruit for its prices by chain and by store.">
        <DataTable<Json>
          label="Exotic fruit prices"
          rows={data.lineup}
          rowKey={(f) => String(f.key)}
          columns={[
            { header: 'Fruit', search: true, value: (f) => String(f.item), render: (f) => <button type="button" className="link-button" aria-pressed={key === String(f.key)} onClick={() => setKey(String(f.key))}>{String(f.emoji ?? '')} {String(f.item)}</button> },
            { header: 'Typical', num: true, value: (f) => (f.priced === true ? Number(f.typical) : null), render: (f) => (f.priced === true ? `${money(Number(f.typical))} /${String(f.basis)}` : '—') },
            { header: 'Cheapest brand', num: true, value: (f) => (f.priced === true ? Number(f.cheapest_brand_price) : null), render: (f) => <>{f.priced === true ? money(Number(f.cheapest_brand_price)) : '—'} <span className="muted small" dir="auto">{String(f.cheapest_brand ?? '')}</span></> },
            { header: 'Stores', num: true, value: (f) => Number(f.stores), render: (f) => count(Number(f.stores)) },
            { header: 'Cheapest store', dir: 'auto', render: (f) => (f.priced === true ? `${String(f.cheapest_store_banner ?? '')} · ${String(f.cheapest_store ?? '')}` : '—') },
          ]}
        />
      </Section>

      {key && (
        <Section title={`${key}: by chain`}>
          <button type="button" className="link-button" onClick={() => setKey('')}>Close</button>
          {item.loading && <Loading what="this fruit" />}
          {item.error && <Failed what="this fruit" error={item.error} retry={item.retry} />}
          {detail && (
            <>
              <PriceAge iso={detail.prices_as_of} />
              <ItemMap rows={detail.map as Json[]} />
              <DataTable<Json>
                label="By chain"
                rows={detail.chains}
                rowKey={(c, i) => `${String(c.brand)}-${i}`}
                columns={[
                  { header: 'Chain', dir: 'auto', search: true, value: (c) => String(c.brand), render: (c) => String(c.brand) },
                  { header: 'Stores', num: true, value: (c) => Number(c.stores), render: (c) => count(Number(c.stores)) },
                  { header: 'Lowest', num: true, value: (c) => Number(c.min), render: (c) => money(Number(c.min)) },
                  { header: 'Median', num: true, value: (c) => Number(c.median), render: (c) => money(Number(c.median)) },
                  { header: 'Highest', num: true, value: (c) => Number(c.max), render: (c) => money(Number(c.max)) },
                ]}
              />
            </>
          )}
        </Section>
      )}

      <Section title="Market to shelf" note="Tzrifin wholesale price against the typical shelf price.">
        <DataTable<Json>
          label="Market to shelf"
          rows={data.markups}
          rowKey={(m, i) => `${String(m.key)}-${i}`}
          columns={[
            { header: 'Fruit', dir: 'auto', search: true, value: (m) => String(m.key), render: (m) => String(m.key) },
            { header: 'Wholesale', num: true, value: (m) => Number(m.wholesale), render: (m) => <>{money(Number(m.wholesale))} <span className="muted small">/{String(m.basis)}</span></> },
            { header: 'Shelf', num: true, value: (m) => Number(m.shelf), render: (m) => money(Number(m.shelf)) },
            { header: 'Markup', num: true, value: (m) => Number(m.markup), render: (m) => pct(Number(m.markup)) },
          ]}
        />
      </Section>

      <Section title="Who carries what" note="Share of exotic fruits each chain sells fresh.">
        <DataTable<Json>
          label="Chains carrying exotic fruit"
          rows={data.chains}
          rowKey={(_, i) => String(i)}
          columns={[
            { header: 'Chain', dir: 'auto', search: true, value: (c) => String(c.brand), render: (c) => String(c.brand) },
            { header: 'Fruits', num: true, value: (c) => Number(c.fruits), render: (c) => `${String(c.fruits)} of ${String(c.of)}` },
            { header: 'Average share', num: true, value: (c) => Number(c.avg_share), render: (c) => pct(Number(c.avg_share) * 100) },
          ]}
        />
      </Section>
    </>
  )
}
