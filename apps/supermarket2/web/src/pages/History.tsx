import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { Failed, Line, Loading, Notice, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import Choice from '../components/Choice'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'
import { api, money, count, type Json } from '../api'

export default function History() {
  const [tab, setTab] = useParam('source', 'shelf')
  return (
    <>
      <h1 className="page-title">Price history</h1>
      <p className="lede">
        Shelf prices over time from the files every food chain publishes, as collected by over.org.il, plus longer-term
        wholesale and staple series.
      </p>
      <Choice label="Source" name="source" value={tab} onChange={setTab} options={[['shelf', 'Supermarket shelf'], ['tzrifin', 'Tzrifin wholesale'], ['staples', 'Staples']]} />
      {tab === 'shelf' && <ShelfTab />}
      {tab === 'staples' && <StaplesTab />}
      {tab === 'tzrifin' && (
        <Section title="Tzrifin wholesale">
          <p>
            Wholesale prices and their monthly history are on the <Link to="/wholesale">Wholesale</Link> page: pick any item
            there to see its line.
          </p>
        </Section>
      )}
    </>
  )
}

function ShelfTab() {
  const [code, setCode] = useParam('code')
  const [q, setQ] = useState('')
  const [query, setQuery] = useState('')

  useEffect(() => {
    const id = setTimeout(() => setQuery(q.trim()), 350)
    return () => clearTimeout(id)
  }, [q])

  const search = useAsync(query.length >= 2 ? query : null, () => api.shelfSearch(query))
  const items = (search.data?.items ?? []) as { item_code: string; names: string[] }[]
  const history = useAsync(code || null, () => api.shelfHistory(code))

  return (
    <>
      <Section title="Find a product" note="Type a Hebrew or English name, or a barcode.">
        <div className="controls">
          <label className="grow">
            Product
            <input type="search" dir="auto" value={q} onChange={(e) => setQ(e.target.value)} placeholder="חלב תנובה 3%" />
          </label>
        </div>
        {search.loading && <Loading what="matches" />}
        {search.error && <Failed what="matches" error={search.error} retry={search.retry} />}
        {search.data && items.length === 0 && <p className="empty">No product with that name in the history records.</p>}
        {items.length > 0 && (
          <ul className="plain">
            {items.slice(0, 12).map((it) => (
              <li key={it.item_code}>
                <button type="button" className="link-button" onClick={() => setCode(it.item_code)} dir="auto">
                  {it.names?.[0] ?? it.item_code}
                </button>
              </li>
            ))}
          </ul>
        )}
      </Section>
      {history.error && <Failed what="this price history" error={history.error} retry={history.retry} />}
      {history.loading && <Loading what="every chain's price history" slow="The first look at a product can take a minute." />}
      {history.data && <ShelfDetail data={history.data} />}
    </>
  )
}

function ShelfDetail({ data }: { data: Awaited<ReturnType<typeof api.shelfHistory>> }) {
  const chains = [...new Set(data.steps.map((s) => String(s.chain)))].slice(0, 6)
  return (
    <>
      {data.truncated && <Notice>over.org.il returned a partial history for this product.</Notice>}
      {data.record_start && <p className="muted small">Record starts {data.record_start}.</p>}
      <Section title="Current shelf price by chain">
        <DataTable<Json>
          label="Current prices by chain"
          rows={data.current}
          rowKey={(c, i) => `${String(c.chain_name)}-${i}`}
          columns={[
            { header: 'Chain', dir: 'auto', search: true, value: (c) => String(c.chain_name), render: (c) => String(c.chain_name) },
            { header: 'Stores', num: true, value: (c) => Number(c.stores), render: (c) => count(Number(c.stores)) },
            { header: 'Cheapest', num: true, value: (c) => Number(c.min), render: (c) => money(Number(c.min)) },
            { header: 'Typical', num: true, value: (c) => Number(c.median), render: (c) => money(Number(c.median)) },
            { header: 'Dearest', num: true, value: (c) => Number(c.max), render: (c) => money(Number(c.max)) },
          ]}
        />
      </Section>
      {chains.length > 0 && (
        <Section title="Price over time" note="Each chain's cheapest store price, step by step.">
          {chains.map((chain) => {
            const pts = data.steps
              .filter((s) => String(s.chain) === chain && s.band === 'min_price')
              .map((s) => ({ x: String(s.date).slice(0, 10), y: Number(s.price) }))
              .filter((p) => Number.isFinite(p.y))
            return (
              <div key={chain} className="chart-block">
                <h3 dir="auto">{chain}</h3>
                <Line label={`${chain} price over time`} points={pts} format={(v) => money(v)} />
              </div>
            )
          })}
        </Section>
      )}
      {data.promotions.length > 0 && (
        <Section title="Promotions">
          <DataTable<Json>
            label="Promotions"
            rows={data.promotions}
            rowKey={(_, i) => String(i)}
            pageSize={25}
            columns={[
              { header: 'Chain', dir: 'auto', search: true, value: (p) => String(p.chain_name ?? p.chain ?? ''), render: (p) => String(p.chain_name ?? p.chain ?? '') },
              { header: 'Deal', dir: 'auto', search: true, value: (p) => String(p.description ?? ''), render: (p) => String(p.description ?? '') },
              { header: 'Price', num: true, value: (p) => Number(p.discounted_price), render: (p) => money(Number(p.discounted_price)) },
            ]}
          />
        </Section>
      )}
    </>
  )
}

function StaplesTab() {
  const [picked, setBc] = useParam('staple')
  const list = useAsync('staples', api.staples)
  const popular = useAsync('popular-history', api.popularHistory)
  const staples = list.data?.items ?? []
  const seen = new Set(staples.map((i) => i.barcode))
  const items = [
    ...staples,
    ...(popular.data?.items ?? [])
      .filter((i) => !seen.has(i.barcode))
      .map((i) => ({ barcode: i.barcode, label: `${i.name} · ${count(i.stores)} stores`, emoji: '★' })),
  ]
  const bc = picked || items[0]?.barcode || ''
  const series = useAsync(bc || null, () => api.stapleHistory(bc))
  const data = series.data

  return (
    <>
      <Section title="Staples & top-100 popular" note="Older months use the stores' current prices and the day each last changed. Thin months are left out.">
        <div className="controls">
          <label>
            Item
            <select value={bc} onChange={(e) => setBc(e.target.value)}>
              {items.map((i) => (
                <option key={i.barcode} value={i.barcode}>
                  {i.emoji} {i.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      </Section>
      {list.error && <Failed what="the staples list" error={list.error} retry={list.retry} />}
      {series.error && <Failed what="this staple" error={series.error} retry={series.retry} />}
      {series.loading && <Loading what="this staple's history" />}
      {data && (
        <>
          <Stats>
            <Stat label="Stores now" value={count(data.stores_now)} />
            <Stat label="Months shown" value={count(data.points.length)} />
          </Stats>
          <Line
            label="Typical shelf price over time"
            points={data.points.map((p) => ({ x: String(p.date).slice(0, 7), y: Number(p.typical) }))}
            format={(v) => money(v)}
          />
        </>
      )}
    </>
  )
}
