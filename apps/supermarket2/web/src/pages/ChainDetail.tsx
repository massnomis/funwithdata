import { Link, useParams } from 'react-router'
import { Bars, Bilingual, Failed, Loading, Notice, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import { useAsync } from '../lib/useAsync'
import { api, ApiError, count, pct, when, type IndexRow, type Json } from '../api'
import StoreMap from '../components/StoreMap'

export default function ChainDetail() {
  const { brand: name = '' } = useParams()
  const { data, error, retry } = useAsync(name, () => api.brand(name))

  if (error) {
    if (!(error instanceof ApiError) || error.status !== 404) return <Failed what="this chain" error={error} retry={retry} />
    return (
      <Notice tone="error">
        <Bilingual text={error.detail} /> <Link to="/chains">Back to chains</Link>
      </Notice>
    )
  }
  if (!data) return <Loading what={name} />

  const towns = [...data.towns].sort((a, b) => b.stores - a.stores)
  return (
    <>
      <Link to="/chains" className="back">← All chains</Link>
      <h1 className="page-title" dir="auto">{data.brand}</h1>
      <Stats>
        <Stat label="Stores" value={count(data.stores)} />
        <Stat label="Banners" value={count(data.banners_count)} />
        <Stat label="Towns" value={count(data.towns_count)} />
        <Stat label="Products per store" value={count(Math.round(data.per_store))} />
      </Stats>
      <p className="muted small">
        Newest file {when(data.last_update)}
        {!data.live && ' · no recent file, so this chain is left out of headline numbers and comparisons'}
      </p>
      {data.warnings.map((w, i) => (
        <Notice key={`${w.en}-${i}`}>
          <Bilingual text={w} />
        </Notice>
      ))}

      {data.staples_index.length > 0 && (
        <Section title="Staples index" note="100 is the national typical price for the staples. Below 100 is cheaper.">
          <DataTable<IndexRow>
            label="Staples index for this chain"
            rows={data.staples_index}
            rowKey={(r) => r.banner}
            columns={[
              { header: 'Banner', dir: 'auto', value: (r) => r.banner, render: (r) => r.banner },
              { header: 'Index', num: true, value: (r) => r.index, render: (r) => r.index.toFixed(1) },
              { header: 'Vs typical', num: true, value: (r) => r.vs_typical, render: (r) => pct(r.vs_typical) },
              { header: 'Staples', num: true, value: (r) => r.items, render: (r) => r.items },
            ]}
          />
        </Section>
      )}

      <Section title="Banners" note="Each banner is a separate price feed with its own stores and prices.">
        <DataTable<Json>
          label="Banners"
          rows={data.banners}
          rowKey={(b, i) => `${String(b.banner)}-${i}`}
          columns={[
            { header: 'Banner', dir: 'auto', value: (b) => String(b.banner), render: (b) => String(b.banner) },
            { header: 'Stores', num: true, value: (b) => Number(b.stores), render: (b) => count(Number(b.stores)) },
            { header: 'Shelf prices', num: true, value: (b) => Number(b.listings), render: (b) => count(Number(b.listings)) },
            { header: 'Deal rows', num: true, value: (b) => Number(b.promo_rows), render: (b) => count(Number(b.promo_rows)) },
            { header: 'Freshness', value: (b) => String(b.status ?? ''), render: (b) => String(b.status ?? '—') },
          ]}
        />
      </Section>

      <Section title="On the map" note="Towns are shaded by how many of this chain's stores they have.">
        <StoreMap label={`${data.brand} stores`} filters={{ brand: data.brand }} areas />
      </Section>
      <Section title="Where it operates" note="Towns and councils with its stores.">
        <Bars
          rows={towns.slice(0, 15).map((t) => ({ label: t.area, value: t.stores }))}
          format={(v) => count(v)}
        />
      </Section>
    </>
  )
}
