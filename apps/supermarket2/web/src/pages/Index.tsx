import { Link } from 'react-router'
import { Failed, Loading, Section } from '../components/ui'
import DataTable from '../components/DataTable'
import Choice from '../components/Choice'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'
import { api, pct, count, type IndexRow } from '../api'

const SIZES = [
  { label: 'All banners', min: 1 },
  { label: '5+ stores', min: 5 },
  { label: '20+ stores', min: 20 },
]

export default function Index() {
  const [min, setMin] = useParam('min_stores', '5')
  const { data, error, loading, retry } = useAsync(min, () => api.index(Number(min) || 5))
  const rows = data?.rows

  return (
    <>
      <h1 className="page-title">Staples index</h1>
      <p className="lede">
        100 is the national typical price for the 16 staples. Below 100 is cheaper. Each banner is compared on the staples
        it carries.
      </p>
      <Choice label="Banner size" name="size" value={min} onChange={setMin} options={SIZES.map((s) => [String(s.min), s.label])} />
      {error && <Failed what="the index" error={error} retry={retry} />}
      {loading && <Loading what="the staples index" slow="The first load collects 16 products from every chain." />}
      {rows && (
        <Section title={`${count(rows.length)} banners`} note="Select a column heading to sort.">
          <DataTable<IndexRow>
            label="Staples index"
            rows={rows}
            rowKey={(r) => r.banner}
            columns={[
              { header: 'Banner', dir: 'auto', search: true, value: (r) => r.banner, render: (r) => <Link to={`/chains/${encodeURIComponent(r.brand)}`}>{r.banner}</Link> },
              { header: 'Index', num: true, value: (r) => r.index, render: (r) => r.index.toFixed(1) },
              { header: 'Vs typical', num: true, value: (r) => r.vs_typical, render: (r) => <span className={r.vs_typical < 0 ? 'good-text' : 'bad-text'}>{pct(r.vs_typical)}</span> },
              { header: 'Staples', num: true, value: (r) => r.items, render: (r) => r.items },
              { header: 'Stores', num: true, value: (r) => r.stores, render: (r) => r.stores },
            ]}
          />
        </Section>
      )}
    </>
  )
}
