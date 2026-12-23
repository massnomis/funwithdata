import { Link } from 'react-router'
import { Failed, Loading, Section } from '../components/ui'
import DataTable from '../components/DataTable'
import { useAsync } from '../lib/useAsync'
import { api, count, when, type Brand } from '../api'

export default function Chains() {
  const { data, error, loading, retry } = useAsync('brands', api.brands)
  const brands = data?.brands
  const days = data?.live_days ?? 7

  return (
    <>
      <h1 className="page-title">Chains</h1>
      <p className="lede">
        The retail groups publishing prices: their store banners, where they operate, how they price the staples, and how
        fresh their files are.
      </p>
      {error && <Failed what="chains" error={error} retry={retry} />}
      {loading && <Loading what="chains" />}
      {brands && (
        <Section title={`${brands.length} chains`}>
          <DataTable<Brand>
            label="Chains"
            rows={brands}
            rowKey={(b) => b.brand}
            rowClass={(b) => (b.live ? '' : 'muted-row')}
            columns={[
              {
                header: 'Chain',
                dir: 'auto',
                search: true,
                value: (b) => b.brand,
                render: (b) => (
                  <>
                    <Link to={`/chains/${encodeURIComponent(b.brand)}`}>{b.brand}</Link>
                    {!b.live && <span className="tag warn">no recent file</span>}
                  </>
                ),
              },
              { header: 'Stores', num: true, value: (b) => b.stores, render: (b) => count(b.stores) },
              { header: 'Banners', num: true, value: (b) => b.banners, render: (b) => count(b.banners) },
              { header: 'Towns', num: true, value: (b) => b.cities, render: (b) => count(b.cities) },
              { header: 'Newest file', value: (b) => b.last_update, render: (b) => <span className="small">{when(b.last_update)}</span> },
            ]}
          />
          <p className="muted small">
            Chains with no new file for over {days} days are left out of headline numbers, comparisons and deals.
          </p>
        </Section>
      )}
    </>
  )
}
