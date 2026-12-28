import { Link } from 'react-router'
import { Failed, Loading, Notice, PriceAge, Section, Stat, Stats } from '../components/ui'
import Choice from '../components/Choice'
import DataTable from '../components/DataTable'
import MapView from '../components/MapView'
import { api, count, money, pct, type Json } from '../api'
import { useAsync } from '../lib/useAsync'
import { useParam } from '../lib/useParam'
import { priceColor } from '../geo'

const vs = (v: number) => <span className={v < 0 ? 'good-text' : 'bad-text'}>{pct(v)}</span>

export default function Meat() {
  const [aisle, setAisle] = useParam('aisle', 'beef')
  const { data, error, loading, retry } = useAsync(aisle, () => api.meat(aisle))
  const best = data?.banners[0]
  const worst = data?.banners[data.banners.length - 1]

  return (
    <>
      <h1 className="page-title">Meat &amp; cheese</h1>
      <p className="lede">
        Beef and cheese priced per kilo at every banner. Each banner is scored on the same products by the average of its
        percent gaps. 100 is the national typical price per kilo; 95 means 5% cheaper on average.
      </p>
      <Choice label="Aisle" name="aisle" value={aisle} onChange={setAisle} options={(data?.aisles ?? [{ key: 'beef', label: 'Beef' }, { key: 'cheese', label: 'Cheese' }]).map((a) => [a.key, a.label])} />
      {error && <Failed what="prices per kilo" error={error} retry={retry} />}
      {error && <p className="muted small">A first load that times out keeps collecting on the server. Try again in a few minutes.</p>}
      {loading && <Loading what="prices per kilo at every store" slow="The first load collects every product from every chain and can take several minutes. You can leave this page; the work carries on." />}
      {data && data.not_collected && data.not_collected.length > 0 ? (
        <Notice>
          Not collected yet:{' '}
          {data.not_collected.map((term, i) => (
            <span key={term}>
              {i > 0 && ', '}
              <span dir="auto">{term}</span>
            </span>
          ))}
          . This page covers only the searches already collected; the missing ones will appear here once Supermarket Explorer has collected them.
        </Notice>
      ) : (
        data &&
        (data.refreshing || data.partial) && (
          <Notice>
            {data.partial ? 'Some products could not be priced, so this comparison is incomplete.' : 'Newer prices are being collected.'}
          </Notice>
        )
      )}
      {data && <PriceAge iso={data.prices_as_of ?? data.generated_at} />}
      {data && data.banners.length === 0 && (
        <Notice>No banner carries at least {data.min_products ?? 'enough'} of these products right now. Try again later.</Notice>
      )}
      {data && best && worst && (
        <>
          <Stats>
            <Stat label="Products compared" value={count(data.products_count)} />
            <Stat label="Banners ranked" value={count(data.banners.length)} />
            <Stat label="Cheapest" value={Number(best.index).toFixed(1)} tone="good" hint={String(best.banner)} />
            <Stat label="Priciest vs cheapest" value={`+${((Number(worst.index) / Number(best.index) - 1) * 100).toFixed(0)}%`} tone="bad" hint={String(worst.banner)} />
          </Stats>

          <Section title="Index by banner" note="Average percent gap. Each banner is compared only on the products it sells, so check the product count.">
            <DataTable<Json>
              key={aisle}
              label="Index by banner"
              rows={data.banners}
              rowKey={(b) => String(b.banner)}
              columns={[
                { header: 'Banner', dir: 'auto', search: true, value: (b) => String(b.banner), render: (b) => <Link to={`/chains/${encodeURIComponent(String(b.brand))}`}>{String(b.banner)}</Link> },
                { header: 'Index', num: true, value: (b) => Number(b.index), render: (b) => Number(b.index).toFixed(1) },
                { header: 'Vs typical', num: true, value: (b) => Number(b.vs_typical), render: (b) => vs(Number(b.vs_typical)) },
                { header: 'Products', num: true, value: (b) => Number(b.products), render: (b) => count(Number(b.products)) },
                { header: 'Stores', num: true, value: (b) => Number(b.stores), render: (b) => count(Number(b.stores)) },
              ]}
            />
          </Section>

          <Section title="Products" note="Each product's typical price per kilo across the chains, and where it is cheapest.">
            <DataTable<Json>
              key={aisle}
              label="Products"
              rows={data.products}
              rowKey={(p, i) => `${String(p.product)}-${i}`}
              pageSize={25}
              columns={[
                { header: 'Product', dir: 'auto', search: true, value: (p) => String(p.product), render: (p) => String(p.product) },
                { header: 'Typical ₪/kg', num: true, value: (p) => Number(p.typical_kg), render: (p) => money(Number(p.typical_kg)) },
                { header: 'Lowest ₪/kg', num: true, value: (p) => Number(p.cheapest_kg), render: (p) => money(Number(p.cheapest_kg)) },
                { header: 'Cheapest at', dir: 'auto', search: true, value: (p) => `${String(p.cheapest_banner)} ${String(p.cheapest_store)}`, render: (p) => `${String(p.cheapest_banner)}, ${String(p.cheapest_store)}` },
                { header: 'Stores', num: true, value: (p) => Number(p.stores), render: (p) => count(Number(p.stores)) },
              ]}
            />
          </Section>

          {data.towns.length > 0 && (
            <Section title="Price by town" note="Each town's average gap to the national typical price per kilo.">
              <MapView
                label="Towns by price per kilo"
                dots={data.towns.map((t) => ({ lat: Number(t.lat), lon: Number(t.lon), radius: 4, color: priceColor(0.5 + Number(t.vs) / 40), title: `${String(t.city_en)}: ${pct(Number(t.vs))} vs typical` }))}
                legend={<span className="small">Green cheaper than typical, amber typical, red dearer; grey = no data.</span>}
              />
              <DataTable<Json>
                key={aisle}
                label="Price by town"
                rows={data.towns}
                rowKey={(t, i) => `${String(t.city_en)}-${i}`}
                pageSize={25}
                columns={[
                  { header: 'Town', dir: 'auto', search: true, value: (t) => String(t.city_en), render: (t) => String(t.city_en) },
                  { header: 'Stores', num: true, value: (t) => Number(t.stores), render: (t) => count(Number(t.stores)) },
                  { header: 'Vs typical', num: true, value: (t) => Number(t.vs), render: (t) => vs(Number(t.vs)) },
                ]}
              />
            </Section>
          )}
        </>
      )}
    </>
  )
}
