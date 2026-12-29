import { Failed, Loading, Notice, PriceAge, Section, Stat, Stats } from '../components/ui'
import DataTable, { type Column } from '../components/DataTable'
import { useAsync } from '../lib/useAsync'
import { api, count, pct, type Json } from '../api'
import MapView from '../components/MapView'
import { pointOf } from '../geo'

const tierClass = (t: unknown) => (t === 'Discount' ? 'good-text' : t === 'Premium' ? 'bad-text' : '')

export default function Assortment() {
  const { data, error, retry } = useAsync('assortment', api.assortment)

  if (error) return <Failed what="this page" error={error} retry={retry} />
  if (!data) return <Loading what="who sells what" slow="This compares the whole catalogue and can take a minute." />
  if (!data.ready) return <Notice>{data.message}</Notice>

  type GridRow = (typeof data.grid)[number]
  const aisle = (name: string): Column<GridRow> => {
    const value = (row: GridRow) => (row.cells[name] === null || row.cells[name] === undefined ? null : Number(row.cells[name]))
    return {
      header: <span dir="auto">{name}</span>,
      num: true,
      value,
      render: (row) => {
        const n = value(row)
        return n === null ? '' : <span className={n < 0 ? 'good-text' : 'bad-text'}>{pct(n)}</span>
      },
    }
  }

  return (
    <>
      <h1 className="page-title">Who sells what</h1>
      <p className="lede">
        Which banners sell which products, and what that says about each one: how its prices compare with the typical
        price, how wide its range is, and which aisles it is strong, thin, cheap or dear in.
      </p>
      <PriceAge iso={data.prices_as_of} />
      <Stats>
        <Stat label="Items compared" value={data.items_compared === null ? '—' : count(data.items_compared)} hint="Catalogue products plus fruit and vegetables" />
        <Stat label="Banners profiled" value={count(data.banners_profiled)} hint={`Banners with at least ${data.min_profile_stores} pricing stores`} />
        <Stat label="Stores profiled" value={count(data.stores_profiled)} />
        <Stat
          label="Discount · mid · premium"
          value={`${data.tiers['Discount'] ?? 0} · ${data.tiers['Mid-priced'] ?? 0} · ${data.tiers['Premium'] ?? 0}`}
          hint={`Discount: ${Math.abs(data.tier_rules.discount_at)}% or more under typical. Premium: ${data.tier_rules.premium_at}% or more over.`}
        />
      </Stats>
      {!data.has_store_prices && (
        <Notice>Store-by-store catalogue prices arrive with the next catalogue build; until then store profiles use fruit and vegetable prices only.</Notice>
      )}

      <Section title="How the chains differ">
        <ul className="notes">
          {data.differences.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </Section>

      <Section title="Banner profiles" note="Level is the banner's average gap to the typical price. Breadth is how much of the catalogue it sells.">
        <DataTable<Json>
          label="Banner profiles"
          rows={data.banners}
          rowKey={(b) => String(b.banner)}
          rowClass={(b) => (b.ranked ? '' : 'muted-row')}
          columns={[
            { header: 'Banner', dir: 'auto', search: true, value: (b) => String(b.banner), render: (b) => String(b.banner) },
            { header: 'Tier', value: (b) => String(b.tier ?? ''), render: (b) => <span className={tierClass(b.tier)}>{String(b.tier ?? '—')}</span> },
            { header: 'Level', num: true, value: (b) => Number(b.level), render: (b) => pct(Number(b.level)) },
            { header: 'Stores', num: true, value: (b) => Number(b.stores), render: (b) => count(Number(b.stores)) },
            { header: 'Range', value: (b) => String(b.range ?? ''), render: (b) => String(b.range ?? '—') },
            { header: 'Strong in', dir: 'auto', render: (b) => listText(b.strong) },
            { header: 'Thin in', dir: 'auto', render: (b) => listText(b.thin) },
          ]}
        />
      </Section>

      <Section title="Aisle profile" note="Each cell is the banner's gap to the typical price in that aisle. Green cheaper, red dearer.">
        <DataTable<GridRow>
          label="Aisle profile"
          rows={data.grid}
          rowKey={(row) => row.banner}
          columns={[{ header: 'Banner', dir: 'auto', search: true, value: (row) => row.banner, render: (row) => row.banner }, ...data.aisles.map(aisle)]}
        />
      </Section>

      <Section title="On the map" note="Each dot is a store, coloured by its tier: green discount, grey mid-priced, red premium.">
        <MapView
          label="Stores by price tier"
          dots={data.map.flatMap((s) => {
            const p = pointOf(s)
            if (!p) return []
            const color = s.tier === 'Discount' ? '#4ccb7a' : s.tier === 'Premium' ? '#e5484d' : '#8a8a8a'
            return [{ lat: p.lat, lon: p.lon, radius: 2.2, color, title: `${String(s.banner)} · ${String(s.store_name)}: ${String(s.tier ?? '')}` }]
          })}
        />
      </Section>
      <Section title="Stores" note="Each store against its own banner's average.">
        <DataTable<Json>
          label="Stores"
          rows={data.stores}
          rowKey={(s) => String(s.store_id)}
          columns={[
            { header: 'Store', dir: 'auto', search: true, value: (s) => String(s.store_name), render: (s) => String(s.store_name) },
            { header: 'Banner', dir: 'auto', search: true, value: (s) => String(s.banner), render: (s) => String(s.banner) },
            { header: 'Town', dir: 'auto', search: true, value: (s) => String(s.city_en || ''), render: (s) => String(s.city_en || '—') },
            { header: 'Tier', value: (s) => String(s.tier ?? ''), render: (s) => <span className={tierClass(s.tier)}>{String(s.tier ?? '—')}</span> },
            { header: 'Level', num: true, value: (s) => Number(s.level), render: (s) => pct(Number(s.level)) },
          ]}
        />
      </Section>
    </>
  )
}

function listText(v: unknown): string {
  return Array.isArray(v) ? v.join(', ') : typeof v === 'string' ? v : '—'
}
