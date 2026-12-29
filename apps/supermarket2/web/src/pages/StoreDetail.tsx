import { Link, useParams, useSearchParams } from 'react-router'
import { Failed, Loading, Notice, PriceAge, Stat, Stats } from '../components/ui'
import { useAsync } from '../lib/useAsync'
import { api, money, count } from '../api'

type TownStore = { banner: string; store: string } | null

export default function StoreDetail() {
  const { storeId = '' } = useParams()
  const [params] = useSearchParams()
  const barcode = params.get('barcode') ?? ''
  const { data: price, error, loading, retry } = useAsync(barcode ? `${storeId}/${barcode}` : null, () => api.storePrice(storeId, barcode))

  const town = price?.town_cheapest_store as TownStore | undefined
  const townHint = town ? `${town.banner}, ${town.store}` : undefined

  return (
    <>
      <Link to="/stores" className="back">← Store finder</Link>
      <h1 className="page-title">Store price</h1>
      {!barcode && (
        <p className="muted">
          Open a store from a product's price list to see how its price for that product ranks. Or{' '}
          <Link to="/search">search for a product</Link> first.
        </p>
      )}
      {error && <Failed what="this price" error={error} retry={retry} />}
      {loading && <Loading what="this store's price" />}
      {price && !price.found && (
        <Notice>This store doesn't publish a current price for that product.</Notice>
      )}
      {price && price.found && (
        <>
          <Stats>
            <Stat label="Price here" value={money(Number(price.price))} tone={Number(price.price) <= Number(price.typical) ? 'good' : 'bad'} />
            <Stat label="Typical in Israel" value={money(Number(price.typical))} />
            <Stat
              label="Cheapest in town"
              value={price.town_cheapest === null ? '—' : money(Number(price.town_cheapest))}
              hint={townHint}
            />
            <Stat label="Rank in Israel" value={`${count(Number(price.rank))} of ${count(Number(price.of))}`} hint="1 = cheapest store in the country" />
          </Stats>
          <PriceAge iso={typeof price.prices_as_of === 'string' ? price.prices_as_of : null} />
          <p>
            <Link to={`/products/${String(price.barcode)}`}>Full price comparison for this product</Link>
          </p>
        </>
      )}
    </>
  )
}
