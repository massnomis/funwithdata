import { Link } from 'react-router'
import SearchBox from '../components/SearchBox'
import { Failed, Loading, Stat, Stats } from '../components/ui'
import PlaceBar from '../components/PlaceBar'
import { useAsync } from '../lib/useAsync'
import { usePlaceParam } from '../lib/place'
import { api, count } from '../api'
import { priceAge } from '../lib/age'
import StoreMap from '../components/StoreMap'

const examples = [
  { label: 'Cottage cheese', q: 'קוטג' },
  { label: 'Bamba', q: 'במבה' },
  { label: 'Hummus', q: 'חומוס' },
  { label: 'Nutella', q: 'נוטלה' },
]

export default function Overview() {
  const { data, error, loading, retry } = useAsync('overview', api.overview)
  const { area, hood } = usePlaceParam()
  const here = new URLSearchParams()
  if (area) here.set('area', area)
  if (hood !== null) here.set('hood', String(hood))
  const at = here.size ? `?${here}` : ''

  return (
    <>
      <section className="hero">
        <h1>What things cost, and where it's cheapest.</h1>
        <p className="lede">
          Every Israeli food chain publishes its prices every day. This turns those files into answers: one product,
          every chain, every store.
        </p>
        <SearchBox autoFocus />
        <ul className="examples" aria-label="Examples">
          {examples.map((ex) => (
            <li key={ex.q}>
              <Link to={`/search?q=${encodeURIComponent(ex.q)}`}>{ex.label}</Link>
            </li>
          ))}
        </ul>
      </section>

      <section className="section" aria-label="Shop near you">
        <PlaceBar />
        <p className="shortcuts">
          <Link to={`/deals${at}`}>Deals here</Link>
          <Link to={`/basket${at}`}>Price a basket here</Link>
          <Link to={`/stores${at}`}>Stores here</Link>
        </p>
      </section>

      {error && <Failed what="coverage figures" error={error} retry={retry} />}
      {loading && <Loading what="coverage" />}
      {data && <p className="muted small">{priceAge(data.newest_file)}</p>}
      {data && (
        <Stats>
          <Stat label="Chains" value={count(data.chains)} hint={`${data.live_chains} publishing in the last ${data.live_days} days`} />
          <Stat label="Stores publishing" value={count(data.stores)} />
          <Stat label="Towns" value={count(data.towns)} />
          <Stat
            label="Data status"
            value={data.pipeline_status}
            tone={data.pipeline_status === 'healthy' ? 'good' : 'bad'}
            hint={`${data.stale_feeds} feeds with no recent file`}
          />
        </Stats>
      )}
      <section className="section">
        <h2>Where the stores are</h2>
        <p className="muted small">Every store that publishes its prices, one dot each.</p>
        <StoreMap label="All stores that publish prices" height={480} />
      </section>
      <p className="muted small browse-links">
        Browse by <Link to="/chains">chain</Link>, the <Link to="/index">staples index</Link>, or today's{' '}
        <Link to="/deals">deals</Link>.
      </p>
    </>
  )
}
