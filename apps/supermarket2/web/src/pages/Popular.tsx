import { useState } from 'react'
import { Link } from 'react-router'
import { Failed, Loading, PriceAge, Section } from '../components/ui'
import { api, count, money, type PopularItem } from '../api'
import { addToBasket } from '../lib/basket'
import { useAsync } from '../lib/useAsync'

export default function Popular() {
  const [category, setCategory] = useState('')
  const data = useAsync(category, () => api.popular(100, category || undefined))
  return (
    <>
      <h1 className="page-title">Popular items</h1>
      <p className="lede">
        The collected everyday products stocked by the most stores, with the
        price spread across everyone. Popular means widely stocked — we
        have no sales figures.
      </p>
      {data.error ? (
        <Failed what="popular items" error={data.error} retry={data.retry} />
      ) : !data.data ? (
        <Loading what="popular items" />
      ) : (
        <Section title={`Top ${count(data.data.items.length)}`} note={data.data.note}>
          <PriceAge iso={data.data.prices_as_of} />
          <label className="field">
            Aisle
            <select value={category} onChange={(e) => setCategory(e.target.value)}>
              <option value="">All aisles</option>
              {data.data.categories.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </label>
          <ul className="results">
            {data.data.items.map((r) => (
              <PopularRow key={r.barcode} r={r} />
            ))}
          </ul>
        </Section>
      )}
    </>
  )
}

function PopularRow({ r }: { r: PopularItem }) {
  const [added, setAdded] = useState(false)
  return (
    <li className="pair">
      <Link to={`/products/${r.barcode}`}>
        <span className="result-name" dir="auto">#{r.rank} {r.name || r.barcode}</span>
        <span className="result-meta">
          {count(r.stores)} stores · {count(r.banners)} chains · typical {money(r.typical)}
          {r.min !== null && r.max !== null
            ? ` · ${money(r.min)}–${money(r.max)}${r.spread_pct !== null ? ` (${r.spread_pct}% spread)` : ''}`
            : ''}
        </span>
        {r.cheapest_banner && (
          <span className="result-meta">
            Cheapest store: <span dir="auto">{r.cheapest_banner}</span>{r.cheapest_store ? <> · <span dir="auto">{r.cheapest_store}</span></> : null}
            {r.cheapest_city ? <> · <span dir="auto">{r.cheapest_city}</span></> : null}
          </span>
        )}
      </Link>
      <button
        type="button"
        className="secondary"
        onClick={() => { addToBasket(r.barcode, r.name || r.barcode); setAdded(true) }}
      >
        {added ? 'Added ✓' : 'Add to basket'}
      </button>
    </li>
  )
}
