import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import SearchBox from '../components/SearchBox'
import { Failed, ListAge, Loading, NotCollected, PriceAge, Section } from '../components/ui'
import { api, count, money, notCollected, type SearchItem } from '../api'
import { useAsync } from '../lib/useAsync'

export default function Search() {
  const [params] = useSearchParams()
  const q = (params.get('q') ?? '').trim()
  return (
    <>
      <h1 className="page-title">Compare prices</h1>
      <SearchBox key={q} initial={q} autoFocus={!q} />
      {q.length < 2 ? <p className="muted">Type at least two letters in Hebrew or English, or paste a barcode.</p> : <Results key={q} q={q} />}
    </>
  )
}

function Results({ q }: { q: string }) {
  const first = useAsync(q, () => api.search(q))
  const polls = useRef(0)
  const collecting = first.data?.state === 'collecting'
  useEffect(() => {
    if (!collecting || polls.current >= 36) return
    const t = setTimeout(() => { polls.current += 1; first.retry() }, 5000)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collecting, first.data])
  const [extra, setExtra] = useState<{ rows: SearchItem[]; busy: boolean; error: string }>({ rows: [], busy: false, error: '' })
  if (first.error && notCollected(first.error))
    return <NotCollected what={`prices for “${q}”`} retry={first.retry} />
  if (first.error) return <Failed what="search results" error={first.error} retry={first.retry} />
  if (!first.data) return <Loading what="matches" slow="A new word is searched across every chain." />

  const data = first.data
  const items = [...data.results, ...extra.rows]
  if (items.length === 0 && collecting) return <NotCollected what={`prices for “${q}”`} retry={first.retry} />
  if (items.length === 0) return <p className="empty">Nothing found for “{q}”. Try a shorter word, or the Hebrew spelling.</p>

  const loadMore = () => {
    setExtra((cur) => ({ ...cur, busy: true, error: '' }))
    api.search(q, items.length).then(
      (d) => setExtra((cur) => ({ rows: [...cur.rows, ...d.results], busy: false, error: '' })),
      (e: Error) => setExtra((cur) => ({ ...cur, busy: false, error: e.message })),
    )
  }

  return (
    <Section title={`${count(data.count)} matches`} note="Most widely stocked first: products in more stores come first.">
      {/* The list and any typical prices in it were collected at different
          times; each line dates only what it names. An older server sends
          the list time as prices_as_of, so without results_as_of that field
          is read as the list time unless the answer is the catalogue
          subset, whose prices it really dates. */}
      {data.results_as_of ? (
        <>
          <ListAge iso={data.results_as_of} />
          {data.prices_as_of && data.prices_as_of !== data.results_as_of && <PriceAge iso={data.prices_as_of} />}
        </>
      ) : data.source === 'catalogue' ? (
        <PriceAge iso={data.prices_as_of} />
      ) : (
        <ListAge iso={data.prices_as_of} />
      )}
      <ul className="results">
        {items.map((r) => (
          <li key={r.barcode}>
            <Link to={`/products/${r.barcode}`}>
              <span className="result-name" dir="auto">{r.name || r.barcode}</span>
              {r.manufacturer && <span className="result-meta" dir="auto">{r.manufacturer}</span>}
              <span className="result-meta">
                {r.stores ? `${count(r.stores)} stores` : `${count(r.feeds)} chain listing${r.feeds === 1 ? '' : 's'}`}
                {/* A typical price only rides along for catalogue products;
                    a staple outside that subset still has prices on its
                    product page. Say so — silence reads as no price. */}
                {r.typical ? ` · typical ${money(r.typical)}` : ' · open to compare prices'}
              </span>
            </Link>
          </li>
        ))}
      </ul>
      {items.length < data.count && (
        <div className="load-more">
          {data.offset !== undefined ? (
            <button type="button" className="secondary" disabled={extra.busy} onClick={loadMore}>
              {extra.busy ? 'Loading…' : `Load more (${count(items.length)} of ${count(data.count)} shown)`}
            </button>
          ) : (
            <p className="muted small">Showing the first {count(items.length)} of {count(data.count)}. Add a word to narrow the search.</p>
          )}
          {extra.error && <p className="bad-text small" role="alert">Couldn't load more: {extra.error}</p>}
        </div>
      )}
    </Section>
  )
}
