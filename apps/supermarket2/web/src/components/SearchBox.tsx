import { type FormEvent, useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { api, count, money, type SearchItem } from '../api'

export default function SearchBox({ initial = '', autoFocus = false }: { initial?: string; autoFocus?: boolean }) {
  const [q, setQ] = useState(initial)
  const [hits, setHits] = useState<SearchItem[]>([])
  const [touched, setTouched] = useState(false)
  const navigate = useNavigate()

  // As you type: most widely stocked matches first, store count shown.
  useEffect(() => {
    const term = q.trim()
    if (!touched || term.length < 2 || /^\d{8,14}$/.test(term)) {
      setHits([])
      return
    }
    let live = true
    const t = setTimeout(() => {
      api.search(term).then(
        (d) => live && setHits(d.results.slice(0, 8)),
        () => live && setHits([]),
      )
    }, 300)
    return () => {
      live = false
      clearTimeout(t)
    }
  }, [q])

  function submit(e: FormEvent) {
    e.preventDefault()
    const term = q.trim()
    if (term.length < 2) return
    if (/^\d{8,14}$/.test(term)) navigate(`/products/${term}`)
    else navigate(`/search?q=${encodeURIComponent(term)}`)
  }

  return (
    <div className="searchwrap">
      <form className="searchbox" role="search" onSubmit={submit}>
        <label htmlFor="q" className="visually-hidden">
          Product name or barcode
        </label>
        <input
          id="q"
          dir="auto"
          type="search"
          value={q}
          autoFocus={autoFocus}
          onChange={(e) => { setTouched(true); setQ(e.target.value) }}
          placeholder="Product name or barcode"
          required
          autoComplete="off"
          minLength={2}
          maxLength={80}
        />
        <button type="submit">
          Compare prices
        </button>
      </form>
      {hits.length > 0 && (
        <ul className="results sayt" aria-label="Matches, most widely stocked first">
          {hits.map((r) => (
            <li key={r.barcode}>
              <Link to={`/products/${r.barcode}`}>
                <span className="result-name" dir="auto">{r.name || r.barcode}</span>
                <span className="result-meta">
                  {r.stores ? `${count(r.stores)} stores` : `${count(r.feeds)} chain listings`}
                  {r.typical ? ` · typical ${money(r.typical)}` : ''}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
