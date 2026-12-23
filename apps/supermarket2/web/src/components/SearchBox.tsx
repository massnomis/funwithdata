import { type FormEvent, useState } from 'react'
import { useNavigate } from 'react-router'

export default function SearchBox({ initial = '', autoFocus = false }: { initial?: string; autoFocus?: boolean }) {
  const [q, setQ] = useState(initial)
  const navigate = useNavigate()

  function submit(e: FormEvent) {
    e.preventDefault()
    const term = q.trim()
    if (term.length < 2) return
    // A barcode goes straight to its product; anything else is a name search.
    if (/^\d{8,14}$/.test(term)) navigate(`/products/${term}`)
    else navigate(`/search?q=${encodeURIComponent(term)}`)
  }

  return (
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
        onChange={(e) => setQ(e.target.value)}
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
  )
}
