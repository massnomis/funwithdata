import { useId, useState, type ReactNode } from 'react'
import { filterRows, pageOf, sortRows, type Direction, type Value } from '../lib/table'

export type Column<T> = {
  header: ReactNode
  // What the column sorts and filters by. Leave it out for a column that is only shown.
  value?: (row: T) => Value
  render: (row: T) => ReactNode
  num?: boolean
  dir?: 'auto'
  search?: boolean
  // Where the cell goes when the table is drawn as cards on a phone.
  card?: 'title' | 'price' | 'typical' | 'off' | 'where' | 'age'
}

type Props<T> = {
  label: string
  rows: T[]
  columns: Column<T>[]
  rowKey: (row: T, index: number) => string
  pageSize?: number
  // Column and direction the rows are sorted by to start with; without it they keep their order.
  sort?: [number, Direction]
  rowClass?: (row: T) => string
  empty?: string
  // Draw each row as a card on narrow screens instead of scrolling sideways.
  cards?: boolean
}

const cellClass = <T,>(c: Column<T>) => [c.num && 'num', c.card && `card-${c.card}`].filter(Boolean).join(' ') || undefined

// A table that sorts on a header click, filters by text and shows one page at a time,
// so thousands of rows never go into the page at once. The first column names the row.
export default function DataTable<T>({ label, rows, columns, rowKey, pageSize = 50, sort, rowClass, empty = 'Nothing to show.', cards = false }: Props<T>) {
  const [order, setOrder] = useState<[number, Direction] | null>(sort ?? null)
  const [text, setText] = useState('')
  const [page, setPage] = useState(0)
  const id = useId()

  const searched = columns.filter((c) => c.search && c.value).map((c) => c.value!)
  const found = filterRows(rows, text, searched)
  const by = order ? columns[order[0]]?.value : undefined
  const sorted = order && by ? sortRows(found, by, order[1]) : found
  const view = pageOf(sorted, page, pageSize)

  const press = (i: number) => {
    setPage(0)
    setOrder((cur) => (cur?.[0] === i ? [i, cur[1] === 'asc' ? 'desc' : 'asc'] : [i, columns[i].num ? 'desc' : 'asc']))
  }

  if (rows.length === 0) return <p className="empty">{empty}</p>
  return (
    <div className="data-table">
      {searched.length > 0 && rows.length > 10 && (
        <div className="table-filter">
          <label htmlFor={id} className="visually-hidden">Filter {label}</label>
          <input
            id={id}
            type="search"
            dir="auto"
            placeholder="Filter these rows"
            value={text}
            onChange={(e) => {
              setText(e.target.value)
              setPage(0)
            }}
          />
        </div>
      )}
      {found.length === 0 ? (
        <p className="empty">No rows match “{text}”.</p>
      ) : (
        <div className={cards ? 'table-wrap cards' : 'table-wrap'} role="region" aria-label={label} tabIndex={0}>
          <table>
            <caption className="visually-hidden">{label}. Column headings sort the rows.</caption>
            <thead>
              <tr>
                {columns.map((c, i) => (
                  <th key={i} scope="col" className={c.num ? 'num' : undefined} aria-sort={order?.[0] === i ? (order[1] === 'asc' ? 'ascending' : 'descending') : undefined}>
                    {c.value ? (
                      <button type="button" className="sort" onClick={() => press(i)}>
                        {c.header}
                        <span aria-hidden="true" className="sort-mark">{order?.[0] === i ? (order[1] === 'asc' ? '▲' : '▼') : ''}</span>
                      </button>
                    ) : (
                      c.header
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {view.rows.map((row, r) => (
                <tr key={rowKey(row, view.from + r)} className={rowClass?.(row)}>
                  {columns.map((c, i) =>
                    i === 0 ? (
                      <th key={i} scope="row" className={cellClass(c)} dir={c.dir}>{c.render(row)}</th>
                    ) : (
                      <td key={i} className={cellClass(c)} dir={c.dir}>{c.render(row)}</td>
                    ),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {found.length > pageSize && (
        <nav className="pager" aria-label={`${label} pages`}>
          <button type="button" className="secondary" disabled={view.page === 0} onClick={() => setPage(view.page - 1)}>Previous</button>
          <span aria-live="polite">
            {(view.from + 1).toLocaleString('en')}–{(view.from + view.rows.length).toLocaleString('en')} of {found.length.toLocaleString('en')}
          </span>
          <button type="button" className="secondary" disabled={view.page >= view.pages - 1} onClick={() => setPage(view.page + 1)}>Next</button>
        </nav>
      )}
    </div>
  )
}
