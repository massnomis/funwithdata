// Sorting, filtering and paging rows for the tables.
export type Value = string | number | null | undefined
export type Direction = 'asc' | 'desc'

const collator = new Intl.Collator(['he', 'en'], { numeric: true, sensitivity: 'base' })
const blank = (v: Value) => v === null || v === undefined || v === '' || (typeof v === 'number' && !Number.isFinite(v))

export function compareValues(a: Value, b: Value): number {
  if (typeof a === 'number' && typeof b === 'number') return a - b
  return collator.compare(String(a), String(b))
}

export function sortRows<T>(rows: T[], value: (row: T) => Value, direction: Direction): T[] {
  const sign = direction === 'asc' ? 1 : -1
  return [...rows].sort((x, y) => {
    const a = value(x)
    const b = value(y)
    if (blank(a) || blank(b)) return Number(blank(a)) - Number(blank(b))
    return sign * compareValues(a, b)
  })
}

export function filterRows<T>(rows: T[], text: string, fields: ((row: T) => Value)[]): T[] {
  const words = text.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (words.length === 0) return rows
  return rows.filter((row) => {
    const hay = fields.map((f) => String(f(row) ?? '')).join(' ').toLowerCase()
    return words.every((w) => hay.includes(w))
  })
}

export function pageOf<T>(rows: T[], page: number, size: number) {
  const pages = Math.max(1, Math.ceil(rows.length / size))
  const current = Math.min(Math.max(0, page), pages - 1)
  return { page: current, pages, from: current * size, rows: rows.slice(current * size, (current + 1) * size) }
}
