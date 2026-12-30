// How old a dated price or file is.
export function ageDays(iso: string | null | undefined, now = Date.now()): number | null {
  const t = iso ? Date.parse(iso) : NaN
  return Number.isFinite(t) ? Math.max(0, Math.floor((now - t) / 86_400_000)) : null
}

export function ageLabel(days: number): string {
  if (days === 0) return 'today'
  if (days === 1) return 'yesterday'
  if (days < 14) return `${days} days ago`
  if (days < 60) return `${Math.floor(days / 7)} weeks ago`
  if (days < 730) return `${Math.floor(days / 30)} months ago`
  return `${Math.floor(days / 365)} years ago`
}

// Collection times are Israel times, so the clock is pinned to
// Asia/Jerusalem and labelled. In the visitor's own timezone with no
// label, a UTC browser read "06:24 (under an hour ago)" at 08:50 in
// Israel: the age was right and the clock read wrong. Null when the
// time is unknown or unparseable — never a guessed date.
export function israelWhen(iso: string | null | undefined): string | null {
  const at = iso ? Date.parse(iso) : NaN
  if (!Number.isFinite(at)) return null
  const asOf = new Date(at).toLocaleString('en-GB', {
    dateStyle: 'medium',
    timeStyle: 'short',
    timeZone: 'Asia/Jerusalem',
  })
  return `${asOf} Israel time`
}

// "Prices as of 26 Dec 2026, 14:30 Israel time (5 hours ago)." Past a day the wording says so plainly:
// old prices shown as current are worse than no prices. An unknown collection date is said
// out loud too — silence would read as fresh.
function agoLabel(at: number, now: number): string {
  const hours = Math.max(0, (now - at) / 3_600_000)
  return hours < 1
    ? 'under an hour ago'
    : hours < 48
      ? `${Math.round(hours)} hour${Math.round(hours) === 1 ? '' : 's'} ago`
      : `${Math.round(hours / 24)} days ago`
}

export function priceAge(iso: string | null | undefined, now = Date.now()): string {
  const at = iso ? Date.parse(iso) : NaN
  if (!Number.isFinite(at)) return "We don't know when these prices were collected."
  const hours = Math.max(0, (now - at) / 3_600_000)
  const ago = agoLabel(at, now)
  const stale =
    hours > 168
      ? ' These prices are over a week old and are likely to have changed.'
      : hours > 72
        ? ' These prices are over three days old and may have changed.'
        : hours > 26
          ? ' These prices are over a day old, so treat them as a guide.'
          : ''
  return `Prices as of ${israelWhen(iso)} (${ago}).${stale}`
}

// The spread of the dates behind a total, said only when oldest and newest read
// differently. The oldest stays the headline; either end unknown means no range.
export function priceRange(oldest: string | null | undefined, newest: string | null | undefined): string | null {
  const from = israelWhen(oldest)
  const to = israelWhen(newest)
  return from && to && from !== to ? `Dated prices behind this total range from ${from} to ${to}.` : null
}

// A search answer is a product list, not prices: its collection time dates
// the list. Calling it "Prices as of" made a list collected at dawn read as
// dawn-old prices beside a product page collected that evening.
export function listAge(iso: string | null | undefined, now = Date.now()): string {
  const at = iso ? Date.parse(iso) : NaN
  if (!Number.isFinite(at))
    return "We don't know when this product list was collected. Open a product to see its prices and when they were collected."
  return `Product list collected ${israelWhen(iso)} (${agoLabel(at, now)}). Open a product to see its prices and when they were collected.`
}
