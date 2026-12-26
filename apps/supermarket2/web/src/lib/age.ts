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

// "Prices as of 26 Dec 2026, 14:30 (5 hours ago)." Past a day the wording says so plainly:
// old prices shown as current are worse than no prices. An unknown collection date is said
// out loud too — silence would read as fresh.
export function priceAge(iso: string | null | undefined, now = Date.now()): string {
  const at = iso ? Date.parse(iso) : NaN
  if (!Number.isFinite(at)) return "We don't know when these prices were collected."
  const hours = Math.max(0, (now - at) / 3_600_000)
  const ago =
    hours < 1 ? 'under an hour ago' : hours < 48 ? `${Math.round(hours)} hour${Math.round(hours) === 1 ? '' : 's'} ago` : `${Math.round(hours / 24)} days ago`
  const stale =
    hours > 72
      ? ' These prices are over three days old and may have changed.'
      : hours > 24
        ? ' These prices are over a day old, so treat them as a guide.'
        : ''
  const asOf = new Date(at).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })
  return `Prices as of ${asOf} (${ago}).${stale}`
}
