import type { Place } from './api'

// Every word typed must appear in the place's name or its town's name (Hebrew or English).
// Names that start with the text come first, then towns, then places with more stores.
export function matchPlaces(places: Place[], text: string, limit = 30): Place[] {
  const term = text.trim().toLowerCase()
  const words = term.split(/\s+/).filter(Boolean)
  const found = places.filter((p) => {
    const hay = `${p.name} ${p.name_he} ${p.town} ${p.town_en}`.toLowerCase()
    return words.every((w) => hay.includes(w))
  })
  const starts = (p: Place) => (term && (p.name.toLowerCase().startsWith(term) || p.name_he.startsWith(term)) ? 1 : 0)
  return found
    .sort(
      (a, b) =>
        starts(b) - starts(a) || Number(b.kind === 'town') - Number(a.kind === 'town') || b.stores - a.stores || a.name.localeCompare(b.name),
    )
    .slice(0, limit)
}
