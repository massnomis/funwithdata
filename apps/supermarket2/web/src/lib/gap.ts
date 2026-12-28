// Percentage gap between the cheapest and dearest store, from prices already shown.
export function gapPct(min: number | null | undefined, max: number | null | undefined): number | null {
  if (min === null || min === undefined || max === null || max === undefined) return null
  if (!Number.isFinite(min) || !Number.isFinite(max) || min <= 0 || max < min) return null
  return ((max - min) / min) * 100
}
