// Visitor-facing API messages are structured in both languages so every consumer can
// mark English and Hebrew separately instead of falling back to Error.message.
export type BiText = { en: string; he: string }

export function isBiText(value: unknown): value is BiText {
  if (!value || typeof value !== 'object') return false
  const v = value as Record<string, unknown>
  return typeof v.en === 'string' && typeof v.he === 'string'
}

export function errorDetail(error: unknown): string | BiText {
  if (error && typeof error === 'object' && 'detail' in error) {
    const detail = (error as { detail?: unknown }).detail
    if (typeof detail === 'string' || isBiText(detail)) return detail
  }
  if (error instanceof Error) return error.message
  return String(error ?? '')
}

// Messages that already tell the visitor how to retry should not get a second Retry button.
export function detailHasRetryGuidance(detail: string | BiText): boolean {
  const text = typeof detail === 'string' ? detail : `${detail.en} ${detail.he}`
  return /try again|try another|נסו שוב|נסו מוצר אחר/i.test(text)
}
