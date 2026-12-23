import { useCallback } from 'react'
import { useSearchParams } from 'react-router'

// A filter kept in the address bar, so a filtered view can be bookmarked and shared.
// The default value is left out of the URL, which keeps plain bookmarks unchanged.
export function useParam(name: string, fallback = ''): [string, (v: string) => void] {
  const [params, setParams] = useSearchParams()
  const set = useCallback(
    (value: string) => {
      // Read the live address, not the last render's, so two filters changed together both stick.
      const next = new URLSearchParams(window.location.search)
      if (value === '' || value === fallback) next.delete(name)
      else next.set(name, value)
      setParams(next, { replace: true, preventScrollReset: true })
    },
    [name, fallback, setParams],
  )
  return [params.get(name) ?? fallback, set]
}
