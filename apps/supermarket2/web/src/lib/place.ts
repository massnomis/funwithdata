// The chosen town or neighbourhood: kept in the URL (?area= / ?hood=), and remembered so the
// menu can carry it to the other pages that can use it.
import { useCallback, useEffect, useSyncExternalStore } from 'react'
import { useSearchParams } from 'react-router'

const STORAGE = 'supermarket2.place'
const listeners = new Set<() => void>()
const subscribe = (f: () => void) => {
  listeners.add(f)
  return () => listeners.delete(f)
}

function read(): string {
  try {
    return localStorage.getItem(STORAGE) ?? ''
  } catch {
    return ''
  }
}

function remember(query: string) {
  try {
    if (query) localStorage.setItem(STORAGE, query)
    else localStorage.removeItem(STORAGE)
  } catch {
    /* private browsing: the choice just is not remembered */
  }
  listeners.forEach((f) => f())
}

export const useSavedPlace = () => useSyncExternalStore(subscribe, read)

export function usePlaceParam() {
  const [params, setParams] = useSearchParams()
  const area = params.get('area')
  const rawHood = params.get('hood')
  const hood = rawHood !== null && /^\d+$/.test(rawHood) ? Number(rawHood) : null

  // Opening a link to a place counts as choosing it.
  useEffect(() => {
    if (area || hood !== null) remember(query(area, hood))
  }, [area, hood])

  const set = useCallback(
    (nextArea: string | null, nextHood: number | null) => {
      const next = new URLSearchParams(window.location.search)
      if (nextArea) next.set('area', nextArea)
      else next.delete('area')
      if (nextHood !== null) next.set('hood', String(nextHood))
      else next.delete('hood')
      remember(query(nextArea, nextHood))
      setParams(next, { replace: true, preventScrollReset: true })
    },
    [setParams],
  )
  return { area, hood, set }
}

function query(area: string | null, hood: number | null): string {
  const q = new URLSearchParams()
  if (area) q.set('area', area)
  if (hood !== null) q.set('hood', String(hood))
  return q.toString()
}
