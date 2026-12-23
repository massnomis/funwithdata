import { useCallback, useEffect, useState } from 'react'

// Loads something identified by `key`; a null key loads nothing. While a new key is
// loading, data and error are empty, so one item's rows never show under another's name.
export function useAsync<T>(key: string | null, load: () => Promise<T>) {
  const [attempt, setAttempt] = useState(0)
  const [state, setState] = useState<{ id: string; data?: T; error?: Error }>({ id: '' })
  const id = key === null ? null : `${attempt}:${key}`
  useEffect(() => {
    if (id === null) return
    let live = true
    load().then(
      (data) => live && setState({ id, data }),
      (error: Error) => live && setState({ id, error }),
    )
    return () => {
      live = false
    }
    // `load` is a new function on every render; `id` says when its result changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])
  const current = state.id === id
  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  return {
    data: current ? state.data : undefined,
    error: current ? state.error : undefined,
    loading: id !== null && !current,
    retry,
  }
}
