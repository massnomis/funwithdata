import { api, count, type StoreFilters } from '../api'
import { countColor } from '../geo'
import { useAsync } from '../lib/useAsync'
import { Failed, Loading } from './ui'
import MapView from './MapView'

// Store points for a set of filters, optionally with the town and neighbourhood shading.
export default function StoreMap({
  label,
  filters = {},
  areas = false,
  height,
}: {
  label: string
  filters?: StoreFilters
  areas?: boolean
  height?: number
}) {
  const key = JSON.stringify(filters)
  const stores = useAsync(key, () => api.mapStores(filters))
  const counts = useAsync(areas ? key : null, () => api.mapAreas(filters))

  if (stores.error) return <Failed what="the map" error={stores.error} retry={stores.retry} />
  if (!stores.data) return <Loading what="the map" />
  const points = stores.data.points
  const max = Math.max(1, counts.data?.max ?? 1)

  const fills: Record<string, string> = {}
  const note: Record<string, string> = {}
  for (const c of counts.data?.areas ?? []) {
    fills[c.area_id] = countColor(c.stores / max)
    note[c.area_id] = `${count(c.stores)} store${c.stores === 1 ? '' : 's'}`
  }

  return (
    <MapView
      label={label}
      height={height}
      outlines={areas}
      fills={areas ? fills : undefined}
      areaNote={areas ? note : undefined}
      dots={points.map((p) => ({ lat: p.lat, lon: p.lon, radius: 3.2, color: '#4ccb7a', title: p.banner }))}
      legend={areas ? <span className="small">Red = few stores (1), green = many stores (up to {count(max)}); grey = no data.</span> : undefined}
    />
  )
}
