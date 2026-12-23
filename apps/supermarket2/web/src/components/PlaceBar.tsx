import { findHood, findTown, placeName, usePlaces } from '../places'
import { usePlaceParam, useSavedPlace } from '../lib/place'
import LocationPicker from './LocationPicker'

// The one location control, the same on every page that can narrow to a place.
export default function PlaceBar() {
  const places = usePlaces()
  const { area, hood, set } = usePlaceParam()
  const saved = new URLSearchParams(useSavedPlace())
  const find = (a: string | null, h: number | null) => (h !== null ? findHood(places, h) : a ? findTown(places, a) : undefined) ?? null
  const value = find(area, hood)
  const last = !area && hood === null ? find(saved.get('area'), saved.has('hood') ? Number(saved.get('hood')) : null) : null
  return (
    <div className="place-bar">
      <LocationPicker places={places.filter((p) => p.stores > 0)} value={value} onPick={(p) => set(p?.area_id ?? null, p?.hood ?? null)} />
      {last && (
        <button type="button" className="link-button" onClick={() => set(last.area_id, last.hood)}>
          Use your last location: <span dir="auto">{placeName(last)}</span>
        </button>
      )}
    </div>
  )
}
