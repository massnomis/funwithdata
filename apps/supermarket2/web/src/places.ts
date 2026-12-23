// The towns and neighbourhoods a shopper can pick, and searching them by name.
import { useEffect, useState } from 'react'
import { api, type Place } from './api'
import { matchPlaces } from './placeSearch'

export { matchPlaces }

let loaded: Promise<Place[]> | null = null

export function usePlaces(): Place[] {
  const [places, setPlaces] = useState<Place[]>([])
  useEffect(() => {
    let live = true
    loaded ??= api.places().then((d) => d.places)
    loaded.then((p) => live && setPlaces(p)).catch(() => {
      loaded = null
    })
    return () => {
      live = false
    }
  }, [])
  return places
}

export const findTown = (places: Place[], areaId: string) => places.find((p) => p.kind === 'town' && p.area_id === areaId)
export const findHood = (places: Place[], hood: number) => places.find((p) => p.kind === 'hood' && p.hood === hood)

export function placeName(p: Place): string {
  return p.kind === 'town' ? p.name : `${p.name}, ${p.town_en || p.town}`
}
