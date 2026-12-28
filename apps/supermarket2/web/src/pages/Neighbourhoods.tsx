import { useState } from 'react'
import MapView from '../components/MapView'
import { Failed, Loading, PriceAge, Section, Stat, Stats } from '../components/ui'
import { api, count, money } from '../api'
import { priceColor } from '../geo'
import { useAsync } from '../lib/useAsync'

export default function Neighbourhoods() {
  const data = useAsync('hoods', () => api.neighbourhoods(20))
  const [picked, setPicked] = useState<number | null>(null)
  if (data.error) return <Failed what="neighbourhood costs" error={data.error} retry={data.retry} />
  if (!data.data) return <Loading what="neighbourhood costs" slow="Pricing the same popular basket in every neighbourhood." />
  const d = data.data
  if (!d.ready) return <p className="empty">{d.note}</p>
  const totals = d.hoods.map((h) => h.median_total)
  const lo = Math.min(...totals)
  const hi = Math.max(...totals)
  const span = hi - lo || 1
  const fills: Record<string, string> = {}
  for (const h of d.hoods) fills[`h:${h.hood}`] = priceColor((h.median_total - lo) / span)
  const cheapest = d.hoods[0]
  const dearest = d.hoods[d.hoods.length - 1]
  const shown = d.hoods.length <= 20 ? d.hoods : [...d.hoods.slice(0, 15), ...d.hoods.slice(-5)]
  return (
    <>
      <h1 className="page-title">Neighbourhood shopping costs</h1>
      <p className="lede">
        The same {d.item_count} most popular collected items, priced in every
        neighbourhood. Green is cheaper, red is dearer.
      </p>
      <PriceAge iso={d.prices_as_of} />
      <Stats>
        <Stat label="Cheapest neighbourhood" value={money(cheapest?.median_total)} hint={cheapest ? `${cheapest.hood_name} · ${cheapest.settlement} · ${cheapest.stores} store${cheapest.stores === 1 ? '' : 's'}` : ''} />
        <Stat label="Dearest neighbourhood" value={money(dearest?.median_total)} hint={dearest ? `${dearest.hood_name} · ${dearest.settlement} · ${dearest.stores} store${dearest.stores === 1 ? '' : 's'}` : ''} />
        <Stat label="National typical basket" value={money(d.typical_total)} hint={`${count(d.hood_count)} neighbourhoods compared`} />
      </Stats>
      <Section title="Map" note={d.note}>
        <MapView
          label="Median popular basket by neighbourhood"
          outlines
          fills={fills}
          outlineUrl="/api/geo/hoods"
          quiet
          selectedArea={picked === null ? null : `h:${picked}`}
          onAreaClick={(id) => setPicked(id ? Number(id.slice(2)) : null)}
          legend={
            <span className="small">
              {money(lo)} <span className="legend-bar" style={{ background: 'linear-gradient(90deg, #4ccb7a, #6b6b6b, #e5484d)' }} /> {money(hi)} median basket. Green cheaper, red dearer.
            </span>
          }
          areaNote={Object.fromEntries(d.hoods.map((h) => [
            `h:${h.hood}`,
            `${h.hood_name} · ${h.settlement}: median ${money(h.median_total)}, cheapest store ${money(h.cheapest_total)}, ${h.stores} store${h.stores === 1 ? '' : 's'}`,
          ]))}
        />
      </Section>
      <Section title="Cheapest and dearest" note="Median estimated basket; one-store neighbourhoods are that store's price.">
        <ul className="results">
          {shown.map((h) => (
            <li key={h.hood} className="pair">
              <span className="result-name" dir="auto">{h.hood_name} · {h.settlement}</span>
              <span className="result-meta">
                median {money(h.median_total)} ({h.vs_typical_pct !== null ? `${h.vs_typical_pct > 0 ? '+' : ''}${h.vs_typical_pct}% vs typical` : ''})
                {' '}· cheapest store {money(h.cheapest_total)} · {count(h.stores)} store{h.stores === 1 ? '' : 's'}
              </span>
            </li>
          ))}
        </ul>
        {d.stores_unmapped > 0 && (
          <p className="muted small">{count(d.stores_unmapped)} compared stores have no mapped neighbourhood and are left out — never guessed.</p>
        )}
      </Section>
    </>
  )
}
