import { useId, useState, type KeyboardEvent } from 'react'
import { count, type Place } from '../api'
import { matchPlaces, placeName } from '../places'

// The main location control: type a town or neighbourhood and choose it from the list.
export default function LocationPicker({ places, value, onPick }: { places: Place[]; value: Place | null; onPick: (p: Place | null) => void }) {
  const [text, setText] = useState('')
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const id = useId()
  const options = open ? matchPlaces(places, text) : []

  const choose = (p: Place) => {
    setText('')
    setOpen(false)
    onPick(p)
  }
  const keys = (e: KeyboardEvent) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      setOpen(true)
      const step = e.key === 'ArrowDown' ? 1 : -1
      setActive((i) => Math.min(Math.max(0, i + step), Math.max(0, options.length - 1)))
    } else if (e.key === 'Enter' && options[active]) {
      e.preventDefault()
      choose(options[active])
    } else if (e.key === 'Escape') setOpen(false)
  }

  return (
    <div className="place-picker">
      <label htmlFor={id}>Choose your location</label>
      <input
        id={id}
        type="search"
        dir="auto"
        role="combobox"
        aria-expanded={options.length > 0}
        aria-controls={`${id}-list`}
        aria-activedescendant={options[active] ? `${id}-${active}` : undefined}
        aria-autocomplete="list"
        autoComplete="off"
        placeholder="Town or neighbourhood"
        value={text}
        onChange={(e) => {
          setText(e.target.value)
          setActive(0)
          setOpen(true)
        }}
        // Open only once something is typed or the arrows are used, so the list never covers the page by itself.
        onClick={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={keys}
      />
      {options.length > 0 && (
        <ul className="place-options" id={`${id}-list`} role="listbox" aria-label="Places">
          {options.map((p, i) => (
            <li
              ref={i === active ? (el) => el?.scrollIntoView({ block: 'nearest' }) : undefined}
              key={p.kind === 'town' ? p.area_id : `h${p.hood}`}
              id={`${id}-${i}`}
              role="option"
              aria-selected={i === active}
              // mousedown, not click: the input's blur would close the list first.
              onMouseDown={(e) => {
                e.preventDefault()
                choose(p)
              }}
              onMouseMove={() => setActive(i)}
            >
              <span dir="auto">{placeName(p)}</span>
              <span className="muted small">
                {p.kind === 'town' ? 'Town' : 'Neighbourhood'} · {count(p.stores)} store{p.stores === 1 ? '' : 's'}
              </span>
            </li>
          ))}
        </ul>
      )}
      {open && text.trim() !== '' && options.length === 0 && (
        <p className="muted small" role="status">{places.length === 0 ? 'The list of places is not available.' : 'No town or neighbourhood matches.'}</p>
      )}
      <p className="place-current">
        <span>
          Showing: <strong dir="auto">{value ? placeName(value) : 'All of Israel'}</strong>
        </span>
        {value && (
          <button type="button" className="link-button" onClick={() => onPick(null)}>
            Show all of Israel
          </button>
        )}
      </p>
    </div>
  )
}
