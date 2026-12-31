import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation } from 'react-router'
import { useSavedPlace } from '../lib/place'
import { pageTitle } from '../lib/title'
import ErrorBoundary from './ErrorBoundary'

type Item = { to: string; label: string; hint: string; placed?: boolean; match?: string[] }

// Clear categories, the family pattern: prices first, About & data last.
// Every page keeps its address; only the grouping and wording changed.
const sections: { title: string; links: Item[] }[] = [
  {
    title: 'Prices',
    links: [
      { to: '/', label: 'Overview', hint: 'What things cost, at a glance', placed: true },
      { to: '/search', label: 'Compare prices', hint: 'One product, every store', match: ['/products/'] },
      { to: '/popular', label: 'Popular items', hint: 'Stocked by the most stores' },
      { to: '/deals', label: 'Deals', hint: 'Far under the usual price', placed: true },
      { to: '/index', label: 'Staples index', hint: 'Which banner is cheapest overall' },
      { to: '/history', label: 'Price history', hint: 'How prices moved over time' },
    ],
  },
  {
    title: 'Basket & shops',
    links: [
      { to: '/basket', label: 'Basket', hint: 'Price a whole shopping list', placed: true },
      { to: '/neighbourhoods', label: 'Neighbourhood costs', hint: 'Where shopping is cheapest' },
      { to: '/stores', label: 'Store finder', hint: 'Find a store near a place', placed: true },
      { to: '/chains', label: 'Chains', hint: 'Banners and what they charge' },
      { to: '/who-sells-what', label: 'Who sells what', hint: 'Which banners stock what' },
    ],
  },
  {
    title: 'Fresh food',
    links: [
      { to: '/season', label: 'In season', hint: 'Cheap produce right now' },
      { to: '/exotic', label: 'Exotic fruit', hint: 'Mango, dragon fruit and more' },
      { to: '/meat', label: 'Meat & cheese', hint: 'Priced per kilo, every banner' },
      { to: '/wholesale', label: 'Wholesale', hint: 'Tzrifin market prices' },
    ],
  },
  {
    title: 'About & data',
    links: [{ to: '/pipeline', label: 'How fresh is the data', hint: 'Where prices come from, and their age' }],
  },
]

const THEME = 'supermarket2.theme'
const savedTheme = () => {
  try {
    return localStorage.getItem(THEME) === 'light' ? 'light' : 'dark'
  } catch {
    return 'dark'
  }
}

export default function Layout({ children }: { children: ReactNode }) {
  const { pathname } = useLocation()
  const place = useSavedPlace()
  const [open, setOpen] = useState(false)
  const [theme, setTheme] = useState(savedTheme)
  const current =
    sections
      .flatMap((s) => s.links)
      .find((l) => (l.to !== '/' && pathname.startsWith(l.to)) || l.match?.some((m) => pathname.startsWith(m))) ??
    (pathname === '/' ? sections[0].links[0] : undefined)
  const main = useRef<HTMLElement>(null)
  const menuButton = useRef<HTMLButtonElement>(null)
  const first = useRef(true)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem(THEME, theme)
    } catch {
      /* not remembered */
    }
  }, [theme])

  // A new page (by link or by the back button) closes the menu.
  const [shownOn, setShownOn] = useState(pathname)
  if (shownOn !== pathname) {
    setShownOn(pathname)
    setOpen(false)
  }

  // A new page: name the tab, and move focus to the content for screen readers.
  const currentLabel = current?.label
  useEffect(() => {
    document.title = pageTitle(pathname, currentLabel)
  }, [pathname, currentLabel])
  useEffect(() => {
    if (first.current) first.current = false
    else {
      window.scrollTo(0, 0)
      main.current?.focus({ preventScroll: true })
    }
  }, [pathname])

  return (
    <div
      className="shell"
      onKeyDown={(e) => {
        if (e.key === 'Escape' && open) {
          setOpen(false)
          menuButton.current?.focus()
        }
      }}
    >
      <a className="skip" href="#main">Skip to content</a>
      <header className="topbar">
        <button ref={menuButton} type="button" className="menu-button" aria-expanded={open} aria-controls="nav" onClick={() => setOpen(!open)}>
          {open ? 'Close' : <>Menu{current ? <span className="menu-current"> · {current.label}</span> : null}</>}
        </button>
        <Link to="/" className="brand" aria-label="Basket Map home" onClick={() => setOpen(false)}>
          Basket<span className="brand-2"> Map</span>
        </Link>
        <Link to="/search" className="top-link">Compare prices</Link>
        <button type="button" className="theme-button" onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}>
          {theme === 'light' ? 'Dark theme' : 'Light theme'}
        </button>
      </header>
      <nav id="nav" className={open ? 'sidebar open' : 'sidebar'} aria-label="Main">
        {sections.map((s) => (
          <section key={s.title} className="nav-group" aria-labelledby={`nav-${s.title.replace(/[^a-z]+/gi, '-').toLowerCase()}`}>
            <h2 className="nav-title" id={`nav-${s.title.replace(/[^a-z]+/gi, '-').toLowerCase()}`}>{s.title}</h2>
            <ul className="nav-list">
              {s.links.map((l) => {
                const isCurrent = current?.to === l.to
                return (
                  <li key={l.to}>
                    <NavLink
                      to={l.placed && place ? `${l.to}?${place}` : l.to}
                      end={l.to === '/'}
                      onClick={() => setOpen(false)}
                      className={isCurrent ? 'active' : undefined}
                      aria-current={isCurrent ? 'page' : undefined}
                    >
                      <span className="nav-label">{l.label}</span>
                      <span className="nav-hint">{l.hint}</span>
                    </NavLink>
                  </li>
                )
              })}
            </ul>
          </section>
        ))}
      </nav>
      <main id="main" ref={main} tabIndex={-1}>
        <ErrorBoundary key={pathname}>{children}</ErrorBoundary>
      </main>
      <footer className="footer">
        Prices and stores from the chains' own published files, via the Open Israeli Supermarkets API.
      </footer>
    </div>
  )
}
