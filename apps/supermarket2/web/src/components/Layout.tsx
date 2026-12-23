import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation } from 'react-router'
import { useSavedPlace } from '../lib/place'
import ErrorBoundary from './ErrorBoundary'

type Item = { to: string; label: string; placed?: boolean }

const sections: { title: string; links: Item[] }[] = [
  {
    title: 'Prices',
    links: [
      { to: '/', label: 'Overview', placed: true },
      { to: '/search', label: 'Compare prices' },
      { to: '/index', label: 'Staples index' },
      { to: '/deals', label: 'Deals', placed: true },
      { to: '/history', label: 'Price history' },
    ],
  },
  { title: 'Produce and meat', links: [{ to: '/season', label: 'In season' }, { to: '/exotic', label: 'Exotic fruit' }, { to: '/wholesale', label: 'Wholesale' }, { to: '/meat', label: 'Meat & cheese' }] },
  {
    title: 'Shops',
    links: [
      { to: '/basket', label: 'Basket', placed: true },
      { to: '/stores', label: 'Store finder', placed: true },
      { to: '/chains', label: 'Chains' },
      { to: '/who-sells-what', label: 'Who sells what' },
    ],
  },
  { title: 'Data', links: [{ to: '/pipeline', label: 'Data pipeline' }] },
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
  useEffect(() => {
    const current = sections.flatMap((s) => s.links).find((l) => l.to !== '/' && pathname.startsWith(l.to))
    document.title = current ? `${current.label} · Supermarket2` : 'Supermarket2'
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
          {open ? 'Close' : 'Menu'}
        </button>
        <Link to="/" className="brand" aria-label="Supermarket2 home">
          Supermarket<span className="brand-2">2</span>
        </Link>
        <Link to="/search" className="top-link">Search prices</Link>
        <button type="button" className="theme-button" aria-pressed={theme === 'light'} onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}>
          Light theme
        </button>
      </header>
      <nav id="nav" className={open ? 'sidebar open' : 'sidebar'} aria-label="Main">
        {sections.map((s) => (
          <div key={s.title} className="nav-group">
            <p className="nav-title">{s.title}</p>
            {s.links.map((l) => (
              <NavLink key={l.to} to={l.placed && place ? `${l.to}?${place}` : l.to} end={l.to === '/'} onClick={() => setOpen(false)}>
                {l.label}
              </NavLink>
            ))}
          </div>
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
