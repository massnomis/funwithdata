import { lazy, Suspense } from 'react'
import { BrowserRouter, Link, Route, Routes } from 'react-router'
import Layout from './components/Layout'
import { Loading } from './components/ui'
import Overview from './pages/Overview'

// Only the front page ships in the first download. Every other page loads
// when a visitor opens it, so a phone on a slow connection sees the answer
// first instead of waiting for all sixteen pages at once.
const Assortment = lazy(() => import('./pages/Assortment'))
const Basket = lazy(() => import('./pages/Basket'))
const ChainDetail = lazy(() => import('./pages/ChainDetail'))
const Chains = lazy(() => import('./pages/Chains'))
const Deals = lazy(() => import('./pages/Deals'))
const Exotic = lazy(() => import('./pages/Exotic'))
const History = lazy(() => import('./pages/History'))
const Index = lazy(() => import('./pages/Index'))
const Meat = lazy(() => import('./pages/Meat'))
const Pipeline = lazy(() => import('./pages/Pipeline'))
const Popular = lazy(() => import('./pages/Popular'))
const Neighbourhoods = lazy(() => import('./pages/Neighbourhoods'))
const Season = lazy(() => import('./pages/Season'))
const Product = lazy(() => import('./pages/Product'))
const Search = lazy(() => import('./pages/Search'))
const StoreDetail = lazy(() => import('./pages/StoreDetail'))
const Stores = lazy(() => import('./pages/Stores'))
const Wholesale = lazy(() => import('./pages/Wholesale'))

export default function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Suspense fallback={<Loading what="this page" />}>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/search" element={<Search />} />
          <Route path="/products/:barcode" element={<Product />} />
          <Route path="/index" element={<Index />} />
          <Route path="/deals" element={<Deals />} />
          <Route path="/chains" element={<Chains />} />
          <Route path="/chains/:brand" element={<ChainDetail />} />
          <Route path="/stores" element={<Stores />} />
          <Route path="/stores/:storeId" element={<StoreDetail />} />
          <Route path="/meat" element={<Meat />} />
          <Route path="/season" element={<Season />} />
          <Route path="/exotic" element={<Exotic />} />
          <Route path="/basket" element={<Basket />} />
          <Route path="/history" element={<History />} />
          <Route path="/popular" element={<Popular />} />
          <Route path="/neighbourhoods" element={<Neighbourhoods />} />
          <Route path="/wholesale" element={<Wholesale />} />
          <Route path="/who-sells-what" element={<Assortment />} />
          <Route path="/pipeline" element={<Pipeline />} />
          <Route path="*" element={<><h1 className="page-title">Page not found</h1><p className="notice">Nothing lives at this address. <Link to="/">Back to overview</Link></p></>} />
        </Routes>
        </Suspense>
      </Layout>
    </BrowserRouter>
  )
}
