import { BrowserRouter, Link, Route, Routes } from 'react-router'
import Layout from './components/Layout'
import Assortment from './pages/Assortment'
import Basket from './pages/Basket'
import ChainDetail from './pages/ChainDetail'
import Chains from './pages/Chains'
import Deals from './pages/Deals'
import Exotic from './pages/Exotic'
import History from './pages/History'
import Index from './pages/Index'
import Meat from './pages/Meat'
import Overview from './pages/Overview'
import Pipeline from './pages/Pipeline'
import Season from './pages/Season'
import Product from './pages/Product'
import Search from './pages/Search'
import StoreDetail from './pages/StoreDetail'
import Stores from './pages/Stores'
import Wholesale from './pages/Wholesale'

export default function App() {
  return (
    <BrowserRouter>
      <Layout>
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
          <Route path="/wholesale" element={<Wholesale />} />
          <Route path="/who-sells-what" element={<Assortment />} />
          <Route path="/pipeline" element={<Pipeline />} />
          <Route path="*" element={<><h1 className="page-title">Page not found</h1><p className="notice">Nothing lives at this address. <Link to="/">Back to overview</Link></p></>} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}
