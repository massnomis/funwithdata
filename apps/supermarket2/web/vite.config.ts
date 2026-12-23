import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development the API runs on :8800; the web app calls it through /api.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8800' },
  },
})
