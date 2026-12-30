import { defineConfig } from 'vitest/config'
import { loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const proxy = {
    '/api': { target: env.BRIDGE_DEV_API_TARGET || 'http://127.0.0.1:8000', changeOrigin: true },
  }
  return {
    plugins: [react(), tailwind()],
    build: {
      rolldownOptions: {
        output: {
          codeSplitting: {
            groups: [
              { name: 'react-runtime', test: /node_modules[\\/](react-dom|react|scheduler)[\\/]/ },
              { name: 'charts', test: /node_modules[\\/]recharts[\\/]/, maxSize: 360000 },
            ],
          },
        },
      },
    },
    server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
    preview: { host: '127.0.0.1', proxy },
    test: { environment: 'jsdom', maxWorkers: 1 },
  }
})
