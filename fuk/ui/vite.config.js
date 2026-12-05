import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

// Backend port: `fuk dev` exports FUK_PORT; 8000 is the default.
const backend = `http://127.0.0.1:${process.env.FUK_PORT || 8000}`

export default defineConfig({
  plugins: [react()],
  
  // Path aliases - allows '@/utils/api' style imports
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  
  server: {
    port: 3000,
    // Loopback only; `./start.sh --lan` passes --host to open it up. Explicit
    // address rather than "localhost", which can resolve to ::1 alone.
    host: '127.0.0.1',
    proxy: {
      '/api': {
        target: backend,
        changeOrigin: true,
        // Pass the real client address on, so the server can tell a LAN
        // browser from this machine (the HF token endpoints depend on it).
        xfwd: true,
      },
      '/outputs': {
        target: backend,
        changeOrigin: true,
      },
      '/uploads': {
        target: backend,
        changeOrigin: true,
      },
      '/project-cache': {
        target: backend,
        changeOrigin: true,
      },
    },
  },
})
