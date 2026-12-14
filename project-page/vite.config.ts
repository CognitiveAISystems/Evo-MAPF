import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

function normalizedBase(value: string | undefined) {
  if (!value || value === '/') return '/'
  return `/${value.replace(/^\/+|\/+$/g, '')}/`
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  return {
    base: normalizedBase(env.VITE_BASE_PATH),
    plugins: [react(), tailwindcss()],
    resolve: { preserveSymlinks: true },
    server: {
      watch: { ignored: ['**/test-results/**', '**/playwright-report/**'] },
    },
  }
})
