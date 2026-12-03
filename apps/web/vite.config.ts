import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Static build with relative base so it can be served from GitHub Pages sub-paths or Vercel.
export default defineConfig({
  base: './',
  plugins: [react()],
  worker: { format: 'es' },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 2000,
  },
});
