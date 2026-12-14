import path from "node:path"
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

// The page lives in web/; `npm run build` writes web/dist, which server.py serves.
// Paths in the build are relative (base "./") so the same files also work under GitHub Pages' /<repository>/ path.
// `npm run dev` serves on :5173 and proxies /api to a running `python server.py`.
export default defineConfig({
  root: "web",
  base: "./",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(__dirname, "web/src") } },
  build: { outDir: "dist", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8501" } },
})
