import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const API = process.env.API_URL ?? "http://localhost:8000";
const routes = ["/health", "/models", "/experiments", "/skills", "/market", "/forecast", "/candidate", "/salary", "/company", "/assistant"];

// Le résultat est écrit dans le paquet Python : FastAPI sert le dashboard, Node n'est pas requis en production.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "../src/talentia/web", emptyOutDir: true, chunkSizeWarningLimit: 1200 },
  server: { proxy: Object.fromEntries(routes.map((r) => [r, API])) },
});
