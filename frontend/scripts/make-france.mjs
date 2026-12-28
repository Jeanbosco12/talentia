// Extrait le contour de la France métropolitaine de Natural Earth (domaine public, paquet world-atlas).
import { readFileSync, writeFileSync } from "node:fs";
import { feature } from "topojson-client";
const topo = JSON.parse(readFileSync(new URL("../node_modules/world-atlas/countries-50m.json", import.meta.url)));
const fr = feature(topo, topo.objects.countries).features.find((f) => f.id === "250");
const polys = fr.geometry.coordinates.filter(([ring]) => ring.every(([x, y]) => x > -6 && x < 10 && y > 41 && y < 52));
const round = polys.map((p) => p.map((r) => r.map(([x, y]) => [+x.toFixed(3), +y.toFixed(3)])));
writeFileSync(new URL("../src/data/france.json", import.meta.url), JSON.stringify({ type: "MultiPolygon", coordinates: round }));
console.log(round.length, "polygones");
