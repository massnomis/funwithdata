# Cool map mode (shared preset)

Dark pitched 3D night-diorama over the existing OpenFreeMap dark style:
extruded buildings (zoom ≥13 only), sky/fog gradient, saturated data-only
colour, glass control sheet, fly/ease camera, one-tap flat 2D fallback.
Default on, except reduced-motion or low-power devices; choice is remembered
(`localStorage: cool-map`). No new runtime dependency: MapLibre GL 5.24.2 and
OpenFreeMap tiles were already in use. Keep OSM/OpenFreeMap attribution visible.
No assets or models from any reference site are used.

Canonical preset: `cool-mode.js` here. Static apps ship an identical copy;
tests assert copies match.

## Rollout plan
1. **Bus Map (bus2)** — prototype in this change: toggle, buildings, bus glow.
2. **Basket Map (supermarket2)** — React/Vite: import the preset, store pins
   get the saturated palette + price badges; default flat until pin density
   at city zoom is frame-tested on a mid phone.
3. **Sky Radar (flights)** — planes as saturated badges with heading; pitch
   only below regional zoom so trails stay readable; 2D default at country zoom.
4. **Nadlan2** — already MapLibre dark; add preset + extruded buildings,
   choropleth colours stay data-only; check label legibility pitched.

## Performance budget
Buildings only ≥z13, glow layer is one blurred circle layer, no per-vehicle
DOM markers, camera animation ≤1.4s and skipped for reduced-motion.
Verify each rollout at 360–390px, no sideways scroll, console clean,
cached answer <3s; if a mid phone drops frames, default that app to 2D.
