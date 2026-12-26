/* Ziondata cool map mode — shared preset (no framework, MapLibre GL only).
 *
 * A dark, pitched 3D "night diorama" over the existing OpenFreeMap dark style:
 * extruded buildings, a soft sky/fog gradient, saturated data colour on a
 * near-black basemap, and a glass control sheet. 2D is always one tap away
 * and is the default for reduced-motion, low-memory, or WebGL-poor devices.
 *
 * Canonical copy lives in shared/map/cool-mode.js. Apps that serve static
 * files ship an identical copy next to their page; a test asserts the copies
 * match, so edit here and re-copy. No third-party assets or models are used.
 * Basemap: OpenFreeMap / OpenStreetMap — keep the attribution control visible.
 */
(function (global) {
  "use strict";

  var PRESET = {
    pitch: 55,
    bearing: -18,
    // Below this zoom buildings are noise and cost frames; stay flat.
    buildingsMinZoom: 13,
    buildingColor: "#1c2430",
    buildingOpacity: 1,
    sky: { "sky-color": "#0a1220", "horizon-color": "#16233a", "fog-color": "#0b0b0b", "sky-horizon-blend": 0.6, "horizon-fog-blend": 0.7 },
    // Saturated data-only palette on near-black.
    data: { stopped: "#9aa4b2", moving: "#2ee66b", fast: "#ff7a1a", late: "#ff4d5e", route: "#37e0a0", accent: "#ffd23f" },
    flyMs: 1400,
  };

  function prefersReducedMotion() {
    return !!(global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }
  function lowPower() {
    // Heuristic only: few cores or little device memory -> default flat.
    var cores = global.navigator && global.navigator.hardwareConcurrency;
    var mem = global.navigator && global.navigator.deviceMemory;
    return (cores && cores <= 2) || (mem && mem <= 2);
  }
  function defaultOn() {
    try {
      var saved = global.localStorage && global.localStorage.getItem("cool-map");
      if (saved === "1") return true;
      if (saved === "0") return false;
    } catch (_) {}
    return !prefersReducedMotion() && !lowPower();
  }

  // Add extruded buildings from the basemap's own building layer.
  // Safe to call once after style load; no-ops if the source is absent.
  function addBuildings(map) {
    if (!map.getSource("openmaptiles") || map.getLayer("cool-buildings")) return false;
    var layers = (map.getStyle() && map.getStyle().layers) || [];
    var firstSymbol = layers.find(function (l) { return l.type === "symbol"; });
    var before = firstSymbol ? firstSymbol.id : undefined;
    map.addLayer({
      id: "cool-buildings", type: "fill-extrusion", source: "openmaptiles", "source-layer": "building",
      minzoom: PRESET.buildingsMinZoom, filter: ["!=", ["get", "hide_3d"], true],
      paint: {
        "fill-extrusion-color": PRESET.buildingColor,
        "fill-extrusion-height": ["coalesce", ["get", "render_height"], 12],
        "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], 0],
        "fill-extrusion-opacity": PRESET.buildingOpacity,
        "fill-extrusion-vertical-gradient": true,
      },
    }, before);
    return true;
  }

  function setSky(map, on) {
    if (!map.setSky) return;
    try { map.setSky(on ? PRESET.sky : { "sky-color": "#0b0b0b", "horizon-color": "#0b0b0b", "fog-color": "#0b0b0b" }); } catch (_) {}
  }

  // Toggle cool mode. Returns the new state. Camera moves are skipped for
  // reduced-motion visitors (instant jump instead of flyTo/easeTo).
  function setCool(map, on, opts) {
    opts = opts || {};
    if (map.isStyleLoaded && !map.isStyleLoaded()) {
      map.once("style.load", function () { setCool(map, on, opts); });
      return on;
    }
    var animate = !prefersReducedMotion() && opts.animate !== false;
    if (on) addBuildings(map);
    if (map.getLayer("cool-buildings")) {
      map.setLayoutProperty("cool-buildings", "visibility", on ? "visible" : "none");
    }
    setSky(map, on);
    var cityZoom = !map.getZoom || map.getZoom() >= 11;
    var cam = on && cityZoom
      ? { pitch: PRESET.pitch, bearing: PRESET.bearing }
      : { pitch: 0, bearing: 0 };
    if (animate) map.easeTo(Object.assign({}, cam, { duration: PRESET.flyMs }));
    else map.jumpTo(cam);
    try { global.localStorage && global.localStorage.setItem("cool-map", on ? "1" : "0"); } catch (_) {}
    return on;
  }

  // Wire a toggle button (aria-pressed) and apply the stored/default state.
  function attach(map, button) {
    var on = defaultOn();
    function render() {
      if (!button) return;
      button.setAttribute("aria-pressed", String(on));
      button.textContent = on ? "2D" : "3D";
      button.title = on ? "Flat 2D map" : "Cool 3D map";
    }
    function apply(animate) { setCool(map, on, { animate: animate }); render(); }
    render();
    var styleReady = map.isStyleLoaded ? map.isStyleLoaded() : false;
    if (styleReady) apply(false);
    else map.once("style.load", function () { apply(false); });
    if (button) button.addEventListener("click", function () { on = !on; apply(true); });
    return { isOn: function () { return on; }, set: function (v) { on = !!v; apply(true); } };
  }

  global.ZionCoolMap = { PRESET: PRESET, attach: attach, setCool: setCool, addBuildings: addBuildings, defaultOn: defaultOn };
})(typeof window !== "undefined" ? window : globalThis);
