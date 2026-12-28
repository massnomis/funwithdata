/* Ziondata polygons — shared MapLibre choropleth component (no framework).
 *
 * One way to draw filled areas on every web map: a fill layer, its outline,
 * an optional selected-area ring, pointer cursor, and tap/hover callbacks
 * that hand back the feature. Apps keep their own colours and data; this
 * owns the layer plumbing that was previously hand-rolled per map (and
 * drifted: some maps had no selected ring, some no pointer, some selected
 * on hover-leave). The iOS twin is ZiondataKit's MKPolygon overlay with
 * tap hit-testing — same contract: fill + outline + selected ring + tap.
 *
 * Canonical copy lives in shared/map/polygons.js. Static apps ship an
 * identical copy next to their page; a test asserts the copies match, so
 * edit here and re-copy. No new runtime dependency: MapLibre GL only.
 *
 * Usage:
 *   var towns = ZionPolygons.add(map, {
 *     id: "town",                 // layers: town-fill, town-line, town-sel
 *     source: "towns",            // existing source, or omit + pass data
 *     data: featureCollection,    // creates source "<id>-src" if no source
 *     color: ["get", "c"],        // MapLibre paint expression or colour
 *     fillOpacity: 1.0,           // solid fills by default; number or expression
 *     lineColor: "#1b1d1a", lineWidth: 0.6, lineOpacity: 1.0,
 *     selected: { property: "code", color: "#ece8df", width: 2.8 },
 *     beforeId: "labels",         // insert under an existing layer
 *     onClick: function (feature, event) {},
 *     onHover: function (featureOrNull, event) {},
 *   });
 *   towns.setData(fc);            // recolour / refilter
 *   towns.setSelected(code);      // ring one area; null clears
 *   towns.remove();
 *
 * Call after the style has loaded (same rule as addLayer). add() is
 * idempotent per id: calling it again returns the existing handle instead
 * of stacking duplicate layers, so style-reload handlers can re-call it.
 */
(function (global) {
  "use strict";

  var EMPTY = { type: "FeatureCollection", features: [] };
  var NO_MATCH = "__zion_none__";

  function add(map, opts) {
    opts = opts || {};
    if (!map || !opts.id) throw new Error("ZionPolygons.add needs a map and an id");
    var fillId = opts.fillId || opts.id + "-fill";
    var lineId = opts.lineId || opts.id + "-line";
    var selId = opts.selectedId || opts.id + "-sel";
    var sourceId = opts.source || opts.id + "-src";
    var registry = map.__zionPolygons || (map.__zionPolygons = {});
    if (registry[opts.id] && map.getLayer(fillId)) return registry[opts.id];

    if (!map.getSource(sourceId)) {
      map.addSource(sourceId, { type: "geojson", data: opts.data || EMPTY });
    }
    var before = opts.beforeId && map.getLayer(opts.beforeId) ? opts.beforeId : undefined;
    if (!map.getLayer(fillId)) {
      map.addLayer({
        id: fillId, type: "fill", source: sourceId,
        paint: {
          "fill-color": opts.color || "#888888",
          "fill-opacity": opts.fillOpacity != null ? opts.fillOpacity : 1.0,
        },
      }, before);
    }
    if (!map.getLayer(lineId)) {
      map.addLayer({
        id: lineId, type: "line", source: sourceId,
        paint: {
          "line-color": opts.lineColor || "#1b1d1a",
          "line-width": opts.lineWidth != null ? opts.lineWidth : 0.6,
          "line-opacity": opts.lineOpacity != null ? opts.lineOpacity : 1.0,
        },
      }, before);
    }
    var selProp = opts.selected && opts.selected.property;
    if (selProp && !map.getLayer(selId)) {
      map.addLayer({
        id: selId, type: "line", source: sourceId,
        filter: ["==", ["get", selProp], NO_MATCH],
        paint: {
          "line-color": opts.selected.color || "#ece8df",
          "line-width": opts.selected.width != null ? opts.selected.width : 2.6,
        },
      }, before);
    }

    function featureOf(e) {
      return e && e.features && e.features[0] ? e.features[0] : null;
    }
    if (opts.onClick || opts.onHover) {
      map.on("mouseenter", fillId, function () {
        if (map.getCanvas) map.getCanvas().style.cursor = "pointer";
      });
      map.on("mouseleave", fillId, function (e) {
        if (map.getCanvas) map.getCanvas().style.cursor = "";
        if (opts.onHover) opts.onHover(null, e);
      });
    }
    if (opts.onHover) {
      map.on("mousemove", fillId, function (e) {
        var f = featureOf(e);
        if (f) opts.onHover(f, e);
      });
    }
    if (opts.onClick) {
      map.on("click", fillId, function (e) {
        var f = featureOf(e);
        if (f) opts.onClick(f, e);
      });
    }

    var handle = {
      id: opts.id, sourceId: sourceId, fillId: fillId, lineId: lineId,
      selectedId: selProp ? selId : null,
      setData: function (data) {
        var src = map.getSource(sourceId);
        if (src && src.setData) src.setData(data || EMPTY);
      },
      setSelected: function (value) {
        if (!selProp || !map.getLayer(selId)) return;
        map.setFilter(selId, ["==", ["get", selProp],
          value == null ? NO_MATCH : String(value)]);
      },
      remove: function () {
        [selId, lineId, fillId].forEach(function (layer) {
          if (map.getLayer(layer)) map.removeLayer(layer);
        });
        if (!opts.source && map.getSource(sourceId)) map.removeSource(sourceId);
        delete registry[opts.id];
      },
    };
    registry[opts.id] = handle;
    return handle;
  }

  var api = { add: add };
  global.ZionPolygons = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
