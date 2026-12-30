// Run: node --test apps/nadlan2/tests/valuation_core.test.js
const test = require("node:test");
const assert = require("node:assert");
const path = require("node:path");
const fs = require("node:fs");

const V = require(path.join(__dirname, "../assets/valuation-core.js"));
const M = JSON.parse(fs.readFileSync(path.join(__dirname, "../data/valuation.json"), "utf8"));

const TLV = { code: 5000, size: 80, rooms: 3, built: 2000 };
const near = (got, want, tol) => assert.ok(Math.abs(got / want - 1) <= tol, `${got} vs ${want}`);

test("Tel Aviv 80 m2, 3 rooms, built 2000 is about 4,004,000", () => {
  const got = V.estimate(M, TLV);
  near(got.mid, 4004000, 0.01);
  assert.strictEqual(got.basis, "town");
});

test("range is estimate times exp(+-0.269)", () => {
  const r = V.estimate(M, TLV);
  near(r.low, r.mid * Math.exp(-0.269), 1e-9);
  near(r.high, r.mid * Math.exp(0.269), 1e-9);
});

test("Katzrin 80 m2, 3 rooms, built 2000 is about 738,000", () => {
  near(V.estimate(M, { ...TLV, code: 4100 }).mid, 738000, 0.01);
});

test("a smaller town falls back to its district effect, labelled", () => {
  const got = V.estimate(M, { ...TLV, code: 472 }); // Abu Ghosh, Jerusalem district
  assert.strictEqual(got.basis, "district");
  assert.strictEqual(got.district, "Jerusalem");
  near(got.mid, 2055000, 0.01);
});

test("a build year after the reference year counts as new, never as a premium", () => {
  assert.strictEqual(V.estimate(M, { ...TLV, built: 2029 }).mid, V.estimate(M, { ...TLV, built: 2026 }).mid);
});

test("unknown town or missing and out-of-range input gives no figure", () => {
  for (const bad of [{ code: 1 }, { size: 0 }, { size: NaN }, { rooms: 0 }, { built: 0 }, { built: 1700 }, { size: 5000 }]) {
    assert.strictEqual(V.estimate(M, { ...TLV, ...bad }), null, JSON.stringify(bad));
  }
});

test("file carries all towns, 78 town effects, districts and fit metadata", () => {
  assert.strictEqual(M.towns.length, 982);
  assert.strictEqual(M.towns.filter((t) => t.effect !== null).length, 78);
  assert.strictEqual(M.districts.length, 7);
  assert.strictEqual(M.fit.n, 125174);
  assert.strictEqual(M.fit.towns, 78);
  assert.strictEqual(M.fit.r2, 0.768);
  assert.strictEqual(M.fit.holdout_median_abs_pct_error, 15.4);
  assert.deepStrictEqual([M.fit.from, M.fit.to], ["2024-09-17", "2026-09-17"]);
  assert.strictEqual(M.fit.source, "Tax Authority via nadlan.gov.il");
});
