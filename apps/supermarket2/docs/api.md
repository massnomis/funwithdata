# Basket API: `POST /api/basket`

Prices a shopping list at the compared stores, with banner, town and
neighbourhood views and two-store splits.

This is the site's own API, used by the Basket Map web app (same origin) and
the iOS app. It is **not a supported public API**: it has no version, and its
shape can change with the app. CORS allows only `http://localhost:5173` and
`GET`, so browser pages on other origins cannot call this route.

Source of truth: [`routers/basket.py`](../api/app/routers/basket.py),
[`logic/towns.py`](../api/app/logic/towns.py) and the data layer in
[`apps/supermarkets/data.py`](../../supermarkets/data.py).

## Request

JSON body.

| Field | Type | Rules | Meaning |
| --- | --- | --- | --- |
| `items` | list | required, 1–60 | The shopping list |
| `area` | string or `null` | up to 40 characters | Town (area) id: also list that town's neighbourhoods and stores |
| `hood` | integer or `null` | 0 or more | Neighbourhood id: also list its stores. Used only with `area` |

Each item:

| Field | Type | Rules | Meaning |
| --- | --- | --- | --- |
| `kind` | string | required, `product` or `produce` | |
| `label` | string | required, 1–120 characters | Your name for the line |
| `qty` | number | more than 0, up to 50, default 1 | Count, or kg / units for produce |
| `barcodes` | list of integers | up to 10 | For `product`: at least one. Several mean "any of these": each store is charged for the cheapest it lists |
| `key` | string or `null` | up to 60 characters | For `produce`: the produce item key |

A made-up request (**fake barcode and area id**):

```json
{
  "items": [
    {"kind": "product", "label": "Example milk", "qty": 2, "barcodes": [1234567890123]},
    {"kind": "produce", "label": "Mango", "qty": 1.5, "key": "mango"}
  ],
  "area": "example-area",
  "hood": null
}
```

## Response

Money is in ₪. Missing numbers are `null`.

| Field | Meaning |
| --- | --- |
| `typical_total` | The list at typical (median) prices; items priced nowhere are left out |
| `prices_as_of` | ISO time, or `null`. See [Dating](#dating-prices_as_of) |
| `compared_stores` | Stores listing at least one item |
| `eligible_stores` | How many of those pass the [carried floor](#which-stores-can-be-cheapest-carried-floor) countrywide |
| `undated_barcodes` | Despite the name, counts **items** with no known collection time |
| `area`, `hood` | Echo of the request |
| `missing_barcodes` | Requested barcodes for which no price answer could be read |
| `items[]` | One per request item: `id` (its position, from 0), `label`, `qty`, `unit`, `typical`, `line_typical`, `options`, `cheapest_banner`, `cheapest_price`, `stores` (number of stores selling it) |
| `stores[]` | Up to 20 eligible stores, cheapest `est_total` first |
| `banners[]` | Per banner, over eligible stores: `banner`, `brand`, `stores`, `min`, `median`, `max`, `carried` (median), `vs_typical` (%) |
| `pairs[]` | Up to 10 two-store splits within one town: `city`, `total`, `single`, `save`, `covered`, `store_a`, `store_b`, `items_a`, `items_b`, `list_a`, `list_b` |
| `areas[]` | Each town with compared stores, with its cheapest eligible store: `area_id`, `city_en`, `city`, `banner`, `store_name`, `address`, `est_total`, `carried`, `stores` |
| `area_stores[]` | Eligible stores in `area`, up to 200 |
| `hoods[]` | Neighbourhoods of `area`: `hood`, `hood_name`, `area_id`, `banner`, `store_name`, `city_en`, `est_total`, `carried`, `stores`, `median_total` |
| `all_hoods[]` | The same, for every neighbourhood in the country |
| `hood_stores[]` | Eligible stores in `hood`, up to 200 |

A row in `stores[]` has `store_id`, `store_name`, `banner`, `brand`, `city`,
`city_en`, `area_id`, `address`, `lat`, `lon`, `dot_lat`, `dot_lon`, `hood`,
`total`, `filled`, `est_total`, `carried` and `missing`.

- `total`: the store's own prices for the items it lists.
- `filled`: typical prices for the items it does not list.
- `est_total` = `total` + `filled`. It **includes typical prices for missing
  items** and is not a checkout quote.
- `carried`: number of items the store lists. `missing`: the labels it does
  not, as one comma-separated string.

`area_stores[]` and `hood_stores[]` rows carry `store_id`, `banner`,
`store_name`, `city_en`, `address`, `city`, `est_total`, `carried`, `missing`,
`area_id`, `lat`, `lon`, `dot_lat`, `dot_lon`.

Store columns that come from the store directory or neighbourhood map can be
absent or `null` for a store that has none.

## Which stores can be cheapest (carried floor)

A store that lists little of the basket would be mostly estimate, so it cannot
headline as cheapest. `n` is the number of items that at least one store
prices.

1. Start by requiring ⌈0.75 × n⌉ items.
2. If fewer than min(3, stores in the group) qualify, lower the requirement by
   one item at a time, not below ⌈n / 2⌉.
3. If no store reaches it, keep only the best-carrying store(s), so a town does
   not vanish.

With `n` of 1 or less there is no floor. The group is the whole country for
`stores[]`, and each town or neighbourhood for its own view. Eligible stores
are sorted by `est_total`, then by items carried.

## Dating (`prices_as_of`)

`prices_as_of` dates one store's basket. Among the first 20 ranked stores, the
**dating store** is the one missing the fewest of the requested items, then
with the lowest `est_total`. It may differ from `stores[0]`.

- For items it lists, the time of its own price is used. Produce uses the
  row's update time; products use when the price answer was fetched.
- For items it does not list, the time of the typical-price source is used.
- The **oldest** of these times is returned.
- Items priced nowhere, or with no known time, are counted in
  `undated_barcodes`. If nothing is dated, `prices_as_of` is `null`.

The response has **no freshness flag** and no basket-specific age limit. Other
parts of the system use age thresholds, which are not basket thresholds:

| Threshold | What it applies to |
| --- | --- |
| Up to 26 h "Fresh", up to 72 h "Late", older "Stale" | Chain **feed** status |
| Over 7 days silent | The feed's prices are dropped from live data, baskets included |
| Over 24 h and over 72 h | **Web page** warnings shown with `prices_as_of` |

## Errors and caching

| Status | When |
| --- | --- |
| `400` | A `product` item has no barcode |
| `422` | The body breaks the request rules |
| `404`, `502` | The data layer reports not found, or an upstream error, while pricing |

A single barcode whose prices cannot be read does not fail the request: it is
listed in `missing_barcodes`.

Successful answers are cached in each server process for 10 minutes.
