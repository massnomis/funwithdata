# Audit of the Israel deal archive

Generated 2026-12-08T09:37:34+00:00. Every figure below is recomputed by `pipeline/build.py`.

## Source
- Retrieved: 2026-12-08T09:25:32+00:00
- SHA-256: `91abe794b7d9c358e6cd520651836203dfd36b07bb7b7bc9cbb3d811076811ac`
- Size: 520,017,818 bytes
- Rows read: 3,217,592 (source schema total: 3,217,592; match: yes)
- Licence: Public government data: the Tax Authority's deal records, published on gov.il. over.org.il states no separate licence for its copy.

## Integrity
- Exact duplicate rows: 0
- Duplicate deals (same key, different scrape): 0 dropped
- Rows after dedupe: 3,217,592
- Unparseable values: none

## Dates
- Deal dates: 1998-01-01 to 2026-09-17
- Distinct scrape days: 72
- first_seen values start on 2026-09-18; 2,492,861 rows (77%) carry that first day.
- first_seen is later than scraped_at in 3,217,592 rows. The two timestamps do not describe the same event, so neither is used for prices and no registration lag is reported.
- Latest full calendar year used for 'latest year' figures: 2025

## Settlement codes
- Blank code rows: 47,732
- Distinct codes: 1,117; matched to CBS: 1,116
  - Not in CBS: code 3400 (חברון), 27 rows
- Archive name differs from CBS name for 61 codes
- CBS localities: 1,484; with no deal at all: 368; without a map point: 165

## Deal types
| deal_nature | rows | counted as home |
|---|---:|:-:|
| דירה בבית קומות | 1,972,801 | yes |
| ד. מגורים | 320,040 | yes |
| מגורים | 272,934 | yes |
| ללא תיכנון | 98,312 |  |
| קוטג' דו משפחתי | 84,234 | yes |
| קוטג' חד משפחתי | 55,412 | yes |
| לא מעובדת | 52,807 |  |
| קרקע | 52,726 |  |
| משרד | 42,044 |  |
| חנות | 36,391 |  |
| בית בודד | 30,158 | yes |
| בניין | 29,738 |  |
| קומבינציה | 27,851 |  |
| מחסנים | 27,523 |  |
| דירת גן | 26,940 | yes |
| תעשיה | 19,645 |  |
| חניה | 9,133 |  |
| במשק חקלאי-נחלה | 8,726 |  |
| דירת גג | 7,061 | yes |
| קוטג' טורי | 6,504 | yes |
| מלאכה | 6,491 |  |
| מסחרי + משרדים | 5,614 |  |
| דירת נופש | 3,193 |  |
| אופציה | 2,944 |  |
| מסחרי + מגורים | 2,730 |  |
| בניני ציבור | 2,339 |  |
| קבוצת רכישה - קרקע מ | 2,103 |  |
| שלחין | 1,986 |  |
| מלונאות | 1,860 |  |
| משרדים + מגורים | 1,016 |  |
| מלונאות ונופש | 1,014 |  |
| דיור מוגן | 774 |  |
| משק חקלאי | 756 |  |
| פרדס | 753 |  |
| תעשייה | 668 |  |
| תחנת דלק | 526 |  |
| בעל + זכויות מים | 505 |  |
| פעולה באיגוד | 444 |  |
| חלוקה/יחוד דירות | 224 |  |
| בית אבות | 208 |  |
| מבנים חקלאיים | 169 |  |
| ניוד זכויות בניה | 123 |  |
| בתהליכי תכנון | 71 |  |
| קרקע ל-8 יחידות ומעל | 71 |  |
| - מהות- | 16 |  |
| בניה שאינה לחקלאות | 13 |  |
| קבוצת רכישה - חקלאית | 1 |  |

## Home sales: what the price figures use
Home sales in the archive: 2,776,084. Each is either clean or excluded by the first rule it fails.

| rule | excluded |
|---|---:|
| partial_share | 717,275 |
| date_unparseable | 0 |
| no_settlement_code | 25,059 |
| area_missing_or_implausible | 231,035 |
| amount_implausible | 496 |
| price_per_m2_implausible | 22,307 |
| **clean (used for price figures)** | **1,779,912** |

## Other fields
- Portion: 2,221,128 full share, 996,464 partial, 77,232 zero
- asset_area zero or blank: 587,217; non-zero median 95 m², 99th percentile 3446 m²
- declared_amount differs from deal_amount: 257,978; declared zero: 4,469

## Largest amounts in the archive
| date | settlement | amount ₪ | area m² | deal_nature | reason |
|---|---|---:|---:|---|---|
| 2023-12-11 |  | 8,945,820,686 | 0 | תעשיה | not_home |
| 2020-06-10 | רמת חובב | 4,373,868,004 | 0 | תעשיה | not_home |
| 2023-03-31 | פתח תקווה | 1,932,000,000 | 0 | חנות | not_home |
| 2025-12-31 |  | 1,728,000,000 | 0 | חנות | not_home |
| 2021-12-27 | אליקים | 1,599,957,000 | 1700000 | ללא תיכנון | not_home |
| 2021-09-13 | רמלה | 1,518,181,818 | 274000 | מסחרי + משרדים | not_home |
| 2021-08-24 | תל אביב -יפו | 1,403,025,486 | 0 | ללא תיכנון | not_home |
| 2022-04-10 | תל אביב -יפו | 1,318,354,651 | 0 | ללא תיכנון | not_home |
| 2021-08-23 | תל אביב -יפו | 1,264,172,742 | 0 | ללא תיכנון | not_home |
| 2024-12-31 | תנובות | 1,252,379,800 | 0 | תעשיה | not_home |

## Rows and clean sales by year
| year | rows | home rows | clean home sales | partial year |
|---:|---:|---:|---:|:-:|
| 1998 | 82,715 | 62,546 | 42,233 |  |
| 1999 | 95,453 | 72,471 | 46,114 |  |
| 2000 | 82,006 | 66,840 | 36,516 |  |
| 2001 | 83,701 | 69,554 | 40,960 |  |
| 2002 | 81,506 | 66,393 | 42,180 |  |
| 2003 | 76,695 | 65,571 | 39,978 |  |
| 2004 | 83,916 | 75,550 | 41,181 |  |
| 2005 | 89,064 | 79,386 | 38,627 |  |
| 2006 | 96,352 | 86,404 | 38,461 |  |
| 2007 | 110,308 | 99,501 | 63,363 |  |
| 2008 | 104,601 | 93,521 | 61,171 |  |
| 2009 | 112,991 | 101,908 | 67,115 |  |
| 2010 | 119,163 | 106,465 | 68,616 |  |
| 2011 | 98,613 | 86,095 | 55,227 |  |
| 2012 | 115,817 | 103,152 | 68,133 |  |
| 2013 | 127,775 | 113,762 | 74,887 |  |
| 2014 | 118,613 | 104,552 | 66,880 |  |
| 2015 | 139,718 | 124,406 | 82,385 |  |
| 2016 | 129,903 | 114,264 | 75,397 |  |
| 2017 | 118,103 | 101,498 | 63,456 |  |
| 2018 | 122,389 | 103,710 | 67,005 |  |
| 2019 | 129,224 | 112,244 | 74,886 |  |
| 2020 | 130,596 | 112,690 | 75,720 |  |
| 2021 | 189,300 | 166,442 | 115,295 |  |
| 2022 | 151,985 | 129,395 | 86,192 |  |
| 2023 | 107,510 | 87,518 | 58,219 |  |
| 2024 | 141,525 | 119,157 | 82,976 |  |
| 2025 | 127,591 | 105,775 | 71,040 |  |
| 2026 | 50,459 | 45,314 | 35,699 | yes |

## Largest home sales (before the price rules)
| date | settlement | amount ₪ | area m² | deal_nature | reason |
|---|---|---:|---:|---|---|
| 2021-12-02 | תל אביב -יפו | 936,294,732 | 0 | מגורים | area_missing_or_implausible |
| 2022-12-28 | הרצלייה | 923,991,012 | 1 | מגורים | area_missing_or_implausible |
| 2025-03-19 | תל אביב -יפו | 810,279,009 | 1 | מגורים | area_missing_or_implausible |
| 2025-03-19 | תל אביב -יפו | 772,146,450 | 0 | מגורים | area_missing_or_implausible |
| 2025-03-19 | תל אביב -יפו | 768,036,129 | 0 | מגורים | area_missing_or_implausible |
| 2010-06-15 | אביטל | 708,005,000 | 652 | מגורים | price_per_m2_implausible |
| 2025-03-19 | תל אביב -יפו | 703,871,623 | 1 | מגורים | area_missing_or_implausible |
| 2003-04-30 | ירושלים | 677,967,000 | 0 | דירה בבית קומות | area_missing_or_implausible |
| 2010-04-15 | תל אביב -יפו | 648,432,000 | 0 | מגורים | partial_share |
| 2023-01-16 | ירושלים | 637,500,000 | 1 | מגורים | partial_share |

## Limits
- Price uses deal_amount. declared_amount differs in a minority of rows and is reported above, not used.
- Per-m² figures use asset_area, which the archive leaves at zero or blank for many rows; those rows are excluded from per-m² figures only.
- Only full-ownership rows (portion = 1) are priced. A share of a unit is not a per-unit price.
- Home sales with an unparseable deal date are excluded from every price figure, since they cannot be placed in a year.
- Prices are nominal ₪ at the time of each deal. No inflation adjustment is applied.
- Plausibility limits are judgement calls (see README). Changing them changes the counts in the waterfall.
- Settlement codes are joined to CBS by code, not by name. Archive spellings differ from CBS for some codes; the CBS spelling is shown.
- Codes CBS does not list (3400, Hebron) stay in the locality tables with no CBS name, district or map point.
- Rows with a blank settlement code (צהל) cannot be placed in a locality, so they are never counted as clean sales.
