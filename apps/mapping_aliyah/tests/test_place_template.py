import pandas as pd

import place_template


def _df(n=8):
    rows = []
    for i in range(n):
        rows.append(
            {
                "key": f"k{i}",
                "name": f"Place{i}",
                "name_he": f"מקום{i}",
                "name_ar": "",
                "region": "North",
                "district": "North" if i < n - 1 else "South",
                "population": 5000 + i * 100,
                "age_median": 28 + i,
                "household_size_avg": 3.1 + i * 0.1,
                "academic_degree_pcnt": 20 + i,
                "employee_median_annual_wage": 100000 + i * 1000,
                "own_home_pcnt": 60 + i,
                "pop_growth_2023_2024_pcnt": 1.0 + i * 0.1,
                "elevation_m": 100 + i,
                "arnona_avg_2025_ils_m2": 20 + i,
            }
        )
    return pd.DataFrame(rows)


def test_profile_is_fixed_and_non_sensitive():
    df = _df()
    row = df.iloc[0].to_dict()
    prof = place_template.place_profile(df, row)
    keys = [p["key"] for p in prof]
    assert keys == list(place_template.MEASURE_META)
    for forbidden in ("religion", "olim", "aliya", "origin"):
        assert all(forbidden not in k for k in keys)
    p = prof[0]
    assert p["value"] != "—"
    assert p["year"] == "2022"
    assert p["source"]
    assert p["israel"] == "—"  # no national row supplied, never invented


def test_blank_is_suppression_not_zero():
    df = _df()
    row = df.iloc[0].to_dict()
    row["age_median"] = None
    prof = place_template.place_profile(df, row)
    p = next(x for x in prof if x["key"] == "age_median")
    assert p["value"] == "—"
    assert "never zero" in p["suppression"]
    assert "Not published" in p["suppression"]


def test_small_place_suppression_label():
    label = place_template.suppression_label({"population": 300}, "age_median")
    assert "under 2,000" in label and "never zero" in label
    assert "fewer than 5" in place_template.suppression_label({"population": 9000}, "olim_arrivals_2025")


def test_peer_context_needs_five_peers():
    df = _df(3)
    row = df.iloc[0].to_dict()
    prof = place_template.place_profile(df, row)
    p = prof[0]
    assert p["district_median"] == "—"
    assert p["similar_size_median"] == "—"
    big = _df(10)
    p2 = place_template.place_profile(big, big.iloc[0].to_dict())[0]
    assert p2["district_median"] != "—"
    assert p2["similar_size_median"] != "—"


def test_trust_strip_has_required_parts():
    strip = place_template.trust_strip(1708, "1 January 2026")
    for part in ("Source:", "Page data built:", "Coverage:", "Caveat:"):
        assert part in strip
    assert "never zero" in strip


def test_next_steps_official_and_checked():
    steps = place_template.next_steps()
    assert len(steps) == 3
    urls = " ".join(s["url"] for s in steps)
    for host in ("gov.il", "nbn.org.il", "jewishagency.org"):
        assert host in urls
    assert all(s["checked"] == place_template.CHECKED_DATE for s in steps)
    assert all(s["he"] for s in steps)


def test_autocomplete_he_en_held_index():
    labels = place_template.autocomplete_labels(_df(2))
    assert set(labels) == {"k0", "k1"}
    assert "Place0" in labels["k0"] and "מקום0" in labels["k0"]


def test_how_counted_has_source_year():
    text = place_template.how_counted("age_median")
    assert "Source:" in text and "Year: 2022" in text
