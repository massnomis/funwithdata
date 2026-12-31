# Israel Weather, Streamlit version

**Status: canonical**

The same data and rules as [`apps/weather/`](../weather/README.md), through its
`weather_core.py`. Town picker in Hebrew and English, temperature map by town, current, hourly and
7-day forecast, heat and cold lists, sea and Shabbat times. Rain radar and location are on the
main site only.

```bash
cd apps/weather_streamlit && streamlit run app.py --server.port 8831
cd apps/weather_streamlit && python -m pytest -q
```

No dependencies beyond Streamlit and pandas (pydeck comes with Streamlit).
`site_polish.py` is a byte-identical copy of `shared/site_polish.py`.

The proposed hostname is `weather-app.ziondata.link`; it needs DNS and a tunnel entry.
