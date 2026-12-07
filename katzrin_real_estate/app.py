"""Real-estate deals in Katzrin, from the data.gov.il open-data store.

Set the dataset's resource ID in the sidebar, or in the DATA_GOV_RESOURCE_ID
environment variable.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from datagov import DataGovError, fetch_records

st.set_page_config(page_title="Katzrin real-estate deals", layout="wide")
st.title("🏘️ Real-estate deals in Katzrin (open data)")

st.sidebar.header("Source")
resource_id = st.sidebar.text_input(
    "data.gov.il resource ID",
    value=os.environ.get("DATA_GOV_RESOURCE_ID", ""),
    help="The id of the resource on data.gov.il, from its API section.",
)
query = st.sidebar.text_input("Search text", value="קצרין")
max_records = st.sidebar.number_input("Most records to fetch", 100, 20_000, 5_000, step=100)


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching from data.gov.il…")
def load(resource_id: str, query: str, max_records: int) -> pd.DataFrame:
    return fetch_records(resource_id, query, max_records=max_records)


if not resource_id.strip():
    st.info(
        "No dataset is set. Enter a data.gov.il resource ID in the sidebar, "
        "or set DATA_GOV_RESOURCE_ID before starting the app."
    )
    st.stop()

try:
    deals = load(resource_id.strip(), query, int(max_records))
except DataGovError as exc:
    st.error(str(exc))
    st.stop()

st.metric("Records", f"{len(deals):,}")
if deals.empty:
    st.warning(f"No records match “{query}”.")
else:
    st.dataframe(deals, width="stretch", hide_index=True)
    st.download_button(
        "Download CSV",
        data=deals.to_csv(index=False).encode("utf-8-sig"),
        file_name="katzrin_deals.csv",
        mime="text/csv",
    )
