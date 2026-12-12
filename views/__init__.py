"""Pages of the app. Each module exposes a render() function."""
import pandas as pd
import streamlit as st

import data


@st.cache_data
def get_df() -> pd.DataFrame:
    return data.load()


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)
