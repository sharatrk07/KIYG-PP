"""Khelo India Winter Games 2024: medal explorer."""
from pathlib import Path

import streamlit as st

from views import athletes, events, overview, teams

st.set_page_config(page_title="KIWG 2024 · Medal Explorer", page_icon="🏔️", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'styles.css').read_text()}</style>", unsafe_allow_html=True)

navigation = st.navigation(
    [
        st.Page(overview.render, title="Overview", icon="🏔️", url_path="overview", default=True),
        st.Page(athletes.render, title="Athletes", icon="⛷️", url_path="athletes"),
        st.Page(events.render, title="Events", icon="🎿", url_path="events"),
        st.Page(teams.render, title="Teams", icon="🏆", url_path="teams"),
    ],
    position="top",
)
navigation.run()

st.markdown('<div class="footer">Data: Khelo India Winter Games 2024 medal list. Team medals are counted once per team.</div>',
            unsafe_allow_html=True)
