
"""
Streamlit helper utilities for caching and displaying sources in the UI.
"""
import streamlit as st
from functools import wraps

def cached_resource(func):
    """
    Use Streamlit caching when available.
    """
    try:
        return st.cache_resource(func)
    except Exception:
        return func

def show_sources(sources):
    if not sources:
        return
    with st.expander("Sources"):
        for s in sources:
            st.write(f"- {s}")
