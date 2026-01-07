
"""
Session utility for yfinance: provides a persistent requests session with browser headers.
"""

import requests
from functools import lru_cache

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/119.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Connection": "keep-alive",
}

@lru_cache(maxsize=1)
def get_yf_session():
    """
    Returns a persistent session for yfinance with realistic browser headers.
    Cached so the same session is reused across calls.
    """
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session
