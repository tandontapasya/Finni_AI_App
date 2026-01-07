
"""
Retry decorator utility with exponential backoff for robust function execution.
"""
import time
import functools
import logging

logger = logging.getLogger("finnie_ai.utils.retry")

def retry(exceptions=(Exception,), tries=3, delay=1.0, backoff=2.0, on_retry=None):
    """
    Simple retry decorator with exponential backoff.
    """
    def deco(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _tries, _delay = tries, delay
            while _tries > 1:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    logger.warning("Retryable error: %s. Retrying in %.1fs (%d attempts left).", e, _delay, _tries-1)
                    if on_retry:
                        try:
                            on_retry(e)
                        except Exception:
                            pass
                    time.sleep(_delay)
                    _tries -= 1
                    _delay *= backoff
            return func(*args, **kwargs)
        return wrapper
    return deco
