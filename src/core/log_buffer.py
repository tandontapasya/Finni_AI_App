import logging
from collections import deque
from typing import List


class InMemoryLogHandler(logging.Handler):
    def __init__(self, capacity: int = 1000):
        super().__init__()
        self.buffer = deque(maxlen=capacity)
        self.setFormatter(logging.Formatter("%(asctime)s — %(levelname)s — %(name)s — %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.buffer.append(msg)
        except Exception:
            pass

    def get_logs(self, tail: int = 200) -> List[str]:
        # return the last `tail` log lines
        return list(self.buffer)[-tail:]


_GLOBAL_HANDLER = None


def attach_to(logger: logging.Logger, capacity: int = 1000):
    global _GLOBAL_HANDLER
    if _GLOBAL_HANDLER is None:
        _GLOBAL_HANDLER = InMemoryLogHandler(capacity=capacity)
        logger.addHandler(_GLOBAL_HANDLER)
    return _GLOBAL_HANDLER


def get_logs(tail: int = 200):
    if _GLOBAL_HANDLER is None:
        return []
    return _GLOBAL_HANDLER.get_logs(tail=tail)
