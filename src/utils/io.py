
"""
I/O utilities for reading and writing JSON and JSONL files, with atomic write support.
"""
from pathlib import Path
import orjson
import json

def read_json(path):
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def write_json_atomic(path, obj):
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(orjson.dumps(obj))
    tmp.replace(p)

def read_jsonl(path):
    p = Path(path)
    items = []
    with p.open("rb") as f:
        for line in f:
            if line.strip():
                items.append(orjson.loads(line))
    return items
