"""Lightweight JSON schema validation and normalization for agent outputs.

This is intentionally small and dependency-free: it validates required
fields and basic types and fills sensible defaults so agents can proceed.
"""
from typing import Tuple, Dict, Any, List
from src.core.logger import logger


SCHEMAS = {
    "default": {
        "required": {
            "answer": str,
            "sources": list,
        },
        "optional": {
            "disclaimer": str,
            "confidence": (int, float),
        }
    },
    "financial_qa": {
        "required": {
            "answer": str,
            "sources": list,
        },
        "optional": {
            "disclaimer": str,
            "confidence": (int, float),
            "follow_up_questions": list,
        }
    }
}


def validate_and_normalize(obj: Dict[str, Any], schema_name: str = "default") -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate `obj` against a small schema and normalize defaults.

    Returns (is_valid, errors, normalized_obj).
    """
    schema = SCHEMAS.get(schema_name, SCHEMAS["default"]) if schema_name else SCHEMAS["default"]
    errors: List[str] = []

    # Ensure we have a dict
    if not isinstance(obj, dict):
        errors.append("output is not a JSON object")
        logger.warning("Validation failed: output is not a dict")
        return False, errors, {}

    # Required
    for key, typ in schema.get("required", {}).items():
        if key not in obj:
            errors.append(f"missing required key: {key}")
            # provide a safe default
            obj[key] = "" if typ is str else []
        else:
            if not isinstance(obj[key], typ):
                errors.append(f"key '{key}' has wrong type: expected {typ}, got {type(obj[key])}")
                # attempt to coerce simple cases
                if isinstance(obj[key], (int, float)) and typ is str:
                    obj[key] = str(obj[key])
                else:
                    # fallback default
                    obj[key] = "" if typ is str else []

    # Optional
    for key, typ in schema.get("optional", {}).items():
        if key in obj and not isinstance(obj[key], typ):
            errors.append(f"optional key '{key}' has wrong type: expected {typ}, got {type(obj[key])}")
            # strip or coerce
            if typ is str:
                obj[key] = str(obj.get(key, ""))
            elif typ is list:
                obj[key] = list(obj.get(key) or [])
            else:
                obj[key] = obj.get(key)

    is_valid = len(errors) == 0
    if not is_valid:
        logger.warning("Validation issues for schema %s: %s", schema_name, errors)

    return is_valid, errors, obj
