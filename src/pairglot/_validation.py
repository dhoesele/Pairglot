"""Shared input checks for archives, callers and JSON Lines."""

import json
import re


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def language_code(code):
    pattern = r"[a-zA-Z]{2,3}(?:[-_][a-zA-Z0-9]{2,8})*"
    if not isinstance(code, str) or not re.fullmatch(pattern, code):
        raise ValueError("Expected a valid language code.")
    return code.lower()


def valid_text(value):
    return isinstance(value, str) and not re.search(r"[\ud800-\udfff]", value)


def _unique_fields(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("Duplicate JSON field.")
    return result


def _invalid_constant(_):
    raise ValueError("Invalid JSON number.")


def read_json(data):
    return json.loads(
        data.decode("utf-8"), object_pairs_hook=_unique_fields, parse_constant=_invalid_constant
    )
