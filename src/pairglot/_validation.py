"""Shared input checks for archives, callers and JSON Lines."""

import json
import math
import re

MAX_THREADS = 256
MAX_INPUT_LENGTH = 100_000
MAX_DECODING_LENGTH = 10_000


def bounded_int(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}.")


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


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Invalid JSON number.")
    return number


def read_json(data):
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_unique_fields,
        parse_constant=_finite_float,
        parse_float=_finite_float,
    )
