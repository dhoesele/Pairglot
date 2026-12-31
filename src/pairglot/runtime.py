"""Explicit, serialized ownership of local translation directions."""

from os import PathLike
from pathlib import Path
from threading import Lock
from typing import Self, TypedDict

from ._inference import load_splitter, translate_steps
from ._model import Model, load_model
from ._validation import (
    MAX_DECODING_LENGTH,
    MAX_INPUT_LENGTH,
    MAX_THREADS,
    bounded_int,
    language_code,
    valid_text,
)
from .errors import RouteUnavailable, RuntimeClosed


class Translation(TypedDict):
    """Caller-owned plain data. Only requests without inference have a null score."""

    text: str
    score: float | None
    route: list[str]
    step_scores: list[float]


def _pair(source: str, target: str) -> tuple[str, str]:
    return language_code(source), language_code(target)


class Runtime:
    """Keep chosen models resident. Operations on a runtime share one lock."""

    def __init__(
        self, *, threads: int = 1, via_english: bool = True, split: bool = True
    ):
        bounded_int(threads, "threads", MAX_THREADS)
        if type(via_english) is not bool or type(split) is not bool:
            raise ValueError("via_english and split must be booleans.")
        self._threads = threads
        self._via_english = via_english
        self._split = split
        self._nlp = None
        self._models: dict[tuple[str, str], Model] = {}
        self._closed = False
        self._lock = Lock()

    def _ensure_open(self):
        if self._closed:
            raise RuntimeClosed("This runtime is closed.")

    def load(
        self,
        path: str | PathLike[str],
        *,
        max_input_length: int = 1024,
        max_decoding_length: int = 256,
    ) -> tuple[str, str]:
        """Load a trusted archive, or return the resident direction for this path."""
        with self._lock:
            self._ensure_open()
            bounded_int(max_input_length, "max_input_length", MAX_INPUT_LENGTH)
            bounded_int(max_decoding_length, "max_decoding_length", MAX_DECODING_LENGTH)
            path = Path(path).absolute()
            # Repeating the original path works even after the archive is removed.
            for pair, model in self._models.items():
                if model.path == path:
                    return pair
            pair, model = load_model(
                path, self._threads, self._models, max_input_length, max_decoding_length
            )
            self._models[pair] = model
            return pair

    def loaded_pairs(self) -> tuple[tuple[str, str], ...]:
        """Return an immutable snapshot in load order."""
        with self._lock:
            return tuple(self._models)

    def is_loaded(self, source: str, target: str) -> bool:
        """Check direct residency only."""
        with self._lock:
            return _pair(source, target) in self._models

    def _route(self, source, target):
        if (source, target) in self._models:
            return [source, target]
        if (
            self._via_english
            and "en" not in (source, target)
            and (source, "en") in self._models
            and ("en", target) in self._models
        ):
            return [source, "en", target]
        raise RouteUnavailable("No loaded route for this direction.")

    def translate(self, text: str, source: str, target: str) -> Translation:
        """Translate and score the entire request without changing residency."""
        with self._lock:
            self._ensure_open()
            source, target = _pair(source, target)
            if not valid_text(text):
                raise ValueError("Expected a valid Unicode text string.")
            if source == target or not text or text.isspace():
                return {
                    "text": text,
                    "score": None,
                    "route": [source],
                    "step_scores": [],
                }
            route = self._route(source, target)
            if self._split and self._nlp is None:
                self._nlp = load_splitter()
            return translate_steps(text, route, self._models, self._nlp)

    def _unload(self, pair):
        if pair not in self._models:
            return False
        self._models[pair].release()
        del self._models[pair]
        if not self._models:
            self._nlp = None
        return True

    def unload(self, source: str, target: str) -> bool:
        """Release one direction. Failed unloads retain ownership for retry."""
        with self._lock:
            return self._unload(_pair(source, target))

    def close(self) -> None:
        """Stop serving requests and attempt to release every remaining direction."""
        with self._lock:
            self._closed = True
            self._nlp = None
            errors = []
            for pair in tuple(self._models):
                try:
                    self._unload(pair)
                except Exception as exc:  # noqa: BLE001 - Attempt every unload.
                    exc.add_note(f"Could not release {pair[0]} -> {pair[1]}.")
                    errors.append(exc)
            if errors:
                raise ExceptionGroup("Model cleanup failed. Retry close().", errors)

    def __enter__(self) -> Self:
        with self._lock:
            self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
