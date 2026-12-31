"""Subword BPE 0.2 with per-model merge ranks and no word cache."""

from io import BytesIO
from itertools import pairwise

from .errors import InvalidPackage, UnsupportedPackage


def _read_ranks(data: bytes) -> dict[tuple[str, str], int]:
    lines = BytesIO(data)
    if lines.readline().strip() != b"#version: 0.2":
        raise UnsupportedPackage("Expected a BPE model with #version: 0.2.")
    ranks = {}
    for rank, line in enumerate(lines):
        try:
            left, right = line.decode("utf-8").split(maxsplit=2)
        except ValueError:
            raise InvalidPackage(f"Invalid BPE rule on line {rank + 2}.") from None
        # If a pair occurs more than once its first rank wins.
        ranks.setdefault((left, right), rank)
    if not ranks:
        raise InvalidPackage("Missing BPE merge rules.")
    return ranks


def _pieces(word, ranks):
    if len(word) == 1:
        yield word
        return
    # In 0.2 the final character starts out attached to the end-of-word tag.
    symbols = list(word)
    symbols[-1] += "</w>"
    while pair := min(
        (p for p in pairwise(symbols) if p in ranks),
        key=ranks.__getitem__,
        default=None,
    ):
        # Merge every non-overlapping occurrence, left to right, before
        # considering newly adjacent pairs.
        merged = []
        i = 0
        while i < len(symbols):
            if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
                merged.append(pair[0] + pair[1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
    for piece in symbols[:-1]:
        yield piece + "@@"
    yield symbols[-1].removesuffix("</w>")


class BPETokenizer:
    def __init__(self, data: bytes, source: str, target: str):
        self._ranks = _read_ranks(data)
        try:
            from sacremoses import (
                MosesDetokenizer,
                MosesPunctNormalizer,
                MosesTokenizer,
            )
        except ImportError:
            raise UnsupportedPackage(
                "BPE requires Sacremoses. Install pairglot[bpe] locally."
            ) from None

        self._normalizer = MosesPunctNormalizer(source)
        self._tokenizer = MosesTokenizer(source)
        self._detokenizer = MosesDetokenizer(target)

    def encode(self, text: str, *, out_type=str) -> list[str]:
        if out_type is not str:
            raise TypeError("BPE supports only string pieces.")
        words = self._tokenizer.tokenize(self._normalizer.normalize(text))
        return [piece for word in words if word for piece in _pieces(word, self._ranks)]

    def decode_pieces(self, pieces: list[str]) -> str:
        # Strip only continuation suffixes, preserving literal @ inside words.
        words = " ".join(pieces).removesuffix("@@").replace("@@ ", "").split(" ")
        return self._detokenizer.detokenize(words)
