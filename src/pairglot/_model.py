"""Validate one trusted local archive and own its native resources."""

import os
import re
import shutil
import stat
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from ._bpe import BPETokenizer
from ._validation import language_code, read_json
from ._zip import check_archive
from .errors import InvalidPackage, ModelConflict, UnsupportedPackage

_MIB = 1024**2
_MAX_ENTRIES = 1024
_MAX_TOTAL = 5 * 1024 * _MIB
_MAX_ARCHIVE = _MAX_TOTAL + 64 * _MIB  # compression and ZIP overhead
_SHARED = "model/shared_vocabulary.json"
_SEPARATE = ("model/source_vocabulary.json", "model/target_vocabulary.json")


def _members(archive):
    entries = archive.infolist()
    if (
        not 1 <= len(entries) <= _MAX_ENTRIES
        or sum(e.file_size for e in entries) > _MAX_TOTAL
    ):
        raise InvalidPackage("Archive exceeds the entry or size limit, or is empty.")
    root = None
    names = set()
    files = {}
    for entry in entries:
        name = entry.orig_filename.removesuffix("/")
        if (
            not entry.filename
            or len(name) > 1024
            or re.search(r"[:\\\x00-\x1f\x7f-\x9f]", name)
        ):
            raise InvalidPackage("Unsafe archive entry name.")
        parts = name.split("/")
        kind = stat.S_IFMT(entry.external_attr >> 16)
        expected = stat.S_IFDIR if entry.is_dir() else stat.S_IFREG
        if (
            any(part in ("", ".", "..") for part in parts)
            or kind not in (0, expected)
            or entry.flag_bits & 0x41
            or (entry.is_dir() and entry.file_size)
            or name in names
        ):
            raise InvalidPackage("Unsafe, encrypted or duplicate archive entry.")
        names.add(name)
        root = root or parts[0]
        if parts[0] != root or (len(parts) == 1 and not entry.is_dir()):
            raise InvalidPackage("Expected a single top-level package directory.")
        if not entry.is_dir():
            files["/".join(parts[1:])] = entry
    for name in names:
        local = name.partition("/")[2]
        if any(local[:i] in files for i, char in enumerate(local) if char == "/"):
            raise InvalidPackage("A package file also acts as a directory.")
    return files


def _required(files, name, limit):
    entry = files.get(name)
    if not entry or not 0 < entry.file_size <= limit:
        raise InvalidPackage(f"Missing, empty or oversized {name}.")
    if entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise UnsupportedPackage("Expected stored or deflated ZIP members.")
    return entry


def _read(archive, entry):
    with archive.open(entry) as stream:
        raw = stream.read(entry.file_size)
    if len(raw) != entry.file_size:
        raise InvalidPackage("Incomplete archive entry.")
    return raw


def _json(archive, entry):
    raw = _read(archive, entry)
    try:
        value = read_json(raw)
    except (ValueError, RecursionError):
        raise InvalidPackage("Malformed JSON in package.") from None
    return raw, value


def _metadata(archive, files, loaded):
    _, meta = _json(archive, _required(files, "metadata.json", 64 * 1024))
    if not isinstance(meta, dict):
        raise InvalidPackage("Expected a metadata object.")
    if meta.get("type", "translate") != "translate":
        raise UnsupportedPackage("Expected a translation package.")
    try:
        pair = language_code(meta.get("from_code")), language_code(meta.get("to_code"))
    except ValueError:
        raise InvalidPackage("Expected two distinct language codes.") from None
    if pair[0] == pair[1]:
        raise InvalidPackage("Expected two distinct language codes.")
    if pair in loaded:
        raise ModelConflict(
            "Unload the existing direction before loading another archive."
        )
    prefix = meta.get("target_prefix", "")
    if not isinstance(prefix, str) or re.search(r"\s", prefix):
        raise InvalidPackage("Expected a single target prefix token.")
    return pair, prefix


def _configuration(archive, files, directory, prefix):
    raw, config = _json(archive, _required(files, "model/config.json", _MIB))
    if not isinstance(config, dict):
        raise InvalidPackage("Expected a CTranslate2 configuration object.")
    (directory / "config.json").write_bytes(raw)
    eos = config.get("eos_token", "</s>")
    if not isinstance(eos, str) or not re.fullmatch(r"\S+", eos) or prefix == eos:
        raise InvalidPackage("Expected a single end token.")

    if _SHARED in files and any(name in files for name in _SEPARATE):
        raise InvalidPackage("Ambiguous shared and separate vocabularies.")
    vocabularies = (_SHARED,) if _SHARED in files else _SEPARATE
    for name in vocabularies:
        raw, vocabulary = _json(archive, _required(files, name, 64 * _MIB))
        if (
            not isinstance(vocabulary, list)
            or not vocabulary
            or not all(isinstance(token, str) for token in vocabulary)
        ):
            raise InvalidPackage("Expected a JSON array of vocabulary tokens.")
        if name == vocabularies[-1] and (
            eos not in vocabulary or (prefix and prefix not in vocabulary)
        ):
            raise InvalidPackage("Missing end token or prefix in target vocabulary.")
        (directory / Path(name).name).write_bytes(raw)
        del raw, vocabulary
    return eos


def _tokenizer(archive, files, pair):
    if "sentencepiece.model" in files:
        data = _read(archive, _required(files, "sentencepiece.model", 64 * _MIB))
        import sentencepiece

        try:
            return sentencepiece.SentencePieceProcessor(model_proto=data)
        except (RuntimeError, ValueError):
            raise InvalidPackage(
                "Could not load the SentencePiece tokenizer."
            ) from None
    if "bpe.model" in files:
        data = _read(archive, _required(files, "bpe.model", 64 * _MIB))
        return BPETokenizer(data, *pair)
    raise InvalidPackage("Expected sentencepiece.model or bpe.model.")


def _prepare(archive, directory, loaded):
    files = _members(archive)
    pair, prefix = _metadata(archive, files, loaded)
    weights = _required(files, "model/model.bin", 4096 * _MIB)
    eos = _configuration(archive, files, directory, prefix)
    tokenizer = _tokenizer(archive, files, pair)
    with (
        archive.open(weights) as source,
        (directory / "model.bin").open("xb") as target,
    ):
        shutil.copyfileobj(source, target, 256 * 1024)
        if target.tell() != weights.file_size:
            raise InvalidPackage("Incomplete model weights.")
    return pair, tokenizer, [prefix] if prefix else [], eos


def _release(engine, timeout=1.0):
    # CTranslate2 can skip an unload while a completed batch is being retired.
    deadline = time.monotonic() + timeout
    while engine.model_is_loaded:
        if not engine.num_active_batches and not engine.num_queued_batches:
            engine.unload_model(to_cpu=False)
            if not engine.model_is_loaded:
                return
        if time.monotonic() >= deadline:
            raise TimeoutError("Model is still loaded. Retry unloading it.")
        time.sleep(0.001)


@dataclass
class Model:
    path: Path
    engine: Any
    tokenizer: Any
    prefix: list[str]
    eos: str
    max_input_length: int
    max_decoding_length: int
    archive_stat: os.stat_result | None = None

    def decode(self, pieces: list[str]) -> str:
        text = self.tokenizer.decode_pieces(pieces)
        if isinstance(self.tokenizer, BPETokenizer):
            return text
        # Some SentencePiece models leave literal word boundaries after decoding.
        return text.replace("▁", " ")

    def is_alias(self, info):
        # Check both the file we loaded and the path as it exists now. The
        # original name can be retargeted or its inode reused after deletion.
        if self.archive_stat is None or not os.path.samestat(info, self.archive_stat):
            return False
        try:
            return os.path.samestat(info, self.path.stat())
        except OSError:
            return False

    def release(self):
        _release(self.engine)
        self.engine = self.tokenizer = None


def load_model(path, threads, loaded, max_input_length, max_decoding_length):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise InvalidPackage("Expected a regular local file.")
    for pair, model in loaded.items():
        if model.is_alias(info):
            return pair, model

    engine = None
    try:
        # A file-backed loader avoids retaining a second serialized copy of the weights.
        with TemporaryDirectory(prefix="pairglot-") as directory:
            try:
                with path.open("rb") as stream:
                    archive_stat = check_archive(stream, _MAX_ARCHIVE, _MAX_ENTRIES)
                    with ZipFile(stream) as archive:
                        pair, tokenizer, prefix, eos = _prepare(
                            archive, Path(directory), loaded
                        )
            except (
                BadZipFile,
                EOFError,
                zlib.error,
                UnicodeError,
                NotImplementedError,
            ):
                raise InvalidPackage("Could not read the ZIP archive.") from None

            import ctranslate2

            try:
                engine = ctranslate2.Translator(
                    directory, device="cpu", inter_threads=1, intra_threads=threads
                )
            except (RuntimeError, ValueError):
                raise InvalidPackage("Could not load the CTranslate2 model.") from None
            if not engine.model_is_loaded:
                raise InvalidPackage("CTranslate2 did not load the model.")
        model = Model(
            path,
            engine,
            tokenizer,
            prefix,
            eos,
            max_input_length,
            max_decoding_length,
            archive_stat,
        )
        return pair, model
    except BaseException:
        if engine is not None:
            _release(engine)
        raise
