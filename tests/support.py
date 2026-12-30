"""Small synthetic archives and synchronous native stand-ins."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from pairglot import Runtime


def members(source="en", target="de", **meta):
    metadata = dict(type="translate", from_code=source, to_code=target, links=[])
    metadata.update(meta)
    return {
        "metadata.json": json.dumps(metadata),
        "sentencepiece.model": b"tokenizer",
        "model/config.json": '{"eos_token":"</s>"}',
        "model/model.bin": b"weights",
        "model/shared_vocabulary.json": '["<unk>", "<s>", "</s>", "<de>"]',
    }


def write_package(path, files):
    with ZipFile(path, "w") as archive:
        for name, value in files.items():
            archive.writestr("package/" + name, value)
    return path


class Tokenizer:
    def __init__(self, *, model_proto):
        if model_proto != b"tokenizer":
            raise RuntimeError("Bad tokenizer")
        self.encoded = []
        self.decoded = []

    def encode(self, text, *, out_type):
        assert out_type is str
        self.encoded.append(text)
        return [text]

    def decode_pieces(self, pieces):
        self.decoded.append(pieces)
        return "".join(pieces)


class Engine:
    def __init__(self, directory, **options):
        self.directory = Path(directory)
        self.files = {p.name: p.read_bytes() for p in self.directory.iterdir()}
        if self.files["model.bin"] != b"weights":
            raise RuntimeError("Bad weights")
        self.eos = json.loads(self.files["config.json"]).get("eos_token", "</s>")
        self.options = options
        self.model_is_loaded = True
        self.num_active_batches = self.num_queued_batches = 0
        self.translations = self.scores = self.unloads = 0
        self.skips = 0
        self.generate = lambda source: source

    def translate_batch(self, batch, **options):
        assert self.model_is_loaded
        self.translations += 1
        self.last_options = options
        prefix = (options["target_prefix"] or [[]])[0]
        tokens = prefix + self.generate(batch[0]) + [self.eos]
        return [SimpleNamespace(hypotheses=[tokens])]

    def score_batch(self, sources, targets, *, offset, max_input_length):
        assert self.model_is_loaded
        self.scores += 1
        self.last_score = sources, targets, offset, max_input_length
        tokens = targets[0][offset:] + [self.eos]
        return [SimpleNamespace(tokens=tokens, log_probs=[-1.0] * len(tokens))]

    def unload_model(self, *, to_cpu):
        assert not to_cpu and not self.num_active_batches and not self.num_queued_batches
        self.unloads += 1
        if self.unloads > self.skips:
            self.model_is_loaded = False


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.native = SimpleNamespace(Translator=Engine)
        self.spm = SimpleNamespace(SentencePieceProcessor=Tokenizer)
        self.enterContext(patch.dict(sys.modules, ctranslate2=self.native, sentencepiece=self.spm))
        self.runtime = self.enterContext(Runtime())

    def archive(self, source="en", target="de", **meta):
        path = self.root / f"{source}_{target}.argosmodel"
        return write_package(path, members(source, target, **meta))

    def load(self, source="en", target="de", **options):
        pair = self.runtime.load(self.archive(source, target), **options)
        return self.runtime._models[pair]
