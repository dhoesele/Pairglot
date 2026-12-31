"""Opt-in checks using local Pairtrain fixtures. No network or model discovery."""

import io
import json
import math
import os
import shutil
import unittest
import weakref
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from pairglot import RouteUnavailable, Runtime, TranslationError

EN_DE = os.environ.get("PAIRGLOT_EN_DE")
ES_EN = os.environ.get("PAIRGLOT_ES_EN")
DE_EN = os.environ.get("PAIRGLOT_DE_EN")


@unittest.skipUnless(EN_DE, "Set PAIRGLOT_EN_DE to a local English to German model")
class Native(unittest.TestCase):
    def test_real_residency_release_and_recovery(self):
        import ctranslate2
        import sentencepiece

        with (
            TemporaryDirectory() as work,
            Runtime(threads=1, via_english=False) as runtime,
            patch.object(
                ctranslate2, "Translator", wraps=ctranslate2.Translator
            ) as engines,
            patch.object(
                sentencepiece,
                "SentencePieceProcessor",
                wraps=sentencepiece.SentencePieceProcessor,
            ) as tokenizers,
        ):
            path = shutil.copyfile(EN_DE, Path(work) / "copy.argosmodel")
            pair = runtime.load(path)
            self.assertEqual(pair, ("en", "de"))
            model = runtime._models[pair]
            handles = [
                weakref.ref(item) for item in (model, model.engine, model.tokenizer)
            ]
            del model
            path.unlink()
            self.assertEqual(runtime.load(path), pair)
            self.assertIsNone(runtime._nlp)
            first = runtime.translate("The car is red.", *pair)
            splitter = weakref.ref(runtime._nlp)
            self.assertTrue(first["text"] and 0 <= first["score"] <= 1)
            for i in range(1000):
                result = runtime.translate(f"The car is red ax{i:08x}.", *pair)
                self.assertEqual(result["route"], ["en", "de"])
                self.assertEqual(result["step_scores"], [result["score"]])
            self.assertEqual((engines.call_count, tokenizers.call_count), (1, 1))
            self.assertIs(runtime._nlp, splitter())
            self.assertTrue(runtime.unload(*pair))
            self.assertIsNone(splitter())
            self.assertTrue(all(ref() is None for ref in handles))
            self.assertFalse(runtime.unload(*pair))
            with self.assertRaises(RouteUnavailable):
                runtime.translate("The car is red.", *pair)
            with self.assertRaises(FileNotFoundError):
                runtime.load(path)
            self.assertFalse(runtime.is_loaded(*pair))
            shutil.copyfile(EN_DE, path)
            self.assertEqual(runtime.load(path), pair)
            again = runtime.translate("The car is red.", *pair)
            self.assertEqual(first["text"], again["text"])
            self.assertAlmostEqual(first["score"], again["score"], delta=1e-6)
            self.assertEqual((engines.call_count, tokenizers.call_count), (2, 2))

    def test_limits_are_errors_and_recoverable(self):
        with Runtime(split=False) as runtime:
            pair = runtime.load(EN_DE)
            with self.assertRaisesRegex(TranslationError, "input pieces"):
                runtime.translate("The car is red. " * 2048, *pair)
            self.assertTrue(runtime.translate("The car is red.", *pair)["text"])
            runtime.unload(*pair)
            runtime.load(EN_DE, max_decoding_length=1)
            with self.assertRaisesRegex(TranslationError, "Incomplete"):
                runtime.translate("The car is red.", *pair)
            self.assertTrue(runtime.is_loaded(*pair))

    @unittest.skipUnless(DE_EN, "Set PAIRGLOT_DE_EN for real reverse-direction checks")
    def test_reverse_direction_has_independent_residency(self):
        with Runtime() as runtime:
            forward = runtime.load(EN_DE)
            reverse = runtime.load(DE_EN)
            self.assertEqual(reverse, ("de", "en"))
            english = runtime.translate("Das Auto ist rot.", *reverse)
            german = runtime.translate("The car is red.", *forward)
            self.assertEqual(english["route"], ["de", "en"])
            self.assertTrue(runtime.unload(*forward))
            self.assertEqual(runtime.translate("Das Auto ist rot.", *reverse), english)
            with self.assertRaises(RouteUnavailable):
                runtime.translate("The car is red.", *forward)
            runtime.load(EN_DE)
            self.assertTrue(runtime.unload(*reverse))
            self.assertEqual(runtime.translate("The car is red.", *forward), german)

    @unittest.skipUnless(ES_EN, "Set PAIRGLOT_ES_EN for an English pivot")
    def test_pivot_is_composition_of_two_residents(self):
        with Runtime() as runtime:
            first = runtime.load(ES_EN)
            second = runtime.load(EN_DE)
            self.assertEqual(first, ("es", "en"))
            text = "El coche es rojo."
            english = runtime.translate(text, *first)
            german = runtime.translate(english["text"], *second)
            result = runtime.translate(text, "es", "de")
            self.assertEqual(result["text"], german["text"])
            self.assertEqual(result["route"], ["es", "en", "de"])
            self.assertEqual(result["step_scores"], [english["score"], german["score"]])
            self.assertEqual(result["score"], min(result["step_scores"]))
            runtime.unload(*second)
            with self.assertRaises(RouteUnavailable):
                runtime.translate(text, "es", "de")
            self.assertEqual(runtime.translate(text, *first), english)
            runtime.load(EN_DE)
            self.assertEqual(runtime.translate(text, "es", "de"), result)

    def test_separate_vocabularies_prefix_and_native_token_alignment(self):
        # Repackage a tiny fixture in scratch space. Force its first output piece
        # as a tag, then independently score the full hypothesis including the tag.
        with Runtime() as reference:
            pair = reference.load(EN_DE)
            model = reference._models[pair]
            source = model.tokenizer.encode("The car is red.", out_type=str)
            (prediction,) = model.engine.translate_batch(
                [source],
                beam_size=4,
                length_penalty=0.2,
                replace_unknowns=True,
                return_end_token=True,
            )
            prefix = prediction.hypotheses[0][0]
        with TemporaryDirectory() as work, Runtime() as runtime:
            path = Path(work) / "prefix.argosmodel"
            with ZipFile(EN_DE) as src, ZipFile(path, "w") as dst:
                for name in src.namelist():
                    if name.endswith("/metadata.json"):
                        meta = json.loads(src.read(name))
                        meta["target_prefix"] = prefix
                        dst.writestr(name, json.dumps(meta))
                    elif name.endswith("/shared_vocabulary.json"):
                        for side in ("source", "target"):
                            dst.writestr(
                                name.replace("shared_vocabulary", side + "_vocabulary"),
                                src.read(name),
                            )
                    else:
                        with src.open(name) as original, dst.open(name, "w") as output:
                            shutil.copyfileobj(original, output)
            self.assertEqual(runtime.load(path), pair)
            model = runtime._models[pair]
            (chosen,) = model.engine.translate_batch(
                [source],
                target_prefix=[[prefix]],
                beam_size=4,
                length_penalty=0.2,
                replace_unknowns=True,
                return_end_token=True,
            )
            tokens = chosen.hypotheses[0]
            (scored,) = model.engine.score_batch(
                [source], [tokens[:-1]], max_input_length=0
            )
            self.assertEqual(scored.tokens, tokens)
            self.assertEqual(tokens[-1], model.eos)
            self.assertEqual(tokens[0], prefix)
            expected = math.exp(math.fsum(scored.log_probs[1:]) / (len(tokens) - 1))
            result = runtime.translate("The car is red.", *pair)
            self.assertEqual(
                result["text"], model.tokenizer.decode_pieces(tokens[1:-1]).strip()
            )
            self.assertAlmostEqual(result["score"], expected, delta=1e-6)


@unittest.skipUnless(find_spec("sentencepiece"), "Install SentencePiece")
class SentencePiece(unittest.TestCase):
    def test_sentencepiece_decodes_bytes_and_literal_underscores(self):
        import sentencepiece

        from pairglot._inference import _step
        from pairglot._model import Model
        from tests.support import Engine, members

        # An in-memory character tokenizer with byte fallback, no saved training artifacts.
        proto = io.BytesIO()
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter(["abc_abc"]),
            model_writer=proto,
            model_type="char",
            byte_fallback=True,
            hard_vocab_limit=False,
            vocab_size=300,
            num_threads=1,
            minloglevel=2,
        )
        tokenizer = sentencepiece.SentencePieceProcessor(model_proto=proto.getvalue())
        text = "abc_😀_雪"
        self.assertTrue(
            any(t.startswith("<0x") for t in tokenizer.encode(text, out_type=str))
        )
        with TemporaryDirectory() as work:
            directory = Path(work)
            files = members()
            (directory / "config.json").write_text(files["model/config.json"])
            (directory / "model.bin").write_bytes(files["model/model.bin"])
            model = Model(directory, Engine(work), tokenizer, [], "</s>", 1024, 256)
            self.assertEqual(_step(model, [text])[0], [text])
            pieces = ["▁Segítség", "▁kell", "."]
            self.assertEqual(tokenizer.decode_pieces(pieces), "▁Segítség▁kell.")
            model.engine.generate = lambda _: pieces
            self.assertEqual(_step(model, ["abc"])[0], ["Segítség kell."])
            self.assertEqual(model.engine.last_score[1], [pieces])
