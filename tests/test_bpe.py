"""BPE 0.2 archive loading, segmentation and reconstruction."""

import math
import sys
import unittest
import weakref
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pairglot import InvalidPackage, Runtime, TranslationError, UnsupportedPackage
from pairglot._bpe import BPETokenizer
from tests.support import ModelTest, members, write_package

RULES = "#version: 0.2\nH i\nHi l\nf e</w>\n"


class BPE(ModelTest):
    def bpe_archive(self, source="de", target="fr", rules=RULES, **meta):
        files = members(source, target, **meta)
        del files["sentencepiece.model"]
        files["bpe.model"] = rules
        return write_package(self.root / f"{source}_{target}.argosmodel", files)

    def use_moses_standins(self):
        moses = SimpleNamespace(
            MosesPunctNormalizer=Mock(),
            MosesTokenizer=Mock(),
            MosesDetokenizer=Mock(),
        )
        moses.MosesPunctNormalizer.return_value.normalize.side_effect = lambda s: s
        moses.MosesTokenizer.return_value.tokenize.side_effect = str.split
        moses.MosesDetokenizer.return_value.detokenize.side_effect = " ".join
        self.enterContext(patch.dict(sys.modules, sacremoses=moses))
        return moses

    def test_sentencepiece_takes_precedence_and_needs_no_sacremoses(self):
        files = members()
        files["bpe.model"] = RULES
        with patch.dict(sys.modules, sacremoses=None):
            pair = self.runtime.load(write_package(self.root / "both", files))
            self.assertEqual(self.runtime.translate("Hi", *pair)["text"], "Hi")
            with self.assertRaisesRegex(UnsupportedPackage, r"pairglot\[bpe\]"):
                self.runtime.load(self.bpe_archive())
            self.assertEqual(self.runtime.loaded_pairs(), (pair,))
            self.assertEqual(
                self.runtime.translate("Still here", *pair)["text"], "Still here"
            )

    def test_bad_rules_rejected_before_weights_or_engine(self):
        with patch("pairglot._model.shutil.copyfileobj", side_effect=AssertionError):
            for data in (
                b"",
                b"#version: 0.2\n",
                b"#version: 0.2\ninvalid\n",
                b"#version: 0.2\na b c",
                b"#version: 0.2\na \xff",
            ):
                with self.subTest(data=data), self.assertRaises(InvalidPackage):
                    self.runtime.load(self.bpe_archive(rules=data))
            with (
                patch("pairglot._model._MIB", 32),
                self.assertRaisesRegex(InvalidPackage, "oversized bpe.model"),
            ):
                self.runtime.load(self.bpe_archive(rules=RULES + "a b\n" * 512))
        self.assertEqual(self.runtime.loaded_pairs(), ())

    def test_rank_order_duplicates_overlaps_and_final_symbols(self):
        self.use_moses_standins()
        rules = (
            "#version: 0.2\r\nb c\r\na b\r\nb c\r\naa a\r\na a\r\na a</w>\r\nö n</w>"
        )
        pair = self.runtime.load(self.bpe_archive(rules=rules))
        model = self.runtime._models[pair]
        for text, pieces in (
            ("abcd", ["a@@", "bc@@", "d"]),
            ("abc", ["ab@@", "c"]),
            ("ab", ["a@@", "b"]),
            ("aaaa", ["aaa@@", "a"]),
            ("aaaaa", ["aa@@", "aa@@", "a"]),
            ("schön å 🙂", ["s@@", "c@@", "h@@", "ön", "å", "🙂"]),
        ):
            with self.subTest(text=text):
                result = self.runtime.translate(text, *pair)
                self.assertEqual(result["text"], text)
                self.assertEqual(model.engine.last_score[0][0], pieces)

    def test_direct_language_settings_scoring_limits_and_release(self):
        moses = self.use_moses_standins()
        moses.MosesPunctNormalizer.return_value.normalize.side_effect = str.lower
        path = self.bpe_archive("DE", "NL", target_prefix="<de>")
        with (
            patch.dict(sys.modules, sentencepiece=None),
            Runtime(threads=2, split=False, via_english=False) as runtime,
        ):
            pair = runtime.load(path, max_input_length=3)
            self.assertEqual(pair, ("de", "nl"))
            model = runtime._models[pair]
            tokenizer = weakref.ref(model.tokenizer)
            engine = model.engine
            self.assertNotIn("bpe.model", engine.files)
            self.assertEqual(engine.options["intra_threads"], 2)
            path.unlink()
            self.assertEqual(runtime.load(path), pair)
            with self.assertRaisesRegex(TranslationError, "3 input pieces"):
                runtime.translate("OK\nLanger", *pair)
            self.assertEqual(engine.translations, 0)
            engine.generate = lambda _: ["Hel@@", "p", "m@@", "ij"]
            result = runtime.translate("\tHÅ!  \r\n", *pair)
            self.assertEqual(result["route"], ["de", "nl"])
            self.assertEqual(result["text"], "\tHelp mij  \r\n")
            self.assertAlmostEqual(result["score"], math.exp(-1))
            self.assertEqual(
                engine.last_score,
                ([["h@@", "å@@", "!"]], [["<de>", "Hel@@", "p", "m@@", "ij"]], 1, 0),
            )
            moses.MosesPunctNormalizer.assert_called_once_with("de")
            moses.MosesTokenizer.assert_called_once_with("de")
            moses.MosesDetokenizer.assert_called_once_with("nl")
            moses.MosesTokenizer.return_value.tokenize.assert_called_with("hå!")
            moses.MosesDetokenizer.return_value.detokenize.assert_called_once_with(
                ["Help", "mij"]
            )
            self.assertTrue(runtime.unload(*pair))
            self.assertIsNone(tokenizer())
            self.assertFalse(engine.model_is_loaded)

    def test_markers_are_token_suffixes_only(self):
        self.use_moses_standins()
        pair = self.runtime.load(self.bpe_archive())
        model = self.runtime._models[pair]
        model.engine.generate = lambda _: ["a@b", "A@@B", "▁_@@", "one@@", "two@@"]
        self.assertEqual(
            self.runtime.translate("X", *pair)["text"], "a@b A@@B ▁_onetwo"
        )

    def test_mixed_tokenizer_pivots_and_direct_preference(self):
        self.use_moses_standins()
        bpe = self.runtime.load(self.bpe_archive("de", "en"))
        first = self.runtime._models[bpe]
        first.engine.generate = lambda _: ["Hel@@", "p", "me"]
        second = self.load("en", "fr")
        second.engine.generate = lambda _: ["▁Aidez", "-moi"]
        direct = self.runtime.load(self.bpe_archive())
        result = self.runtime.translate("Hilfe", "de", "fr")
        self.assertEqual(result["route"], ["de", "fr"])
        self.assertEqual(first.engine.translations, 0)
        self.runtime.unload(*direct)
        self.assertEqual(
            self.runtime.translate("Hilfe", "de", "fr")["text"], "Aidez-moi"
        )
        self.assertEqual(first.engine.last_score[0], [["Hil@@", "fe"]])
        self.assertEqual(second.tokenizer.encoded, ["Help me"])
        self.load("sv", "en").engine.generate = lambda _: ["▁Hi", "▁A"]
        last = self.runtime.load(self.bpe_archive("en", "de"))
        self.runtime.translate("Hej", "sv", "de")
        self.assertEqual(
            self.runtime._models[last].engine.last_score[0], [["H@@", "i", "A"]]
        )


@unittest.skipUnless(find_spec("sacremoses"), "Install pairglot[bpe]")
class Sacremoses(unittest.TestCase):
    def test_normalization_escaping_and_target_punctuation(self):
        for source, target, text, expected in (
            ("de", "fr", "„Hilfe!“", '"Hilfe !"'),
            ("de", "nl", "„Hilfe!“", '"Hilfe!"'),
            ("sv", "en", "Hjälp & vatten…", "Hjälp & vatten..."),
            ("en", "sv", "Help — now!", "Help - now!"),
        ):
            with self.subTest(source=source, target=target):
                tokenizer = BPETokenizer(RULES.encode(), source, target)
                pieces = tokenizer.encode(text, out_type=str)
                self.assertEqual(tokenizer.decode_pieces(pieces), expected)
                if source == "de":
                    quote = ["&@@", "q@@", "u@@", "o@@", "t@@", ";"]
                    self.assertEqual(pieces, [*quote, "Hil@@", "fe", "!", *quote])
