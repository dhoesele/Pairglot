"""Splitter ownership, line handling and optional checks with the real pipeline."""

import json
import sys
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from unittest.mock import patch

from pairglot import RouteUnavailable, Runtime, TranslationError
from pairglot.__main__ import _reply
from pairglot._inference import _parts, load_splitter
from tests.support import ModelTest, Splitter


class Splitting(ModelTest):
    def test_validate_before_loading_and_share_across_directions(self):
        r = self.runtime
        self.load()
        self.load("ar", "en")
        for text, src, dst in (
            ("", "en", "de"),
            (" \r\n", "en", "de"),
            ("hi", "en", "en"),
        ):
            self.assertIsNone(r.translate(text, src, dst)["score"])
        with self.assertRaises(ValueError):
            r.translate("\udfff", "en", "de")
        with self.assertRaises(ValueError):
            r.translate("hi", "?", "de")
        with self.assertRaises(RouteUnavailable):
            r.translate("hi", "de", "en")
        self.spacy.load.assert_not_called()

        r.translate("Hello.", "en", "de")
        r.translate("أهلاً", "ar", "en")
        r.translate("صباح الخير", "ar", "de")
        self.spacy.load.assert_called_once_with("xx_sent_ud_sm", exclude=["parser"])
        self.assertEqual(r._nlp.pipe_names, ["senter", "sentencizer"])
        self.assertEqual(r._nlp.lines, ["Hello.", "أهلاً", "صباح الخير"])

    def test_simultaneous_first_requests_use_one_pipeline(self):
        self.load()
        self.load("es", "en")
        start = threading.Barrier(3)

        def translate(text, src, dst):
            start.wait(5)
            return self.runtime.translate(text, src, dst)["text"]

        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(translate, "Hello", "en", "de")
            b = pool.submit(translate, "Hola", "es", "en")
            start.wait(5)
            self.assertEqual(
                [a.result(timeout=5), b.result(timeout=5)], ["Hello", "Hola"]
            )
        self.spacy.load.assert_called_once()
        self.assertCountEqual(self.runtime._nlp.lines, ["Hello", "Hola"])

    def test_release_on_last_unload_reload_and_independent_close(self):
        r = self.runtime
        self.load()
        self.load("es", "en")
        r.translate("Hello", "en", "de")
        first = weakref.ref(r._nlp)
        with Runtime() as other:
            pair = other.load(self.archive())
            other.translate("Hello", *pair)
            second = weakref.ref(other._nlp)
            self.assertIsNot(first(), second())
        self.assertIsNone(second())
        self.assertTrue(r.unload("en", "de"))
        self.assertIsNotNone(first())
        r.translate("Hola", "es", "en")
        self.assertIs(r._nlp, first())
        self.assertTrue(r.unload("es", "en"))
        self.assertIsNone(first())
        self.load()
        self.assertIsNone(r._nlp)
        r.translate("Again", "en", "de")
        self.assertEqual(self.spacy.load.call_count, 3)

    def test_failed_unload_keeps_splitter_but_failed_close_releases_it(self):
        engine = self.load().engine
        r = self.runtime
        r.translate("Hello", "en", "de")
        ref = weakref.ref(r._nlp)
        with patch.object(engine, "unload_model", side_effect=RuntimeError("busy")):
            with self.assertRaises(RuntimeError):
                r.unload("en", "de")
            self.assertIsNotNone(ref())
            with self.assertRaises(ExceptionGroup):
                r.close()
            self.assertIsNone(ref())
        r.close()

    def test_original_lines_character_offsets_and_whitespace_only_spans(self):
        model = self.load()
        model.engine.generate = lambda words: [f"[{words[0]}]"]
        line = " \t🙂 Cafe\u0301\u2003\t雪  "
        self.boundaries[line] = (0, 2, line.index("雪"))
        breaks = "\r\n\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
        text = f"\t\r\n{line}{breaks}\u3000\n   fin\t\r\n"
        result = self.runtime.translate(text, "en", "de")
        expected = (
            f"\t\r\n \t[🙂 Cafe\u0301]\u2003\t[雪]  {breaks}\u3000\n   [fin]\t\r\n"
        )
        self.assertEqual(result["text"], expected)
        self.assertEqual(model.tokenizer.encoded, ["🙂 Cafe\u0301", "雪", "fin"])
        nlp = self.runtime._nlp
        self.assertEqual(nlp.lines, [line, "   fin\t"])
        self.assertEqual(nlp.zones, 2)
        self.assertFalse(nlp.in_zone)

    def test_skip_only_boundaries_inside_hyphenated_words(self):
        model = self.load()
        for word in ("Karl-Renner-Straße", "Åsa‐Lind", "Cafe\u0301‑Rue", "Київ-12"):
            line = f"  {word}?  - Ja. "
            starts = [0]
            for i, char in enumerate(word, start=2):
                if char in "-‐‑":
                    starts.extend((i, i + 1))
            starts.append(line.index("- Ja."))
            self.boundaries[line] = starts
            with self.subTest(word=word):
                result = self.runtime.translate(line, "en", "de")
                self.assertEqual(result["text"], line)
                self.assertEqual(model.tokenizer.encoded[-2:], [word + "?", "- Ja."])
        for left, right in (
            ("First. ", "-Next"),
            ("First-", " Next"),
            ("First.", "-Next"),
            ("First", "—Next"),
            ("First", "–Next"),
            ("First", "--Next"),
        ):
            line = left + right
            self.boundaries[line] = (0, len(left))
            self.assertEqual(_parts(line, self.runtime._nlp), [left, right])

    def test_presegmented_needs_no_spacy(self):
        with patch.dict(sys.modules, spacy=None), Runtime(split=False) as r:
            pair = r.load(self.archive())
            text = "  Two. Sentences! \r\n\t\u2029  一。二！\t"
            self.assertEqual(r.translate(text, *pair)["text"], text)
            self.assertEqual(
                r._models[pair].tokenizer.encoded, ["Two. Sentences!", "一。二！"]
            )
            self.assertIsNone(r._nlp)

    def test_worker_missing_model_is_recoverable_without_fallback(self):
        model = self.load()
        request = json.dumps(
            {"op": "translate", "text": "Hello.", "source": "en", "target": "de"}
        ).encode()
        with patch.object(self.spacy, "load", side_effect=OSError("private path")):
            reply, close = _reply(self.runtime, request)
        self.assertFalse(close)
        self.assertEqual(reply["error"]["code"], "TranslationError")
        self.assertIn("xx_sent_ud_sm", reply["error"]["message"])
        self.assertNotIn("private path", reply["error"]["message"])
        self.assertEqual(model.engine.translations, 0)
        self.assertIsNone(self.runtime._nlp)
        self.assertEqual(_reply(self.runtime, request)[0]["result"]["text"], "Hello.")

    def test_missing_senter_or_empty_result_cannot_fall_back_to_rules(self):
        model = self.load()
        broken = Splitter({})
        broken.pipe_names.clear()
        with (
            patch.object(self.spacy, "load", return_value=broken),
            self.assertRaisesRegex(TranslationError, "xx_sent_ud_sm"),
        ):
            self.runtime.translate("One. Two.", "en", "de")
        self.assertIsNone(self.runtime._nlp)
        self.boundaries["Two."] = ()
        with self.assertRaisesRegex(TranslationError, "xx_sent_ud_sm"):
            self.runtime.translate("One.\nTwo.", "en", "de")
        self.assertEqual(model.engine.translations, 0)

    def test_split_failure_exits_zone_and_recovers_before_inference(self):
        model = self.load()
        with (
            patch.object(Splitter, "__call__", side_effect=ValueError("private text")),
            self.assertRaises(TranslationError) as error,
        ):
            self.runtime.translate("private text", "en", "de")
        self.assertNotIn("private text", str(error.exception))
        self.assertFalse(self.runtime._nlp.in_zone)
        self.assertEqual(model.tokenizer.encoded, [])
        self.assertEqual(self.runtime.translate("OK", "en", "de")["text"], "OK")
        self.assertEqual(self.spacy.load.call_count, 1)


@unittest.skipUnless(
    find_spec("spacy") and find_spec("xx_sent_ud_sm"), "Install spaCy and xx_sent_ud_sm"
)
class Multilingual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp = load_splitter()
        cls.addClassCleanup(delattr, cls, "nlp")

    def test_trained_boundaries(self):
        self.assertEqual(self.nlp.pipe_names, ["senter", "sentencizer"])
        for pieces in (
            ["Meinen Sie die Dr. Karl-Renner-Straße?"],
            ["Meinen Sie die Dr. Karl-Renner-Straße? ", "Wo genau?"],
            ["Ich wohne z. B. in Wien. ", "Wo wohnst du?"],
            ["¿Dónde está el tren? ", "¡Aquí está!"],
            ["Привет, мир! ", "Как дела?"],
            ["أهلا بك! ", "كيف حالك؟ ", "أنا بخير."],
            ["你好。世界！再见。"],
            ["Uno. Dos."],
            ["  ", "First sentence.  ", "Second!    "],
        ):
            with self.subTest(pieces=pieces):
                self.assertEqual(_parts("".join(pieces), self.nlp), pieces)

    def test_transient_vocabulary_is_cleared_between_lines(self):
        vocab = self.nlp.vocab
        # len(vocab) includes transient lexemes even after their removal.
        original = {lex.orth for lex in vocab}
        strings = len(vocab.strings)
        for i in range(32):
            words = [f"pairglotword{i:04x}{j:04x}" for j in range(64)]
            line = " ".join(words)
            self.assertEqual("".join(_parts(line, self.nlp)), line)
            self.assertNotIn(words[-1], vocab)
            self.assertNotIn(words[-1], vocab.strings)
        self.assertEqual({lex.orth for lex in vocab}, original)
        self.assertEqual(len(vocab.strings), strings)
