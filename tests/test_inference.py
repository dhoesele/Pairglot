import math
from types import SimpleNamespace
from unittest.mock import patch

from pairglot import Runtime, TranslationError
from tests.support import ModelTest


class Text(ModelTest):
    def test_no_inference_no_route_needed(self):
        for text, src, dst in (
            ("", "en", "de"),
            (" \t\n\r\n\u3000", "es", "de"),
            ("Olá!", "pt", "pt"),
        ):
            self.assertEqual(
                self.runtime.translate(text, src, dst),
                {"text": text, "score": None, "step_scores": [], "route": [src]},
            )
        engine = self.load().engine
        self.runtime.translate("\n", "en", "de")
        self.assertEqual(engine.translations, 0)

    def test_unicode_spacing_line_endings_and_punctuation(self):
        model = self.load()
        model.engine.generate = lambda words: [f"[{words[0]}]"]
        first = " \tHéllo_world!  3.14?\t“Qué?” ok."
        self.boundaries[first] = (0, first.index("3.14"), first.index("“"))
        self.boundaries["你好。猫！　犬？"] = (0, 3, 6)
        text = first + "\r\n \r\n\n你好。猫！　犬？\r  Tschüss. \t"
        result = self.runtime.translate(text, "en", "de")
        self.assertEqual(
            result["text"],
            " \t[Héllo_world!]  [3.14?]\t[“Qué?” ok.]\r\n \r\n\n[你好。][猫！]　[犬？]\r  [Tschüss.] \t",
        )
        self.assertEqual(
            model.tokenizer.encoded,
            [
                "Héllo_world!",
                "3.14?",
                "“Qué?” ok.",
                "你好。",
                "猫！",
                "犬？",
                "Tschüss.",
            ],
        )

    def test_sentencepiece_boundaries_are_cleaned_after_decoding_each_step(self):
        first = self.load("de", "en")
        second = self.load("en", "hu")
        first.engine.generate = lambda _: ["▁I", "▁need", "▁help_now", "."]
        second.engine.generate = lambda _: ["▁Segítség", "▁kell", "."]
        text = " \tIch brauche Hilfe.  \r\n"
        result = self.runtime.translate(text, "de", "hu")
        self.assertEqual(second.tokenizer.encoded, ["I need help_now."])
        self.assertEqual(result["text"], " \tSegítség kell.  \r\n")
        self.assertEqual(
            first.engine.last_score[1], [["▁I", "▁need", "▁help_now", "."]]
        )
        self.assertEqual(second.engine.last_score[1], [["▁Segítség", "▁kell", "."]])
        self.assertEqual(second.tokenizer.decoded, second.engine.last_score[1])
        self.assertEqual(result["step_scores"], [math.exp(-1)] * 2)

    def test_residual_boundaries_preserve_internal_spacing_and_validate_empty(self):
        model = self.load("de", "hu")
        with patch.object(
            model.tokenizer, "decode_pieces", side_effect=["▁A_▁▁B\tC▁", "▁▁"]
        ):
            self.assertEqual(
                self.runtime.translate("X", "de", "hu")["text"], "A_  B\tC"
            )
            with self.assertRaisesRegex(TranslationError, "empty segment"):
                self.runtime.translate("X", "de", "hu")

    def test_presegmented(self):
        with Runtime(split=False) as r:
            pair = r.load(self.archive())
            text = '  Dr. J. is here! "Hi."  \r\n\r\n 一。二！三？\r\n'
            self.assertEqual(r.translate(text, *pair)["text"], text)
            self.assertEqual(
                r._models[pair].tokenizer.encoded,
                ['Dr. J. is here! "Hi."', "一。二！三？"],
            )

    def test_unicode_line_and_paragraph_separators(self):
        model = self.load()
        text = "one\u2028two\u2029three\x85four"
        self.assertEqual(self.runtime.translate(text, "en", "de")["text"], text)
        self.assertEqual(model.tokenizer.encoded, ["one", "two", "three", "four"])

    def test_preflight_all_source_lengths_per_step(self):
        model = self.load(max_input_length=3)
        with patch.object(
            model.tokenizer, "encode", side_effect=lambda text, **_: list(text)
        ):
            with self.assertRaisesRegex(TranslationError, "3 input pieces"):
                self.runtime.translate("OK.\nlong", "en", "de")
            self.assertEqual(model.engine.translations, 0)
            self.assertEqual(self.runtime.translate("abc", "en", "de")["text"], "abc")
            first = self.load("es", "en")
            first.engine.generate = lambda src: ["too long"]
            with self.assertRaisesRegex(TranslationError, "3 input pieces"):
                self.runtime.translate("X", "es", "de")
            self.assertEqual(model.engine.translations, 1)
            self.assertEqual(first.engine.scores, 1)
        with (
            patch.object(model.tokenizer, "encode", return_value=[]),
            self.assertRaises(TranslationError),
        ):
            self.runtime.translate("X", "en", "de")

    def test_configured_decoding_limit(self):
        model = self.load(max_decoding_length=2)
        model.engine.generate = lambda src: ["a", "b"]
        with self.assertRaisesRegex(TranslationError, "Incomplete"):
            self.runtime.translate("X", "en", "de")
        self.assertEqual(model.engine.last_options["max_decoding_length"], 2)
        self.assertEqual(model.engine.scores, 0)
        model.engine.generate = lambda src: ["a"]
        self.assertEqual(self.runtime.translate("X", "en", "de")["text"], "a")

    def test_decode_errors_do_not_leak_text_or_evict(self):
        model = self.load()
        private = "private request"
        for failure in (RuntimeError(private), UnicodeError(private), None):
            with patch.object(
                model.tokenizer, "decode_pieces", return_value="", side_effect=failure
            ):
                with self.assertRaises(TranslationError) as error:
                    self.runtime.translate(private, "en", "de")
                self.assertNotIn(private, str(error.exception))
        for invalid in (b"bytes", None, "\udfff"):
            with (
                patch.object(model.tokenizer, "decode_pieces", return_value=invalid),
                self.assertRaises(TranslationError),
            ):
                self.runtime.translate(private, "en", "de")
        self.assertEqual(self.runtime.translate("works", "en", "de")["text"], "works")


class Scores(ModelTest):
    def test_low_score_returns_the_unmodified_translation_once(self):
        model = self.load()
        model.engine.generate = lambda src: ["wrong", "_answer"]
        scored = SimpleNamespace(
            tokens=["wrong", "_answer", "</s>"], log_probs=[math.log(0.01)] * 3
        )
        with patch.object(model.engine, "score_batch", return_value=[scored]) as score:
            result = self.runtime.translate("Hello", "en", "de")
        self.assertEqual(set(result), {"text", "score", "route", "step_scores"})
        self.assertEqual(result["text"], "wrong_answer")
        self.assertAlmostEqual(result["score"], 0.01)
        self.assertEqual(result["step_scores"], [result["score"]])
        self.assertEqual(model.engine.translations, 1)
        score.assert_called_once()

    def test_geometric_token_weighting_eos_and_pivot_order(self):
        self.boundaries["Uno. Dos."] = (0, 5)
        first = self.load("es", "en")
        second = self.load()
        first.engine.generate = lambda source: (
            ["One."] if source == ["Uno."] else ["T", "wo", "."]
        )
        second.engine.generate = lambda source: ["Z."]
        steps = [
            [SimpleNamespace(tokens=["One.", "</s>"], log_probs=[math.log(0.25), 0.0])],
            [
                SimpleNamespace(
                    tokens=["T", "wo", ".", "</s>"], log_probs=[math.log(0.81)] * 4
                )
            ],
        ]
        with patch.object(first.engine, "score_batch", side_effect=steps):
            result = self.runtime.translate("Uno. Dos.", "es", "de")
        self.assertAlmostEqual(result["step_scores"][0], (0.25 * 0.81**4) ** (1 / 6))
        self.assertAlmostEqual(result["step_scores"][1], math.exp(-1))
        self.assertEqual(result["score"], min(result["step_scores"]))
        self.assertEqual(result["text"], "Z. Z.")

    def test_prefix_passed_once_excluded_from_display_and_scores(self):
        pair = self.runtime.load(self.archive(target_prefix="<de>"))
        model = self.runtime._models[pair]
        result = self.runtime.translate("Hi", *pair)
        self.assertEqual(result["text"], "Hi")
        self.assertEqual(model.tokenizer.decoded, [["Hi"]])
        self.assertEqual(model.engine.last_score, ([["Hi"]], [["<de>", "Hi"]], 1, 0))
        self.assertEqual(
            model.engine.last_options,
            {
                "target_prefix": [["<de>"]],
                "beam_size": 4,
                "length_penalty": 0.2,
                "num_hypotheses": 1,
                "replace_unknowns": True,
                "return_end_token": True,
                "max_input_length": 0,
                "max_decoding_length": 256,
            },
        )

    def test_malformed_hypotheses(self):
        pair = self.runtime.load(self.archive(target_prefix="<de>"))
        engine = self.runtime._models[pair].engine
        for tokens in ([], ["<de>", "A"], ["A", "</s>"], ["<de>", "A", "</s>", "</s>"]):
            result = SimpleNamespace(hypotheses=[tokens])
            with (
                self.subTest(tokens=tokens),
                patch.object(engine, "translate_batch", return_value=[result]),
                self.assertRaises(TranslationError),
            ):
                self.runtime.translate("A", *pair)
        self.assertEqual(engine.scores, 0)

    def test_bad_log_probabilities_counts_and_alignment(self):
        model = self.load()
        for probs in (
            [],
            [-1],
            [-1, -2, -3],
            [-1, math.nan],
            [math.inf, 0],
            [-math.inf, 0],
            [0.01, -1.0],
            ["invalid", 0],
            [False, 0],
            [-1e308, -1e308],
        ):
            scored = SimpleNamespace(tokens=["A", "</s>"], log_probs=probs)
            with (
                self.subTest(probs=probs),
                patch.object(model.engine, "score_batch", return_value=[scored]),
                self.assertRaises(TranslationError),
            ):
                self.runtime.translate("A", "en", "de")
        for tokens in (["B", "</s>"], ["A", "A"], ["A"], ["A", "</s>", "</s>"]):
            scored = SimpleNamespace(tokens=tokens, log_probs=[-1] * len(tokens))
            with (
                patch.object(model.engine, "score_batch", return_value=[scored]),
                self.assertRaisesRegex(TranslationError, "Scored tokens"),
            ):
                self.runtime.translate("A", "en", "de")
        self.assertTrue(self.runtime.is_loaded("en", "de"))
