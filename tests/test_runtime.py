import math
import shutil
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from pairglot import (
    InvalidPackage,
    ModelConflict,
    RouteUnavailable,
    Runtime,
    RuntimeClosed,
    TranslationError,
)
from pairglot.runtime import load_model
from tests.support import Engine, ModelTest, Tokenizer


class Lifecycle(ModelTest):
    def test_one_construction_per_residency(self):
        r = self.runtime
        path = self.archive()
        pair = "en", "de"
        with (
            patch("pairglot.runtime.load_model", wraps=load_model) as loader,
            patch.object(self.native, "Translator", wraps=Engine) as engines,
            patch.object(
                self.spm, "SentencePieceProcessor", wraps=Tokenizer
            ) as tokenizers,
        ):
            self.assertEqual(r.loaded_pairs(), ())
            self.assertEqual(r.load(path), pair)
            model = r._models[pair]
            refs = [
                weakref.ref(item) for item in (model, model.engine, model.tokenizer)
            ]
            self.assertFalse(model.engine.directory.exists())
            self.assertEqual(
                model.engine.options,
                {"device": "cpu", "inter_threads": 1, "intra_threads": 1},
            )
            self.assertTrue(r.is_loaded(*pair))
            snapshot = r.loaded_pairs()
            path.unlink()
            first = r.translate("Hello", *pair)
            with patch("pairglot._model.ZipFile", side_effect=AssertionError):
                self.assertEqual(r.load(path), pair)
                for i in range(1000):
                    text = f"The car is red ax{i:08x}."
                    result = r.translate(text, *pair)
                    self.assertEqual(result["text"], text)
                    self.assertEqual(result["route"], list(pair))
                    self.assertEqual(result["step_scores"], [result["score"]])
            self.assertEqual(
                [x.call_count for x in (loader, engines, tokenizers)], [1, 1, 1]
            )
            self.assertEqual(model.engine.translations, 1001)
            self.assertEqual(model.engine.scores, 1001)
            del model
            self.assertIs(r.unload(*pair), True)
            self.assertTrue(all(ref() is None for ref in refs))
            self.assertEqual(snapshot, (pair,))
            self.assertIs(r.unload(*pair), False)
            self.assertFalse(r.is_loaded(*pair))
            with self.assertRaises(RouteUnavailable):
                r.translate("Hello", *pair)
            self.archive()
            self.assertEqual(r.load(path), pair)
            self.assertEqual(
                [x.call_count for x in (loader, engines, tokenizers)], [2, 2, 2]
            )
            self.assertEqual(first, r.translate("Hello", *pair))

    def test_conflict_file_changes_and_retry(self):
        path = self.archive()
        r = self.runtime
        pair = r.load(path)
        other = shutil.copyfile(path, self.root / "other.argosmodel")
        with (
            patch.object(self.native, "Translator", side_effect=AssertionError),
            self.assertRaises(ModelConflict),
        ):
            r.load(other)
        path.write_bytes(b"broken")
        self.assertEqual(r.load(path), pair)
        self.assertEqual(r.translate("still works", *pair)["text"], "still works")
        r.unload(*pair)
        self.assertEqual(path.read_bytes(), b"broken")
        with self.assertRaises(InvalidPackage):
            r.load(path)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            r.load(path)
        self.assertFalse(r.is_loaded(*pair))
        self.assertEqual(r.load(other), pair)

    def test_existing_file_aliases_reuse_the_resident(self):
        path = self.archive()
        pair = self.runtime.load(path)
        subdir = self.root / "subdir"
        subdir.mkdir()
        hard = self.root / "hard"
        hard.hardlink_to(path)
        with patch("pairglot._model.ZipFile", side_effect=AssertionError):
            for alias in (hard, subdir / ".." / path.name):
                self.assertEqual(self.runtime.load(alias), pair)
        path.unlink()
        self.assertEqual(self.runtime.load(path), pair)
        self.assertEqual(self.runtime.load(self.archive("es", "en")), ("es", "en"))

    def test_symlink_reuses_the_resident(self):
        path = self.archive()
        link = self.root / "link"
        try:
            link.symlink_to(path)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        pair = self.runtime.load(link)
        self.assertEqual(self.runtime.load(path), pair)
        other = self.archive("es", "en")
        link.unlink()
        link.symlink_to(other)
        self.assertEqual(self.runtime.load(link), pair)
        self.assertEqual(self.runtime.load(other), ("es", "en"))

    def test_close_on_exception_and_closed_state(self):
        r = self.runtime
        with self.assertRaisesRegex(RuntimeError, "caller"), r:
            engine = self.load().engine
            raise RuntimeError("caller")
        r.close()
        self.assertEqual(engine.unloads, 1)
        self.assertFalse(engine.model_is_loaded)
        self.assertEqual(r.loaded_pairs(), ())
        with self.assertRaises(RuntimeClosed):
            r.load(self.root / "missing")
        with self.assertRaises(RuntimeClosed):
            r.translate("", "en", "en")
        with self.assertRaises(RuntimeClosed), r:
            pass

    def test_close_attempts_all_and_retries_only_retained_models(self):
        r = self.runtime
        first = self.load().engine
        second = self.load("es", "en").engine
        third = self.load("en", "it").engine
        with (
            patch.object(first, "unload_model", side_effect=RuntimeError("busy")),
            patch.object(third, "unload_model", side_effect=RuntimeError("busy")),
            self.assertRaises(ExceptionGroup) as raised,
        ):
            r.close()
        self.assertEqual(len(raised.exception.exceptions), 2)
        self.assertEqual(second.unloads, 1)
        self.assertEqual(r.loaded_pairs(), (("en", "de"), ("en", "it")))
        with self.assertRaises(RuntimeClosed):
            r.translate("Hi", "en", "it")
        r.close()
        self.assertEqual([e.unloads for e in (first, second, third)], [1, 1, 1])

    def test_waits_for_active_and_queued_then_retries_skipped_unload(self):
        engine = self.load().engine
        engine.num_active_batches = 1
        engine.skips = 1
        states = iter([(0, 1), (0, 0), (0, 0)])

        def finish(_):
            engine.num_active_batches, engine.num_queued_batches = next(states)

        with patch("pairglot._model.time.sleep", side_effect=finish) as sleep:
            self.assertTrue(self.runtime.unload("en", "de"))
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(engine.unloads, 2)
        self.assertFalse(engine.model_is_loaded)

    def test_timeout_keeps_model_for_retry(self):
        for busy in (True, False):
            with self.subTest(busy=busy):
                model = self.load()
                engine = model.engine
                engine.num_active_batches = int(busy)
                engine.skips = 5
                with (
                    patch("pairglot._model.time.monotonic", side_effect=[10, 11.1]),
                    self.assertRaises(TimeoutError),
                ):
                    self.runtime.unload("en", "de")
                self.assertIs(model.engine, engine)
                self.assertIsNotNone(model.tokenizer)
                self.assertTrue(self.runtime.is_loaded("en", "de"))
                self.assertTrue(engine.model_is_loaded)
                engine.num_active_batches = engine.skips = 0
                self.assertTrue(self.runtime.unload("en", "de"))

    def test_options_and_invalid_requests(self):
        for value in (0, -2, False, 2.5, "1"):
            with self.assertRaises(ValueError):
                Runtime(threads=value)
            for name in ("max_input_length", "max_decoding_length"):
                with self.assertRaises(ValueError):
                    self.runtime.load("missing", **{name: value})
        for name in ("split", "via_english"):
            with self.assertRaises(ValueError):
                Runtime(**{name: 1})
        for bad in (None, {}, "", "x", "en ", "../en", "en-"):
            with self.assertRaises(ValueError):
                self.runtime.translate("hello", bad, "de")
        for text in (1, b"bytes", None, "\udfff"):
            with self.assertRaises(ValueError):
                self.runtime.translate(text, "en", "en")
        with Runtime(threads=3) as runtime:
            pair = runtime.load(self.archive("pt-BR", "zh_Hant"))
            self.assertEqual(pair, ("pt-br", "zh_hant"))
            self.assertEqual(runtime._models[pair].engine.options["intra_threads"], 3)

    def test_resource_limits_apply_before_loading_or_reusing_a_model(self):
        with self.assertRaisesRegex(ValueError, "threads.*256"):
            Runtime(threads=257)
        with Runtime(threads=256) as runtime:
            path = self.archive()
            pair = runtime.load(
                path, max_input_length=100_000, max_decoding_length=10_000
            )
            model = runtime._models[pair]
            self.assertEqual(model.engine.options["intra_threads"], 256)
            self.assertEqual(
                (model.max_input_length, model.max_decoding_length), (100_000, 10_000)
            )
            for name, value in (
                ("max_input_length", 100_001),
                ("max_decoding_length", 10_001),
            ):
                for candidate in (path, self.root / "missing"):
                    with self.assertRaisesRegex(ValueError, name):
                        runtime.load(candidate, **{name: value})
            self.assertIs(runtime._models[pair], model)

    def test_simultaneous_loads_construct_one_engine(self):
        path = self.archive()
        start = threading.Barrier(3)

        def load():
            start.wait(5)
            return self.runtime.load(path)

        with (
            patch.object(self.native, "Translator", wraps=Engine) as engines,
            ThreadPoolExecutor(2) as pool,
        ):
            futures = [pool.submit(load) for _ in range(2)]
            start.wait(5)
            self.assertEqual([f.result(timeout=5) for f in futures], [("en", "de")] * 2)
            self.assertEqual(engines.call_count, 1)


class Routes(ModelTest):
    def test_language_codes_are_case_insensitive_everywhere(self):
        r = self.runtime
        first = self.archive("EN", "De").rename(self.root / "first")
        self.assertEqual(r.load(first), ("en", "de"))
        with self.assertRaises(ModelConflict):
            r.load(self.archive("en", "de"))
        self.assertTrue(r.is_loaded("En", "DE"))
        self.assertEqual(r.translate("Hi", "EN", "de")["route"], ["en", "de"])
        self.assertEqual(r.translate("Hi", "EN", "en")["route"], ["en"])
        r.load(self.archive("ES", "eN"))
        self.assertEqual(r.translate("Hola", "Es", "DE")["route"], ["es", "en", "de"])
        self.assertTrue(r.unload("en", "DE"))
        self.assertEqual(r.loaded_pairs(), (("es", "en"),))

    def test_direct_preferred_then_pivot_then_missing(self):
        r = self.runtime
        first = self.load("es", "en")
        second = self.load("en", "de")
        direct = self.load("es", "de")
        direct.engine.generate = lambda _: ["direct"]
        first.engine.generate = lambda _: ["English. Still one segment!"]
        second.engine.generate = lambda _: ["Deutsch"]
        self.assertEqual(r.translate("Hola.", "es", "de")["text"], "direct")
        self.assertEqual(first.engine.translations, 0)
        with (
            patch.object(
                direct.engine, "score_batch", side_effect=RuntimeError("bad score")
            ),
            self.assertRaises(TranslationError),
        ):
            r.translate("Hola.", "es", "de")
        self.assertEqual(first.engine.translations, 0)
        r.unload("es", "de")
        self.assertFalse(r.is_loaded("es", "de"))
        self.boundaries["  Hola.\t Adiós!  "] = (0, 9)
        result = r.translate("  Hola.\t Adiós!  ", "es", "de")
        self.assertEqual(result["route"], ["es", "en", "de"])
        self.assertEqual(result["text"], "  Deutsch\t Deutsch  ")
        self.assertEqual(first.tokenizer.encoded, ["Hola.", "Adiós!"])
        self.assertEqual(second.tokenizer.encoded, ["English. Still one segment!"] * 2)
        self.assertEqual(r._nlp.lines, ["Hola.", "Hola.", "  Hola.\t Adiós!  "])
        self.assertTrue(r.unload("en", "de"))
        with self.assertRaises(RouteUnavailable):
            r.translate("Hola", "es", "de")
        self.assertEqual(first.engine.translations, 2)
        self.assertEqual(r.translate("Hola", "es", "en")["route"], ["es", "en"])
        self.load("en", "de")
        self.assertEqual(r.translate("Hola", "es", "de")["route"], ["es", "en", "de"])
        self.assertIs(r._models["es", "en"], first)

    def test_no_reverse_nonenglish_or_three_steps(self):
        for pair in (("es", "en"), ("en", "fr"), ("fr", "de"), ("es", "fr")):
            self.load(*pair)
        for pair in (("en", "es"), ("de", "es"), ("es", "de"), ("en", "de")):
            with self.assertRaises(RouteUnavailable):
                self.runtime.translate("X", *pair)
        self.assertTrue(
            all(m.engine.translations == 0 for m in self.runtime._models.values())
        )

    def test_direct_only(self):
        with Runtime(via_english=False) as r:
            r.load(self.archive("es", "en"))
            r.load(self.archive())
            with self.assertRaises(RouteUnavailable):
                r.translate("Hola", "es", "de")

    def test_pivot_scoring_blocks_unload_of_first_direction(self):
        r = self.runtime
        first = self.load("es", "en").engine
        second = self.load("en", "de").engine
        scoring, release, started = (threading.Event() for _ in range(3))
        original = second.score_batch

        def wait_for_release(*args, **kwargs):
            scoring.set()
            if not release.wait(5):
                raise RuntimeError("Timed out waiting for test")
            return original(*args, **kwargs)

        def unload():
            started.set()
            return r.unload("es", "en")

        with (
            patch.object(second, "score_batch", wait_for_release),
            ThreadPoolExecutor(2) as pool,
        ):
            translation = pool.submit(r.translate, "Hola", "es", "de")
            try:
                self.assertTrue(scoring.wait(5))
                unloading = pool.submit(unload)
                self.assertTrue(started.wait(5))
                with self.assertRaises(TimeoutError):
                    unloading.result(timeout=0.05)
                self.assertTrue(first.model_is_loaded)
            finally:
                release.set()
            self.assertAlmostEqual(translation.result(timeout=5)["score"], math.exp(-1))
            self.assertTrue(unloading.result(timeout=5))
        self.assertFalse(first.model_is_loaded)
        self.assertTrue(second.model_is_loaded)

    def test_waiting_request_resolves_route_after_unload(self):
        self.load("es", "en")
        self.load("en", "de")
        direct = self.load("es", "de").engine
        entered, release, started = (threading.Event() for _ in range(3))
        original = direct.unload_model

        def hold(**options):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Timed out waiting for test")
            return original(**options)

        def translate():
            started.set()
            return self.runtime.translate("Hola.", "es", "de")

        with patch.object(direct, "unload_model", hold), ThreadPoolExecutor(2) as pool:
            unloading = pool.submit(self.runtime.unload, "es", "de")
            try:
                self.assertTrue(entered.wait(5))
                translation = pool.submit(translate)
                self.assertTrue(started.wait(5))
                with self.assertRaises(TimeoutError):
                    translation.result(timeout=0.05)
            finally:
                release.set()
            self.assertTrue(unloading.result(timeout=5))
            self.assertEqual(translation.result(timeout=5)["route"], ["es", "en", "de"])
        self.assertEqual(direct.translations, 0)
