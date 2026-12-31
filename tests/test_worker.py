import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pairglot import RuntimeClosed, _cpu, pin_cores
from pairglot.__main__ import _reply, _serve, main
from pairglot._validation import read_json
from tests.support import ModelTest


class Cores(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}))
        self.system = SimpleNamespace(platform="linux", modules={})
        self.enterContext(patch.object(_cpu, "sys", self.system))
        self.tasks = self.enterContext(patch.object(Path, "iterdir", return_value=[1]))
        self.get = self.enterContext(patch.object(os, "sched_getaffinity", create=True))
        self.set = self.enterContext(patch.object(os, "sched_setaffinity", create=True))

        def topology(path):
            number = int(path.parent.parent.name[3:])
            return {1: "1,9", 9: "1,9", 11: "3,11"}[number]

        self.enterContext(patch.object(Path, "read_text", topology))

    def test_selects_distinct_allowed_cores_and_resets_openmp(self):
        os.environ.update(
            OMP_PLACES="cores",
            OMP_PROC_BIND="true",
            GOMP_CPU_AFFINITY="2",
            KMP_AFFINITY="compact",
        )
        self.get.side_effect = [{1, 9, 11}, {1, 11}]
        self.assertEqual(pin_cores(2), frozenset({1, 11}))
        self.set.assert_called_once_with(0, {1, 11})
        self.assertEqual(os.environ["OMP_PROC_BIND"], "false")
        for key in ("OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY"):
            self.assertNotIn(key, os.environ)

    def test_refuses_siblings_bad_counts_and_unsupported_hosts(self):
        self.get.return_value = {1, 9}
        for n in (False, 0, -1, 1.5, 2, 257):
            with self.assertRaises(ValueError):
                pin_cores(n)
        self.system.platform = "darwin"
        with self.assertRaisesRegex(ValueError, "Linux"):
            pin_cores(1)
        self.set.assert_not_called()

    def test_requires_fresh_worker(self):
        self.system.modules["numpy"] = object()
        with self.assertRaises(RuntimeError):
            pin_cores(1)
        self.system.modules.clear()
        self.tasks.return_value = [1, 2]
        with self.assertRaises(RuntimeError):
            pin_cores(1)
        self.set.assert_not_called()

    def test_verifies_affinity_and_fails_closed(self):
        self.get.side_effect = [{1, 11}, {1}]
        with self.assertRaisesRegex(RuntimeError, "affinity"):
            pin_cores(2)
        self.assertEqual(self.set.call_count, 2)

    def test_import_and_runtime_leave_placement_and_environment_unchanged(self):
        script = """
import os, sys
env = dict(os.environ)
mask = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else None
import pairglot
with pairglot.Runtime(threads=2):
    assert not {'numpy', 'ctranslate2', 'sentencepiece', 'sacremoses', 'spacy', 'xx_sent_ud_sm'}.intersection(sys.modules)
assert env == dict(os.environ)
if mask:
    assert mask == os.sched_getaffinity(0)
"""
        subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=15)


class Protocol(ModelTest):
    def test_worker_default_splits_and_presegmented_skips_spacy(self):
        self.boundaries["One. Two."] = (0, 5)
        requests = [
            {"op": "load", "path": str(self.archive())},
            {
                "op": "translate",
                "text": "One. Two.\r\n\nThree.",
                "source": "en",
                "target": "de",
            },
            {"op": "close"},
        ]
        data = b"".join(json.dumps(item).encode() + b"\n" for item in requests)
        for flags, pieces in (
            ([], ["One.", "Two.", "Three."]),
            (["--presegmented"], ["One. Two.", "Three."]),
        ):
            output = io.BytesIO()
            tokenizer = self.spm.SentencePieceProcessor(model_proto=b"tokenizer")
            with (
                self.subTest(flags=flags),
                patch.dict(os.environ),
                patch.object(sys, "argv", ["pairglot", "worker", *flags]),
                patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(data))),
                patch.object(sys, "stdout", SimpleNamespace(buffer=output)),
                patch.object(
                    self.spm, "SentencePieceProcessor", return_value=tokenizer
                ),
            ):
                self.assertEqual(main(), 0)
                replies = list(map(json.loads, output.getvalue().splitlines()))
                self.assertEqual([reply["ok"] for reply in replies], [True, True, True])
                self.assertEqual(tokenizer.encoded, pieces)
                self.assertEqual(self.spacy.load.call_count, int(not flags))
                self.spacy.load.reset_mock()

    def test_oversized_lines_are_drained_without_parsing_or_closing(self):
        self.load()
        limit = 64
        valid = b'{"op":"loaded_pairs"}'.ljust(limit - 1) + b"\n"
        oversized = b'{"op":"close"}'.ljust(limit) + b"\n"
        unterminated = oversized.replace(b"\n", b" ")
        data = oversized + valid + b" " * 150_000 + oversized + valid + unterminated
        source, output = io.BytesIO(data), io.BytesIO()
        with (
            patch("pairglot.__main__._MAX_LINE_BYTES", limit),
            patch("pairglot.__main__.read_json", wraps=read_json) as parse,
            patch.object(source, "readline", wraps=source.readline) as read,
        ):
            _serve(self.runtime, source, output)
        self.assertEqual(
            [call.args[0] for call in parse.call_args_list], [valid, valid]
        )
        self.assertTrue(all(0 < call.args[0] <= 65536 for call in read.call_args_list))
        replies = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual(len(replies), 5)
        for reply in replies[::2]:
            self.assertEqual(reply["error"]["code"], "InvalidRequest")
        for reply in replies[1::2]:
            self.assertEqual(reply, {"ok": True, "result": [["en", "de"]]})

    def test_model_root_allows_only_existing_paths_beneath_it(self):
        root = (self.root / "models").resolve()
        root.mkdir()
        inside = self.archive().rename(root / "model")
        outside = self.archive("es", "en").rename(self.root / "models-other")

        def load(path):
            return _reply(
                self.runtime,
                json.dumps({"op": "load", "path": str(path)}).encode(),
                root,
            )[0]

        with patch.object(self.runtime, "load", side_effect=AssertionError):
            denied = load(outside)
            self.assertEqual(denied["error"]["code"], "InvalidRequest")
            for path in (
                outside.parent,
                outside.with_name("missing"),
                "../models-other",
                "absent",
            ):
                self.assertEqual(load(path), denied)
            self.assertNotIn(str(self.root), json.dumps(denied))
        self.assertEqual(load(inside.name), {"ok": True, "result": ("en", "de")})
        self.assertEqual(load(inside), load(inside.name))

    def test_model_root_resolves_symlinks_before_loading(self):
        root = (self.root / "models").resolve()
        root.mkdir()
        outside = self.archive("es", "en")
        inside = self.archive().rename(root / "real")
        try:
            (root / "alias").symlink_to(inside)
            (root / "escape").symlink_to(outside)
            (root / "broken").symlink_to(outside.with_name("missing"))
            (root / "loop").symlink_to(root / "loop")
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        lines = b"".join(
            json.dumps({"op": "load", "path": name}).encode() + b"\n"
            for name in ("escape", "broken", "loop", "alias")
        )
        output = io.BytesIO()
        _serve(self.runtime, io.BytesIO(lines), output, root)
        escape, broken, loop, success = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(escape["error"]["code"], "InvalidRequest")
        self.assertEqual(escape, broken)
        self.assertEqual(loop, broken)
        self.assertEqual(success, {"ok": True, "result": ["en", "de"]})
        self.assertEqual(self.runtime.loaded_pairs(), (("en", "de"),))

    def test_json_lines_recovery_unicode_explicit_close(self):
        path = self.archive()
        request = {
            "op": "translate",
            "source": "en",
            "target": "de",
            "text": "Héllo.\r\n你好！",
        }
        direction = {"source": "en", "target": "de"}
        inputs = [
            {"op": "load", "path": str(path)},
            {"op": "loaded_pairs"},
            {"op": "is_loaded", **direction},
            {"op": "translate", "text": 42, **direction},
            request,
            {"op": "unload", **direction},
            {"op": "unload", **direction},
            request,
            {"op": "load", "path": str(path)},
            request,
            {"op": "close"},
            {"op": "loaded_pairs"},
        ]
        lines = b"".join(
            json.dumps(item, ensure_ascii=False).encode() + b"\n" for item in inputs
        )
        output = io.BytesIO()
        _serve(self.runtime, io.BytesIO(lines), output)
        replies = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(replies), len(inputs) - 1)
        self.assertEqual(replies[0], {"ok": True, "result": ["en", "de"]})
        self.assertEqual(replies[1]["result"], [["en", "de"]])
        self.assertIs(replies[2]["result"], True)
        self.assertFalse(replies[3]["ok"])
        self.assertEqual(replies[3]["error"]["code"], "InvalidRequest")
        self.assertEqual(replies[4]["result"]["text"], request["text"])
        self.assertIs(replies[5]["result"], True)
        self.assertIs(replies[6]["result"], False)
        self.assertEqual(replies[7]["error"]["code"], "RouteUnavailable")
        self.assertEqual(replies[4], replies[9])
        self.assertEqual(replies[10], {"ok": True, "result": None})
        self.assertEqual(self.runtime.loaded_pairs(), ())
        with self.assertRaises(RuntimeClosed):
            self.runtime.load(path)

    def test_malformed_requests_do_not_disclose_contents_or_close(self):
        private = b"SECRET"
        for line in (
            b"",
            b"\xff",
            b"[]",
            b"null",
            b"not JSON SECRET",
            b'{"op":"SECRET"}',
            b'{"op":"close","op":"close"}',
            b'{"op":"close","text":"SECRET"}',
            b'{"op":"load","path":null}',
            b'{"op":"load","path":"SECRET","max_input_length":0}',
            b'{"op":"load","path":"SECRET","max_decoding_length":NaN}',
            b'{"op":"load","path":"SECRET","max_decoding_length":10001}',
            b'{"op":"load","path":"SECRET","max_input_length":100001}',
            rb'{"op":"load","path":"\udfff"}',
            b'{"op":"translate","text":"SECRET"}',
            rb'{"op":"translate","text":"\udfff","source":"en","target":"en"}',
        ):
            reply, close = _reply(self.runtime, line)
            self.assertFalse(close)
            self.assertFalse(reply["ok"])
            self.assertEqual(reply["error"]["code"], "InvalidRequest")
            self.assertNotIn(private, json.dumps(reply).encode())
        self.assertTrue(_reply(self.runtime, b'{"op":"loaded_pairs"}')[0]["ok"])

    def test_internal_type_errors_are_redacted_and_recoverable(self):
        source = io.BytesIO(b'[]\n{"op":"loaded_pairs"}\n{"op":"loaded_pairs"}\n')
        output = io.BytesIO()
        with patch.object(
            self.runtime, "loaded_pairs", side_effect=[TypeError("SECRET"), ()]
        ):
            _serve(self.runtime, source, output)
        invalid, internal, success = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(invalid["error"]["code"], "InvalidRequest")
        self.assertEqual(internal["error"]["code"], "InternalError")
        self.assertNotIn(b"SECRET", output.getvalue())
        self.assertEqual(success, {"ok": True, "result": []})

    def test_operational_errors_and_limit_options(self):
        def send(**request):
            return _reply(self.runtime, json.dumps(request).encode())[0]

        def load(path, **options):
            return send(op="load", path=str(path), **options)

        self.assertEqual(load(self.root / "missing")["error"]["code"], "ModelNotFound")
        self.assertEqual(
            load(self.archive(type="other"))["error"]["code"], "UnsupportedPackage"
        )
        self.assertEqual(load(self.root)["error"]["code"], "InvalidPackage")
        path = self.archive()
        self.assertTrue(load(path, max_decoding_length=1)["ok"])
        other = self.root / "different"
        other.write_bytes(path.read_bytes())
        self.assertEqual(load(other)["error"]["code"], "ModelConflict")
        result = send(op="translate", text="A", source="en", target="de")
        self.assertEqual(result["error"]["code"], "TranslationError")
        self.assertTrue(self.runtime.is_loaded("en", "de"))
        with patch.object(self.runtime, "unload", side_effect=TimeoutError):
            result = send(op="unload", source="en", target="de")
            self.assertEqual(result["error"]["code"], "TimeoutError")
        self.runtime.close()
        self.assertEqual(load(path)["error"]["code"], "RuntimeClosed")

    def test_cli_options_and_eof(self):
        command = [sys.executable, "-B", "-m", "pairglot", "worker"]
        for options in (
            ["--threads", "0"],
            ["--cores", "-2"],
            ["--threads", "1", "--cores", "1"],
            ["--threads", "257"],
            ["--cores", "257"],
            ["--model-root", str(self.root / "missing")],
            ["--model-root", str(self.archive())],
        ):
            result = subprocess.run(
                command + options,
                input=b"",
                capture_output=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")
            self.assertIn(b"error", result.stderr)
        result = subprocess.run(
            command + ["--presegmented", "--direct-only"],
            input=b'bad\n{"op":"loaded_pairs"}\n',
            capture_output=True,
            check=True,
            timeout=15,
        )
        self.assertEqual(result.stderr, b"")
        error, success = map(json.loads, result.stdout.splitlines())
        self.assertFalse(error["ok"])
        self.assertEqual(success, {"ok": True, "result": []})

    def test_cli_model_root_is_used_for_loads(self):
        (self.root / "bad").write_bytes(b"not a zip")
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pairglot",
                "worker",
                "--model-root",
                str(self.root),
            ],
            input=b'{"op":"load","path":"../bad"}\n{"op":"load","path":"bad"}\n',
            capture_output=True,
            check=True,
            timeout=15,
        )
        self.assertEqual(result.stderr, b"")
        replies = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual(
            [r["error"]["code"] for r in replies], ["InvalidRequest", "InvalidPackage"]
        )
