import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from pairglot import InvalidPackage, UnsupportedPackage
from tests.support import Engine, ModelTest, members, write_package


class Packages(ModelTest):
    def test_only_named_model_files_reach_engine(self):
        files = members("es", "de", links=["https://example.invalid/ignore"])
        files["README.md"] = "description"
        files["model/extra.json"] = "ignore"
        files["stanza/install.py"] = "raise SystemExit"
        files["checkpoint.pt"] = b"no unpickling"
        path = write_package(self.root / "wrong.name", files)
        with ZipFile(path, "a") as archive:
            archive.writestr("package/", "")
            archive.writestr("package/model/", "")
        pair = self.runtime.load(path)
        self.assertEqual(pair, ("es", "de"))
        engine = self.runtime._models[pair].engine
        self.assertEqual(
            set(engine.files), {"model.bin", "config.json", "shared_vocabulary.json"}
        )
        self.assertFalse(engine.directory.exists())
        self.runtime.unload(*pair)
        self.assertTrue(path.is_file())

    def test_separate_vocabularies_configured_eos(self):
        files = members()
        files["model/source_vocabulary.json"] = files.pop(
            "model/shared_vocabulary.json"
        )
        files["model/target_vocabulary.json"] = '["<unk>", "<END>"]'
        files["model/config.json"] = '{"eos_token":"<END>"}'
        path = write_package(self.root / "pair", files)
        pair = self.runtime.load(path)
        self.assertEqual(self.runtime.translate("Hi", *pair)["text"], "Hi")
        self.assertEqual(self.runtime._models[pair].eos, "<END>")

    def test_missing_and_incomplete_layouts(self):
        for missing in members():
            files = members()
            del files[missing]
            with self.subTest(missing=missing), self.assertRaises(InvalidPackage):
                self.runtime.load(write_package(self.root / "missing", files))
        for key in ("source", "target"):
            for ambiguous in (False, True):
                files = members()
                content = files["model/shared_vocabulary.json"]
                if not ambiguous:
                    del files["model/shared_vocabulary.json"]
                files[f"model/{key}_vocabulary.json"] = content
                with self.assertRaises(InvalidPackage):
                    self.runtime.load(write_package(self.root / "vocab", files))
        self.assertEqual(self.runtime.loaded_pairs(), ())

    def test_unsupported_bpe_versions_and_package_types(self):
        files = members()
        del files["sentencepiece.model"]
        for header in ("", "#version: 0.1\n", "#version: 0.3\n"):
            files["bpe.model"] = header + "a b\n"
            with self.assertRaisesRegex(UnsupportedPackage, "BPE"):
                self.runtime.load(write_package(self.root / "legacy", files))
        with self.assertRaises(UnsupportedPackage):
            self.runtime.load(self.archive(type="something-else"))

    def test_invalid_metadata_precedes_weights(self):
        invalid = [
            {"from_code": None},
            {"to_code": []},
            {"to_code": "en"},
            {"to_code": "EN"},
            {"to_code": "de "},
            {"from_code": "../en"},
            {"from_code": " "},
            {"target_prefix": []},
            {"target_prefix": "A B"},
            {"target_prefix": "</s>"},
        ]
        with patch("pairglot._model.shutil.copyfileobj", side_effect=AssertionError):
            for variant in invalid:
                files = members(**variant)
                with self.subTest(variant=variant), self.assertRaises(InvalidPackage):
                    self.runtime.load(write_package(self.root / "invalid", files))
        with self.assertRaisesRegex(InvalidPackage, "prefix"):
            self.runtime.load(self.archive(target_prefix="<missing>"))

    def test_corrupt_json_and_wrong_shapes(self):
        cases = {
            "metadata.json": [
                b"\xff",
                "{",
                "[]",
                "true",
                "{}",
                '{"from_code":"en","to_code":"de","links":NaN}',
                '{"from_code":"en","to_code":"de","links":1e999}',
                '{"from_code":"en","to_code":"de","to_code":"es"}',
            ],
            "model/config.json": [
                "[",
                "[]",
                '{"eos_token":1}',
                '{"eos_token":" "}',
                "null",
            ],
            "model/shared_vocabulary.json": [
                "{",
                "{}",
                "[]",
                '["wrong"]',
                '[1, "</s>"]',
            ],
        }
        for name, examples in cases.items():
            for data in examples:
                with (
                    self.subTest(name=name, data=data),
                    self.assertRaises(InvalidPackage),
                ):
                    files = members()
                    files[name] = data
                    self.runtime.load(write_package(self.root / "invalid", files))

    def test_unsafe_ignored_entries_and_roots(self):
        for name in (
            "/absolute",
            "C:/bad",
            "file",
            "other/ignored",
            "other/metadata.json",
            "package/../bad",
            "package/./x",
            "package/a//b",
            "package/..",
            "package/model",
            "package/a\\b",
            "package/control\x01",
            "package/del\x7f",
            "package/control\x9f",
            "package/" + "a" * 1025,
        ):
            path = self.archive()
            with ZipFile(path, "a") as archive:
                archive.writestr(name, b"data")
            with self.subTest(name=name), self.assertRaises(InvalidPackage):
                self.runtime.load(path)
        for mode in (stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK):
            path = self.archive()
            with ZipFile(path, "a") as archive:
                member = ZipInfo("package/special")
                member.external_attr = (mode | 0o777) << 16
                archive.writestr(member, b"somewhere")
            with self.assertRaises(InvalidPackage):
                self.runtime.load(path)
        self.assertFalse((self.root / "bad").exists())

    def test_duplicates_encryption_crc_and_truncation(self):
        path = self.archive()
        with ZipFile(path, "a") as archive, self.assertWarns(UserWarning):
            archive.writestr("package/metadata.json", "{}")
        with self.assertRaises(InvalidPackage):
            self.runtime.load(path)
        path = self.archive()
        original = path.read_bytes()
        encrypted = bytearray(original)
        encrypted[encrypted.index(b"PK\x01\x02") + 8] |= 1
        for data in (
            encrypted,
            original.replace(b"package/", b"pack\x00ge/"),
            original.replace(b"weights", b"changed"),
            original[:-12],
            b"not a zip",
        ):
            path.write_bytes(data)
            with self.assertRaises(InvalidPackage):
                self.runtime.load(path)
        with self.assertRaises(InvalidPackage):
            self.runtime.load(self.root)

    def test_limits_before_native_parsers(self):
        path = self.archive()
        with patch.object(
            self.spm, "SentencePieceProcessor", side_effect=AssertionError
        ):
            for name in ("_MAX_TOTAL", "_MAX_ENTRIES"):
                with (
                    patch("pairglot._model." + name, 1),
                    self.assertRaises(InvalidPackage),
                ):
                    self.runtime.load(path)
            files = members()
            files["metadata.json"] = (
                json.dumps({"from_code": "en", "to_code": "de"}) + " " * 65536
            )
            with self.assertRaisesRegex(InvalidPackage, "oversized"):
                self.runtime.load(write_package(path, files))

    def test_failed_construction_leaves_no_temporary_files_or_resident(self):
        scratch = self.root / "scratch"
        scratch.mkdir()

        def private(**options):
            return TemporaryDirectory(dir=scratch, **options)

        with patch("pairglot._model.TemporaryDirectory", private):
            for name in ("sentencepiece.model", "model/model.bin"):
                files = members()
                files[name] = b"invalid"
                with self.assertRaises(InvalidPackage):
                    self.runtime.load(write_package(self.root / "model", files))
                self.assertEqual(self.runtime.loaded_pairs(), ())
                self.assertEqual(list(scratch.iterdir()), [])
        self.load()

    def test_engine_released_if_cleanup_fails_after_native_load(self):
        engines = []

        def new_engine(*args, **kwargs):
            engines.append(Engine(*args, **kwargs))
            return engines[-1]

        class TempFailure(TemporaryDirectory):
            def __exit__(self, *args):
                super().__exit__(*args)
                raise OSError("Temporary directory failure")

        path = self.archive()
        with (
            patch("pairglot._model.TemporaryDirectory", TempFailure),
            patch.object(self.native, "Translator", new_engine),
            self.assertRaises(OSError),
        ):
            self.runtime.load(path)
        self.assertFalse(engines[0].model_is_loaded)
        self.assertEqual(engines[0].unloads, 1)
        self.assertFalse(Path(engines[0].directory).exists())
        self.assertEqual(self.runtime.loaded_pairs(), ())
        self.assertEqual(self.runtime.load(path), ("en", "de"))
