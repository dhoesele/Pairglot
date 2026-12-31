import struct
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from pairglot import InvalidPackage
from tests.support import ModelTest, members, write_package


class DirectoryLimits(ModelTest):
    def reject_before_zipfile(self, path, message=""):
        with (
            patch("pairglot._model.ZipFile", side_effect=AssertionError),
            self.assertRaisesRegex(InvalidPackage, message),
        ):
            self.runtime.load(path)
        self.assertEqual(self.runtime.loaded_pairs(), ())

    def test_oversized_directory_in_classic_and_zip64_end_records(self):
        path = self.root / "large"
        size = 1024**2 + 1
        for zip64 in (False, True):
            with self.subTest(zip64=zip64):
                with path.open("wb") as stream:
                    stream.seek(size)
                    if zip64:
                        stream.write(
                            struct.pack(
                                "<4sQHHIIQQQQ",
                                b"PK\x06\x06",
                                44,
                                45,
                                45,
                                0,
                                0,
                                1,
                                1,
                                size,
                                0,
                            )
                        )
                        stream.write(struct.pack("<4sIQI", b"PK\x06\x07", 0, size, 1))
                    # The ordinary record can look small even with a ZIP64 locator.
                    stream.write(
                        struct.pack(
                            "<4sHHHHIIH",
                            b"PK\x05\x06",
                            0,
                            0,
                            1,
                            1,
                            46 if zip64 else size,
                            0,
                            0,
                        )
                    )
                self.reject_before_zipfile(path, "oversized ZIP directory")

    def test_entry_count_limit_and_inconsistent_counts(self):
        files = members()
        files.update({f"unused-{i}": b"" for i in range(1024 - len(files))})
        path = write_package(self.root / "many", files)
        pair = self.runtime.load(path)
        self.runtime.unload(*pair)
        with ZipFile(path, "a") as archive:
            archive.writestr("package/one-too-many", b"")
        self.reject_before_zipfile(path, "oversized ZIP directory")
        data = bytearray(path.read_bytes())
        struct.pack_into("<HH", data, len(data) - 22 + 8, 1, 1)
        path.write_bytes(data)
        self.reject_before_zipfile(path, "count")

    def test_disk_size_limit_and_malformed_records(self):
        path = self.archive()
        original = path.read_bytes()
        with patch("pairglot._model._MAX_ARCHIVE", len(original) - 1):
            self.reject_before_zipfile(path, "archive size limit")
        for bad in (
            original[:-1],
            original + b"trailing",
            original + b"PK\x05\x06",
            original[:-22] + b"PK\x06\x07" + b"\xff" * 16 + original[-22:],
            original.replace(b"PK\x01\x02", b"bad!"),
        ):
            path.write_bytes(bad)
            self.reject_before_zipfile(path)

    def test_valid_deflated_zip64_with_maximum_comment(self):
        path = self.root / "zip64"
        with (
            patch("zipfile.ZIP64_LIMIT", 1),
            ZipFile(path, "w", ZIP_DEFLATED) as archive,
        ):
            for name, value in members().items():
                archive.writestr("package/" + name, value)
            archive.comment = b"x" * 65535
        self.assertIn(b"PK\x06\x07", path.read_bytes())
        self.assertEqual(self.runtime.load(path), ("en", "de"))
