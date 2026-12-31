"""Bound ZIP metadata before ZipFile allocates its directory and ZipInfo objects."""

import os
import stat
import struct

from .errors import InvalidPackage

_MAX_DIRECTORY = 1024**2
# ZIP end-of-central-directory records and the fixed part of each entry.
_END = struct.Struct("<4s4H2IH")
_LOCATOR = struct.Struct("<4sIQI")
_END64 = struct.Struct("<4sQ4x2I4Q")
_ENTRY = struct.Struct("<4s24x3H12x")  # signature, name, extra and comment lengths


def _directory(stream, file_size):
    start = max(0, file_size - 65535 - _END.size)
    stream.seek(start)
    tail = stream.read(file_size - start)
    index = tail.rfind(b"PK\x05\x06")
    if index < 0:
        raise InvalidPackage("Missing ZIP end record.")
    _, disk, first_disk, disk_count, count, size, offset, comment = _END.unpack_from(
        tail, index
    )
    end = start + index
    if end + _END.size + comment != file_size or end < _LOCATOR.size:
        raise InvalidPackage("Invalid ZIP end record.")

    # ZipFile honors a ZIP64 locator even without sentinel values in the
    # ordinary end record. Require one disk and an unambiguous fixed-size end.
    stream.seek(end - _LOCATOR.size)
    signature, number, position, disks = _LOCATOR.unpack(stream.read(_LOCATOR.size))
    if signature == b"PK\x06\x07":
        if number or disks != 1 or position + _END64.size + _LOCATOR.size != end:
            raise InvalidPackage("Invalid ZIP64 locator.")
        stream.seek(position)
        signature, length, disk, first_disk, disk_count, count, size, offset = (
            _END64.unpack(stream.read(_END64.size))
        )
        if signature != b"PK\x06\x06" or length != _END64.size - 12:
            raise InvalidPackage("Invalid ZIP64 end record.")
        end = position

    if disk or first_disk or disk_count != count or offset + size != end:
        raise InvalidPackage("Inconsistent ZIP directory.")
    return offset, size, count


def check_archive(stream, max_size, max_entries):
    """Check the open file and return its identity for subsequent alias checks."""
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size > max_size:
        raise InvalidPackage("Expected a regular file within the archive size limit.")
    try:
        offset, size, count = _directory(stream, info.st_size)
        if not 1 <= count <= max_entries or size > _MAX_DIRECTORY:
            raise InvalidPackage("Empty or oversized ZIP directory.")
        # ZipFile walks the directory by byte length, ignoring the declared
        # entry count. Verify the count before it constructs any ZipInfo objects.
        stream.seek(offset)
        data = stream.read(size)
        cursor = 0
        for _ in range(count):
            signature, name, extra, comment = _ENTRY.unpack_from(data, cursor)
            if signature != b"PK\x01\x02":
                raise InvalidPackage("Invalid ZIP directory entry.")
            cursor += _ENTRY.size + name + extra + comment
        if cursor != size or len(data) != size:
            raise InvalidPackage("Inconsistent ZIP directory size or count.")
    except struct.error:
        raise InvalidPackage("Truncated ZIP directory.") from None
    return info
