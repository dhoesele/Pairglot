"""Verify an installed Pairglot in an empty home with Linux network syscalls denied."""

import argparse
import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def deny_network():
    # Kill the test process on a network attempt, even if a library would
    # otherwise swallow a socket exception. Child processes inherit the filter.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    allow = 0x7FFF0000
    kill_process = ctypes.c_uint32(0x80000000)
    ctx = ctypes.c_void_p(lib.seccomp_init(allow))
    if not ctx.value:
        raise RuntimeError("Could not initialize libseccomp")
    try:
        for name in (b"socket", b"connect", b"sendto", b"sendmsg", b"sendmmsg"):
            number = lib.seccomp_syscall_resolve_name(name)
            if number < 0 or lib.seccomp_rule_add(ctx, kill_process, number, 0):
                raise RuntimeError(f"Could not block {name!r}")
        if lib.seccomp_load(ctx):
            raise RuntimeError("Could not enforce the network filter")
    finally:
        lib.seccomp_release(ctx)

    probe = subprocess.run(
        [sys.executable, "-I", "-B", "-c", "import socket; socket.socket()"], timeout=10,
    )
    if probe.returncode != -signal.SIGSYS:
        raise AssertionError("Network filter control did not trigger")


def check(path, work):
    for key in ("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "TMPDIR"):
        directory = work / key
        directory.mkdir()
        os.environ[key] = str(directory)
    tempfile.tempdir = os.environ["TMPDIR"]
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    deny_network()
    attempts = []

    def observe(event, args):
        if event.startswith("socket."):
            attempts.append(event)
            raise RuntimeError("Unexpected socket operation")

    sys.addaudithook(observe)
    from pairglot import Runtime, TranslationError

    with Runtime() as runtime:
        try:
            runtime.load(work / "absent.argosmodel")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Missing package was accepted")
        for _ in range(2):
            pair = runtime.load(path)
            for text in ("The car is red.", "The key is blue."):
                assert runtime.translate(text, *pair)["text"]
            try:
                runtime.translate("The car is red " * 2048, *pair)
            except TranslationError:
                pass
            else:
                raise AssertionError("Oversized input was accepted")
            assert runtime.unload(*pair)

    request = dict(op="translate", source=pair[0], target=pair[1], text="The car is red.")
    load = dict(op="load", path=str(path))
    unload = dict(op="unload", source=pair[0], target=pair[1])
    lines = [load, request, None, request, unload, load, request, dict(op="close")]
    data = b"".join((json.dumps(item).encode() if item else b"\xff") + b"\n" for item in lines)
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "pairglot", "worker"],
        input=data, capture_output=True, check=True, timeout=60, cwd=work,
    )
    responses = [json.loads(line) for line in child.stdout.splitlines()]
    assert [r["ok"] for r in responses] == [item is not None for item in lines]
    assert responses[1] == responses[3] == responses[6]
    assert not attempts, attempts
    assert not any(p for p in work.rglob("*") if p.is_file()), "Unexpected cache or temporary file"
    print("Network filter verified. Library and worker passed offline with no socket attempts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        check(args.archive.resolve(strict=True), Path(root))
