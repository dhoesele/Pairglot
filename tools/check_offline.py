"""Verify an installed Pairglot in an empty home with Linux network syscalls denied."""

import argparse
import ctypes
import errno
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


class _ArgCmp(ctypes.Structure):
    """libseccomp's scmp_arg_cmp for a syscall argument comparison."""

    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


def deny_network():
    # Child processes inherit the filter. Deny every socket, including the
    # local IPv6 capability probe made by urllib3 when spaCy imports it.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    allow = 0x7FFF0000
    kill_process = ctypes.c_uint32(0x80000000)
    ctx = ctypes.c_void_p(lib.seccomp_init(allow))
    if not ctx.value:
        raise RuntimeError("Could not initialize libseccomp")
    sockets = (b"connect", b"sendto", b"sendmsg", b"sendmmsg")
    rings = (b"io_uring_setup", b"io_uring_enter", b"io_uring_register")
    probes = {b"socket": "import socket; socket.socket()"}
    try:
        number = lib.seccomp_syscall_resolve_name(b"socket")
        # Return EPERM for AF_INET6 so the probe can fail normally. Keep
        # SIGSYS for all other socket families and all connection attempts.
        ne, eq = 1, 4  # SCMP_CMP_NE, SCMP_CMP_EQ
        for op, action in ((ne, kill_process), (eq, 0x00050000 | errno.EPERM)):
            family = _ArgCmp(0, op, socket.AF_INET6, 0)
            if number < 0 or lib.seccomp_rule_add_array(
                ctx, action, number, 1, ctypes.byref(family)
            ):
                raise RuntimeError("Could not block socket creation")
        for name in sockets + rings:
            number = lib.seccomp_syscall_resolve_name(name)
            if number < 0 or lib.seccomp_rule_add(ctx, kill_process, number, 0):
                raise RuntimeError(f"Could not block {name!r}")
            if name in rings:
                # The filter must trigger even with invalid arguments.
                probes[name] = (
                    f"import ctypes; ctypes.CDLL(None).syscall({number}, 0, 0, 0, 0, 0, 0)"
                )
        if lib.seccomp_load(ctx):
            raise RuntimeError("Could not enforce the network filter")
    finally:
        lib.seccomp_release(ctx)

    for name, program in probes.items():
        probe = subprocess.run(
            [sys.executable, "-I", "-B", "-c", program], check=False, timeout=10
        )
        if probe.returncode != -signal.SIGSYS:
            raise AssertionError(f"Network filter control did not trigger for {name!r}")
    try:
        socket.socket(socket.AF_INET6).close()
    except PermissionError as exc:
        assert exc.errno == errno.EPERM
    else:
        raise AssertionError("IPv6 socket creation was allowed")


def check(path, work):
    for key in ("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "TMPDIR"):
        directory = work / key
        directory.mkdir()
        os.environ[key] = str(directory)
    tempfile.tempdir = os.environ["TMPDIR"]
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    deny_network()
    attempts = []
    ipv6_probe = ("socket.__new__", (socket.AF_INET6, socket.SOCK_STREAM, 0))

    def observe(event, args):
        if event.startswith("socket."):
            attempts.append((event, args[1:]))
            if attempts == [ipv6_probe]:
                return  # The kernel denies this call. No bind or connect may follow.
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
            lines = ("The car is red.", "The key is blue.")
            if pair[0] == "de":
                lines = ("Das Auto ist rot.", "Der Schlüssel ist blau.")
            translated = [runtime.translate(line, *pair)["text"] for line in lines]
            text = "\t ".join(lines) + "\r\n\r\n"
            expected = runtime.translate(text, *pair)
            assert expected["text"] == "\t ".join(translated) + "\r\n\r\n"
            try:
                runtime.translate("The car is red " * 2048, *pair)
            except TranslationError:
                pass
            else:
                raise AssertionError("Oversized input was accepted")
            assert runtime.unload(*pair)

    with Runtime(split=False) as runtime:
        runtime.load(path)
        presegmented = runtime.translate(text, *pair)

    request = {"op": "translate", "source": pair[0], "target": pair[1], "text": text}
    load = {"op": "load", "path": path.name}
    unload = {"op": "unload", "source": pair[0], "target": pair[1]}
    lines = [load, request, None, request, unload, load, request, {"op": "close"}]
    data = b"".join(
        (json.dumps(item).encode() if item else b"\xff") + b"\n" for item in lines
    )
    command = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "pairglot",
        "worker",
        "--model-root",
        str(path.parent),
    ]
    for flags, result in (([], expected), (["--presegmented"], presegmented)):
        child = subprocess.run(
            command + flags,
            input=data,
            capture_output=True,
            check=True,
            timeout=60,
            cwd=work,
        )
        responses = [json.loads(line) for line in child.stdout.splitlines()]
        assert [r["ok"] for r in responses] == [item is not None for item in lines]
        assert (
            responses[1]
            == responses[3]
            == responses[6]
            == {"ok": True, "result": result}
        )
    assert attempts in ([], [ipv6_probe]), attempts
    assert not any(p for p in work.rglob("*") if p.is_file()), (
        "Unexpected cache or temporary file"
    )
    print("Library and both worker modes passed offline.")
    if attempts:
        print("The filter denied one IPv6 capability probe during library import.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        check(args.archive.resolve(strict=True), Path(root))
