"""Persistent UTF-8 JSON Lines worker for Pairglot."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import PairglotError, Runtime, pin_cores
from ._validation import MAX_THREADS, read_json, valid_text

_MAX_LINE_BYTES = 16 * 1024**2


def _model_path(path, root):
    if not valid_text(path) or not path or "\0" in path:
        raise ValueError("Expected a local archive path.")
    if root is None:
        return path

    candidate = root / path
    # Reject outside paths before resolving them. Collapse missing, inaccessible
    # and escaping symlink targets to the same reply.
    message = "Expected an existing path inside the model root."
    if ".." in candidate.parts or not candidate.is_relative_to(root):
        raise ValueError(message)
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError(message) from None
    if not resolved.is_relative_to(root):
        raise ValueError(message)
    return resolved


def _dispatch(runtime, request, model_root=None):
    op = request.pop("op", None)
    keys = request.keys()
    load_keys = {"path", "max_input_length", "max_decoding_length"}
    if op == "load" and "path" in keys and keys <= load_keys:
        request["path"] = _model_path(request["path"], model_root)
        return runtime.load(**request)
    if op == "translate" and keys == {"text", "source", "target"}:
        return runtime.translate(**request)
    if op == "unload" and keys == {"source", "target"}:
        return runtime.unload(**request)
    if op == "is_loaded" and keys == {"source", "target"}:
        return runtime.is_loaded(**request)
    if op == "loaded_pairs" and not keys:
        return runtime.loaded_pairs()
    if op == "close" and not keys:
        return runtime.close()
    raise ValueError("Unknown operation or incorrect request fields.")


def _reply(runtime, line, model_root=None):
    try:
        request = read_json(line)
        if isinstance(request, dict):
            closing = request.get("op") == "close"
            result = _dispatch(runtime, request, model_root)
            return {"ok": True, "result": result}, closing
        code, message = "InvalidRequest", "Expected a JSON object."
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        code, message = "InvalidRequest", "Expected one UTF-8 JSON object per line."
    except ValueError as exc:
        code, message = "InvalidRequest", str(exc)
    except PairglotError as exc:
        code, message = type(exc).__name__, str(exc)
    except TimeoutError:
        code, message = "TimeoutError", "Model is still loaded. Retry unloading it."
    except FileNotFoundError:
        code, message = "ModelNotFound", "Local model file not found."
    except OSError:
        code, message = "IOError", "Could not access a local file."
    except ExceptionGroup:
        code, message = "CleanupError", "Model cleanup failed. Retry close."
    except Exception:  # noqa: BLE001 - Redact unexpected failures and keep serving.
        code, message = "InternalError", "Worker operation failed."
    return {"ok": False, "error": {"code": code, "message": message}}, False


def _serve(runtime, source, destination, model_root=None):
    while line := source.readline(_MAX_LINE_BYTES + 1):
        if len(line) > _MAX_LINE_BYTES:
            while line and not line.endswith(b"\n"):
                line = source.readline(64 * 1024)
            error = {
                "code": "InvalidRequest",
                "message": "Request line exceeds the size limit.",
            }
            reply, closing = {"ok": False, "error": error}, False
        else:
            reply, closing = _reply(runtime, line, model_root)
        data = json.dumps(reply, ensure_ascii=False, allow_nan=False)
        destination.write(data.encode("utf-8") + b"\n")
        destination.flush()
        del line, reply, data
        if closing:
            break


def main():
    parser = argparse.ArgumentParser(prog="pairglot", description=__doc__)
    commands = parser.add_subparsers(required=True)
    worker = commands.add_parser("worker", help="Serve JSON Lines on stdin")
    cpu = worker.add_mutually_exclusive_group()
    cpu.add_argument(
        "--threads",
        type=int,
        default=1,
        help=f"Inference threads (1–{MAX_THREADS}, default 1)",
    )
    cpu.add_argument(
        "--cores",
        type=int,
        help=f"Pin to N distinct Linux cores and use N threads (1–{MAX_THREADS})",
    )
    worker.add_argument(
        "--model-root",
        type=Path,
        metavar="DIR",
        help="Resolve model paths under DIR and restrict loads to that directory",
    )
    worker.add_argument(
        "--direct-only", action="store_true", help="Disable the English pivot"
    )
    worker.add_argument(
        "--presegmented", action="store_true", help="One segment per line, skip spaCy"
    )
    args = parser.parse_args()
    try:
        if args.model_root is not None:
            args.model_root = args.model_root.resolve(strict=True)
            if not args.model_root.is_dir():
                raise ValueError("Expected a directory for --model-root.")
        if args.cores is not None:
            pin_cores(args.cores)
            args.threads = args.cores
        runtime = Runtime(
            threads=args.threads,
            via_english=not args.direct_only,
            split=not args.presegmented,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        with runtime:
            _serve(runtime, sys.stdin.buffer, sys.stdout.buffer, args.model_root)
    except ExceptionGroup:
        print("Failed to release one or more models on shutdown.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
