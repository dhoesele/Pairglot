"""Run one scored workload in a fresh Linux process. Stream samples as JSON Lines."""

import argparse
import json
import math
import os
import platform
import random
import resource
import time
import weakref
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pairglot import Runtime, pin_cores


def instrument(counts, live):
    """Count real native calls without a mock history or strong model references."""
    import ctranslate2

    from pairglot import _model

    def observe(module, name, key, *, constructor=False):
        original = getattr(module, name)

        def counted(*args, **kwargs):
            result = original(*args, **kwargs)
            counts[key] += 1
            if constructor:
                live.add(result)
            return result

        setattr(module, name, counted)

    observe(ctranslate2.Translator, "translate_batch", "translations")
    observe(ctranslate2.Translator, "score_batch", "scores")
    observe(ctranslate2, "Translator", "engines", constructor=True)
    observe(_model, "_tokenizer", "tokenizers", constructor=True)


def sample(stage, n, start, counts, live, runtime):
    memory = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        if line.startswith(("Rss:", "Anonymous:")):
            name, value, _ = line.split()
            memory[name[:-1].lower() + "_kib"] = int(value)
    if runtime._nlp is not None:
        vocab = runtime._nlp.vocab
        # len(vocab) includes transient lexemes discarded at zone exit.
        memory.update(live_lexemes=sum(1 for _ in vocab), strings=len(vocab.strings))
    # Exclude the transient descriptor that listdir itself opens.
    fds = sum(
        os.path.exists(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd")
    )
    print(
        json.dumps(
            dict(
                stage=stage,
                n=n,
                seconds=round(time.monotonic() - start, 3),
                **memory,
                ru_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                threads=len(os.listdir("/proc/self/task")),
                fds=fds,
                residents=len(runtime.loaded_pairs()),
                live_native=len(live),
                **counts,
            )
        ),
        flush=True,
    )


def check_result(result, expected_steps):
    scores = result["step_scores"]
    if (
        not result["text"]
        or len(scores) != expected_steps
        or not all(0 <= p <= 1 for p in scores)
    ):
        raise AssertionError("Invalid translation response")
    if result["score"] != min(scores):
        raise AssertionError("Incorrect score aggregation")


def run(args):
    cpus = pin_cores(1)
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    packages = ["ctranslate2", "sentencepiece", "numpy", "pyyaml"]
    if not args.presegmented:
        packages.extend(["spacy", "preshed", "xx_sent_ud_sm"])
    versions = {name: version(name) for name in packages}
    try:
        versions["sacremoses"] = version("sacremoses")
    except PackageNotFoundError:
        pass
    print(
        json.dumps(
            {
                "case": args.case,
                "count": args.count,
                "warmup": args.warmup,
                "seed": args.seed,
                "split": not args.presegmented,
                "python": platform.python_version(),
                "platform": platform.system(),
                "kernel": platform.release(),
                "arch": platform.machine(),
                "cpus": sorted(cpus),
                "versions": versions,
            }
        ),
        flush=True,
    )
    counts = Counter(engines=0, tokenizers=0, translations=0, scores=0)
    live = weakref.WeakSet()
    instrument(counts, live)
    rng = random.Random(args.seed)
    cycles = args.case == "cycles"
    pivot = args.case == "pivot"
    start = time.monotonic()
    with Runtime(threads=1, split=not args.presegmented) as runtime:
        sample("empty", 0, start, counts, live, runtime)
        if args.other:
            other = runtime.load(args.other)
        if cycles:
            baseline = runtime.translate("El coche es rojo.", *other)
        else:
            pair = runtime.load(args.archive)
            if pivot:
                if other[1] != "en" or pair[0] != "en" or other[0] == pair[1]:
                    raise ValueError(
                        "Use an English source archive and a matching English target --other."
                    )
                pair = other[0], pair[1]
            sample("loaded", 0, start, counts, live, runtime)
        for i in range(args.count + args.warmup):
            if cycles:
                pair = runtime.load(args.archive)
            text = "The car is red."
            if args.case == "unique":
                text = f"The car is red ax{i:08x}."
            elif args.case == "varying":
                text = "The car is " + "very " * rng.randrange(32) + f"red ax{i:08x}."
            elif pivot:
                text = f"El coche es rojo ax{i:08x}."
            check_result(runtime.translate(text, *pair), 2 if pivot else 1)
            if cycles:
                if not runtime.unload(*pair) or len(live) != 2:
                    raise AssertionError("Reloaded model was retained")
                remaining = runtime.translate("El coche es rojo.", *other)
                if remaining["text"] != baseline["text"] or not math.isclose(
                    remaining["score"], baseline["score"], abs_tol=1e-6
                ):
                    raise AssertionError("Unrelated resident changed")
            n = i + 1 - args.warmup
            if n == 0:
                sample("warm", 0, start, counts, live, runtime)
            elif n > 0 and (n % args.every == 0 or n == args.count):
                sample("measured", n, start, counts, live, runtime)
    # Linux can briefly list a native thread as it exits after the final close.
    time.sleep(0.02)
    sample("closed", args.count, start, counts, live, runtime)
    total = args.warmup + args.count
    engines = (total if cycles else 1) + int(bool(args.other))
    calls = total * (2 if cycles or pivot else 1) + int(cycles)
    if live or counts != {
        "engines": engines,
        "tokenizers": engines,
        "translations": calls,
        "scores": calls,
    }:
        raise AssertionError(
            "Unexpected construction, inference, scoring or release counts"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="English to German archive")
    parser.add_argument(
        "--case",
        choices=["fixed", "unique", "varying", "pivot", "cycles"],
        required=True,
    )
    parser.add_argument(
        "--other", type=Path, help="Spanish to English archive for pivot or cycles"
    )
    parser.add_argument(
        "--count", type=int, required=True, help="Measured requests or load cycles"
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--presegmented", action="store_true", help="Measure without spaCy"
    )
    parser.add_argument(
        "--every", type=int, help="Sample interval (default roughly ten samples)"
    )
    parser.add_argument("--seed", type=int, default=17)
    options = parser.parse_args()
    if options.every is None:
        options.every = max(1, options.count // 10)
    if min(options.count, options.warmup, options.every) < 1:
        parser.error("Choose positive counts and intervals.")
    if bool(options.other) != (options.case in ("pivot", "cycles")):
        parser.error("Use --other for pivot and cycles only.")
    run(options)
