# Verifying Pairglot

**TLDR** One resident English → German model served 100,000 distinct scored
requests after warmup. Process RSS and anonymous memory each grew by 88 KiB.
The last three samples were identical. The run used one engine and tokenizer
throughout, without recycling or forced garbage collection.

These are functional tests on tiny local fixtures. They do not establish
translation quality, production throughput or peak memory with large models.

## Reproduce the checks

Run from the source root. The model-free tests use only the standard library.
They include deterministic busy-engine, timeout, concurrency, error recovery,
archive validation, segmentation and scoring cases.

```sh
unset PAIRGLOT_EN_DE PAIRGLOT_ES_EN PAIRGLOT_DE_EN
PYTHONPATH=src python -B -m unittest discover -s tests -t . -v
```

For distribution and native checks, use a matching local dependency wheel
directory as described in the [installation instructions](../README.md#install-offline).
The following commands use a Linux shell and uv 0.11.26. The build uses uv's
built-in backend. The archive names stand for local Pairtrain test exports.

```sh
uv build --offline --no-index
python tools/check_dist.py
python -m venv .venv-check
. .venv-check/bin/activate
python -m pip install --no-index --no-cache-dir --find-links=wheelhouse dist/pairglot-0.1.0-py3-none-any.whl
python -m pip check
uv pip compile --offline --no-index --find-links=wheelhouse --only-binary=:all: pyproject.toml
uv pip tree --python .venv-check/bin/python

export PAIRGLOT_EN_DE="$PWD/models/en-de.argosmodel"
export PAIRGLOT_ES_EN="$PWD/models/es-en.argosmodel"
export PAIRGLOT_DE_EN="$PWD/models/de-en.argosmodel"
python -I -B -m unittest discover -s tests -t . -v
python -I -B tools/check_offline.py "$PAIRGLOT_EN_DE"
python -I -B tools/check_offline.py "$PAIRGLOT_DE_EN"
```

The offline check needs Linux with `libseccomp.so.2`. It creates an empty home
and cache, installs a network syscall filter before importing Pairglot, confirms
the filter kills a socket-opening control process, and records Python socket
audit events. The worker inherits the filter. Dependency installation was
tested separately. During a no-index installation, pip 26.1.2's bundled
urllib3 probed local IPv6 support. Installation succeeded with socket
creation denied.

With all three fixtures, Linux sysfs topology, two allowed physical cores and
a pair of allowed sibling threads, **55 tests passed with no skips**. Without
fixtures, 45 tests ran and ten native or placement tests were skipped.
The model-free suite also passed on CPython 3.15.0. Native checks used
CPython 3.14.6 on x86-64 Linux, kernel 7.2.11-300.fc45.x86_64.

- A renamed copy of the archive was deleted after loading. The same engine and
  tokenizer served 1,000 different requests. Unload released both weak
  references. Failed reload of the missing file left the direction absent.
  Restoring and reloading the archive reproduced the text and score within
  `1e-6` in the same process.
- English → German and German → English stayed independently usable when
  the opposite direction was unloaded. The real Spanish → English → German
  result matched the composition of two
  direct calls, including both scores. A repackaged fixture checked separate
  vocabulary files and forced-prefix scoring against native log probabilities.
  An in-memory SentencePiece tokenizer exercised byte fallback.
- During real translation, every observed worker thread's Linux
  `Cpus_allowed_list` stayed within the requested one- or two-core mask.
  Two logical siblings alone could not supply two cores. The one-thread mode
  preserved the wider parent mask.
- The installed library and persistent worker passed with no socket attempts
  or cache files. The worker recovered from malformed input. EOF and explicit
  close both shut down cleanly.
- The wheel and source distribution matched the public source files. The
  wheel contains only Pairglot, its type marker, metadata and license. No
  weights, corpora or training software are bundled.

## Independent exporter comparison

For this optional comparison only, set `PAIRTRAIN_ROOT` to a local Pairtrain
checkout containing exported demo runs. The reference helper reads one
archive at a time. Pairglot itself never imports Pairtrain.

```sh
PYTHONPATH="$PAIRTRAIN_ROOT" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B - <<'PY'
import math
import os
from pathlib import Path
from pairglot import Runtime
from pairtrain.export import translate

paths = sorted((Path(os.environ["PAIRTRAIN_ROOT"]) / "runs").glob("*/dist/en-de-*.argosmodel"))
assert paths
reverse = Path(os.environ["PAIRGLOT_DE_EN"])
paths.append(reverse)
for path in paths:
    if path == reverse:
        lines = ["Das Auto ist rot.", "Der Schlüssel ist blau."]
    else:
        lines = ["The car is red.", "The key is blue."]
    expected = translate(path, lines, threads=1)
    with Runtime(threads=1, split=False) as mt:
        pair = mt.load(path)
        first = mt.translate("\n".join(lines), *pair)
        assert first["text"].splitlines() == expected
        for i in range(25):
            mt.translate(f"{lines[0][:-1]} ax{i:08x}.", *pair)
        assert mt.unload(*pair)
        assert mt.load(path) == pair
        again = mt.translate("\n".join(lines), *pair)
        assert first["text"] == again["text"]
        assert math.isclose(first["score"], again["score"], abs_tol=1e-6)
print(len(paths), "archives passed")
PY
```

All seven English → German exports and one German → English export matched
the exporter on both lines. The smoke fixture returned `Das Auto ist rot.` and
`Der Schlüssel ist blau.`. Other fixtures produced different translations.

## Memory workloads

Each invocation runs in a fresh process with one application thread and
one allowed CPU. The tool pins the process before importing native libraries.
Use the small English → German and Spanish → English fixtures above. For
`PAIRGLOT_LARGER`, use a second English → German export with larger weights.

```sh
python -I -B tools/stress.py "$PAIRGLOT_EN_DE" --case unique --count 100000
python -I -B tools/stress.py "$PAIRGLOT_EN_DE" --case fixed --count 10000
python -I -B tools/stress.py "$PAIRGLOT_EN_DE" --case varying --seed 17 --count 20000
python -I -B tools/stress.py "$PAIRGLOT_EN_DE" --case pivot --other "$PAIRGLOT_ES_EN" --count 100000 --every 5000
python -I -B tools/stress.py "$PAIRGLOT_EN_DE" --case cycles --other "$PAIRGLOT_ES_EN" --count 150
python -I -B tools/stress.py "$PAIRGLOT_LARGER" --case cycles --other "$PAIRGLOT_ES_EN" --count 1000 --every 25
```

The fixed text is `The car is red.`. The distinct workload appends the
successive hexadecimal suffix `ax{i:08x}` before the period. The varying
workload also inserts 0–31 repetitions of `very`. The pivot uses a similarly
numbered Spanish sentence. In each cycle the auxiliary model stays resident
and its output and score are checked after unloading English → German.

The script emits JSON Lines without retaining a history. Each run warms up for
20 requests or cycles before measuring. Current RSS and anonymous memory come
from `/proc/self/smaps_rollup`. The script also records the kernel peak RSS
counter, threads, open descriptors, weakly referenced live objects, and actual
constructor, translation and scoring calls. The final sample follows a short
delay for exiting threads after close.

### Measurements from the installed wheel

The English → German weight files were 1,755,188 and 12,150,987 bytes.
The auxiliary Spanish → English model used 1,756,228 bytes of weights.
All memory values below are KiB. Deltas compare the warm sample with the
last measured request, before closing the runtime. Cycle samples follow
release of the model being cycled. Batch counts include warmup and the
auxiliary model checks. Every translation batch had one scoring batch.

| Workload | Measured requests or cycles | RSS warm → end | RSS change | Anonymous change | RSS after close | Engines built | Scored batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed direct | 10,000 | 57,376 → 57,412 | +36 | +36 | 56,288 | 1 | 10,020 |
| Distinct direct | 100,000 | 57,480 → 57,568 | +88 | +88 | 56,508 | 1 | 100,020 |
| Varying length | 20,000 | 58,084 → 58,464 | +380 | +380 | 57,336 | 1 | 20,020 |
| English pivot | 100,000 | 59,820 → 60,072 | +252 | +252 | 57,696 | 2 | 200,040 |
| Reload smaller fixture | 150 | 59,768 → 59,776 | +8 | +8 | 58,524 | 171 | 341 |
| Reload larger fixture | 1,000 | 71,152 → 74,936 | +3,784 | +3,792 | 73,684 | 1,021 | 2,041 |

Five file descriptors remained open throughout each process. Direct
workloads had two threads and the pivot had three. During repeated reloads,
samples showed two or briefly three threads while a released worker exited.
Each run ended with one thread and zero resident models or live engine and
tokenizer references. The constructor counts matched for engines and tokenizers.

The distinct direct run was flat from sample 80,000 onward, the pivot from
65,000 and the varying workload from 14,000. The larger fixture retained
more memory between reloads. A separate 120-cycle run grew by 3,780 KiB,
prompting the 1,000-cycle check. In the longer run the post-unload RSS
fluctuated, then remained unchanged from cycle 700 through 1,000. The
auxiliary model kept producing the same text and score after every unload.
These observations support reuse on the tested workloads. They do not
guarantee an immediate RSS drop or rule out growth with other workloads.

## Runtime dependencies

There are two direct dependencies. The local binary-only resolution contained
four packages excluding Pairglot and installation tools.

```text
pairglot 0.1.0
├── ctranslate2 4.9.5
│   ├── numpy 2.6.0
│   └── pyyaml 6.0.5
└── sentencepiece 0.2.3
```
