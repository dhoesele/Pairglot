# Verifying Pairglot

With default splitting, one English → German model served 100,000 distinct
scored requests after warmup. RSS grew by 64 KiB. A separate splitter run
processed 8,192,000 unique words. RSS grew by 32 MiB and the live vocabulary
stayed at 262 lexemes. Neither run recycled the process or forced collection.

These are functional tests on tiny local fixtures. They do not establish
translation quality, production throughput or peak memory with large models.

## Reproduce the checks

Run from the source root. The model-free tests use only the standard library.
They include deterministic busy-engine, timeout, concurrency, error recovery,
archive validation, segmentation and scoring cases. The archive checks
include ZIP64 with a maximum-length comment and oversized or inconsistent
directories rejected before `ZipFile` runs. Worker tests cover bounded
line reads, recovery after an oversized request and model root restrictions.

```sh
unset PAIRGLOT_EN_DE PAIRGLOT_ES_EN PAIRGLOT_DE_EN
PYTHONPATH=src python -B -m unittest discover -s tests -t . -v
```

The standard-library stand-ins supply explicit sentence offsets. With spaCy
and `xx_sent_ud_sm` installed, `tests/test_splitter.py` also exercises real
multilingual boundaries and checks for retained lexemes and strings.
With the optional `bpe` extra installed, `tests/test_bpe.py` also checks
Sacremoses punctuation, escaping and reconstruction in four directions.
The SentencePiece byte fallback and residual boundary test trains a tiny
character tokenizer in memory and needs no translation archive.

For distribution and native checks, use Python 3.13 or later. Prepare the
dependency wheels and the separately verified `splitter/xx_sent_ud_sm`
wheel as described in the [installation instructions](../README.md#install-offline).
The following commands use a Linux shell and uv 0.11.26. The build uses uv's
built-in backend. The archive names stand for local Pairtrain test exports.

```sh
uv build --offline --no-index
python tools/check_dist.py
python -m venv .venv-check
. .venv-check/bin/activate
# Install verified dependencies and the Pairglot wheel just built from source.
(
  cd wheelhouse &&
  sha256sum --strict -c SHA256SUMS &&
  awk '$2 !~ /^pairglot-/ {print "./" $2 " --hash=sha256:" $1}' SHA256SUMS |
    python -m pip install --no-index --no-cache-dir --only-binary=:all: --require-hashes -r /dev/stdin
) &&
python -m pip install --no-index --no-deps dist/pairglot-0.1.0-py3-none-any.whl &&
python -m pip install --no-index --no-deps splitter/xx_sent_ud_sm-3.8.0-py3-none-any.whl &&
python -m pip check
uv pip compile --offline --no-index --find-links=wheelhouse --only-binary=:all: pyproject.toml
uv pip tree --python .venv-check/bin/python

# Set only the paths for available local fixtures.
export PAIRGLOT_EN_DE="$PWD/models/en-de.argosmodel"
export PAIRGLOT_ES_EN="$PWD/models/es-en.argosmodel"
export PAIRGLOT_DE_EN="$PWD/models/de-en.argosmodel"
python -I -B -m unittest discover -s tests -t . -v
python -I -B tools/check_offline.py "$PAIRGLOT_EN_DE"
python -I -B tools/check_offline.py "$PAIRGLOT_DE_EN"
```

The offline check needs Linux with `libseccomp.so.2`. It creates an empty home
and cache, installs a network syscall filter before importing Pairglot, confirms
the filter kills separate control processes for `socket`, `io_uring_setup`,
`io_uring_enter` and `io_uring_register`, and records Python socket audit
events. The worker inherits the filter and loads from a restricted model
root. The filter only covers the tested syscall paths. Use OS isolation
for deployment. Dependency installation was tested separately.
During a no-index installation, pip 26.1.2's bundled
urllib3 probed local IPv6 support. Installation succeeded with socket
creation denied.

When spaCy imports urllib3, it can also probe IPv6 support. The filter
denies IPv6 socket creation with `EPERM` and verifies that denial separately.
It still terminates other socket creation and connection attempts. The
library audit allows at most one denied IPv6 stream socket probe. Both worker
modes are checked against their library results across malformed input,
unload and reload. The check fails if the empty home or cache gains any files.
An environment that kills the process on every `socket` syscall will also
kill this import probe before the worker can translate.

## BPE and sentence boundaries

The loader checks both tokenizer formats. Tests cover overlapping pairs,
duplicate ranks, word-final merges, Unicode, missing dependencies, invalid
rules, scoring before detokenization, mixed-tokenizer routes and release.
The real splitter test keeps `Meinen Sie die Dr. Karl-Renner-Straße?`
together and still splits before a following `Wo genau?`.

To check a local German → French BPE archive with the installed wheel and
the `bpe` extra, set `PAIRGLOT_DE_FR` to its path and run the offline check.

```sh
python -I -B tools/check_offline.py "$PAIRGLOT_DE_FR"
```

In a separate comparison against the local Argos tokenizer at `5d65831`,
three generated sets of version 0.2 rules and 512 synthetic inputs per
direction gave 6,144 matching token lists and reconstructions across
German → French, German → Dutch, Swedish → English and English → Swedish.
The comparison ran outside Pairglot. The migration archives and their
application-specific test set were unavailable.

On CPython 3.13.5 and 3.14.6 the installed wheel passed the offline library
and worker checks with a temporary BPE fixture built from tiny CTranslate2
test weights and synthetic vocabularies. On CPython 3.13.14, 10,000 distinct
presegmented requests with that fixture used 81,488 KiB RSS at warmup and
at the last sample. A separate 250-cycle run with spaCy kept a SentencePiece
direction usable while loading and unloading the BPE direction. Both runs
ended with zero live engine and tokenizer references.

## Splitter verification

The wheel, source distribution and `pyproject.toml` agree on Python
`>=3.13`, the four core dependency ranges and the optional `bpe` extra.
On x86-64 Linux, the installed
wheel and offline worker passed with CPython 3.13.14, 3.14.6 and 3.15.0.
Python 3.13 checks covered spaCy 3.8.14 and 3.8.21 with preshed 3.0.16.
Before installing `xx_sent_ud_sm`, the default worker returned a recoverable
`TranslationError` naming the model and the presegmented worker translated.

The reference was a separate `spacy.load("xx_sent_ud_sm", exclude=["parser"])`
with `sentencizer` appended after `senter`. On 192 fresh inputs across 24
languages, the segments sent to the tokenizer matched the reference's
nonblank, stripped sentence texts. The checks covered 216 nonblank lines
and 407 sentences, including punctuation, quotes, tabs, leading spaces and
Unicode line breaks. Translation stand-ins verified whitespace restoration
and reuse of the first segmentation on 184 two-step routes.

The exact Argos fork and its prior transcript and synthetic comparison sets
were unavailable. Native tests used the English → German and German →
English exports. The Spanish → English fixture was unavailable, so the
native Spanish → English → German test was skipped. A separate native check
gave a temporary copy of the German → English fixture the source code
`de-AT` and routed it through English to German. The two step scores and
the translated segments matched direct calls with the same boundaries.

## Earlier runtime checks before spaCy

With all three fixtures, Linux sysfs topology, two allowed physical cores and
a pair of allowed sibling threads, **67 tests passed with no skips**. Without
fixtures, 57 tests passed and ten native or placement tests were skipped.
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

### Measurements with the default splitter

On CPython 3.14.6 with spaCy 3.8.21, preshed 3.0.16 and `xx_sent_ud_sm`
3.8.0, the installed wheel used 51,392 KiB RSS after loading the small
English → German model. After 20 warmup requests, RSS was 364,496 KiB.
It reached 364,560 KiB at 100,000 distinct requests and 160,736 KiB after
close. There was one engine, one tokenizer and one translation and scoring
batch per request. All samples after warmup contained 262 live lexemes
and 1,056,115 strings. Use `--presegmented` to measure without spaCy.

To isolate vocabulary growth, run the splitter without a translation engine.
Each nonblank line has its own [spaCy memory zone](https://spacy.io/usage/memory-management).
Only integer character offsets leave the zone. Count live lexemes by iteration
because `len(nlp.vocab)` also counts lexemes removed at zone exit.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -I -B - <<'PY'
from pathlib import Path
from pairglot import pin_cores
from pairglot._inference import _parts, load_splitter

pin_cores(1)
nlp = load_splitter()
for _ in range(20):
    _parts(" ".join(f"pgwarm{j:08x}" for j in range(256)), nlp)

def sample(words):
    lines = Path("/proc/self/smaps_rollup").read_text().splitlines()
    rss = int(next(line.split()[1] for line in lines if line.startswith("Rss:")))
    counts = sum(1 for _ in nlp.vocab), len(nlp.vocab.strings)
    print(words, rss, *counts, flush=True)
    return counts

baseline = sample(0)
for i in range(32000):
    line = " ".join(f"pg{j:08x}" for j in range(256*i, 256*(i+1)))
    assert "".join(_parts(line, nlp)) == line
    if (i+1) % 1000 == 0:
        assert line.split()[0] not in nlp.vocab
        assert line.split()[-1] not in nlp.vocab.strings
        assert sample(256*(i+1)) == baseline
PY
```

Both splitter runs used preshed 3.0.16 and `xx_sent_ud_sm` 3.8.0. RSS
stayed flat from the 768,000-word sample through 8,192,000 words. Live
lexeme and string counts stayed at 262 and 1,056,115. These measurements
depend on the allocator, environment and workload.

| Python | spaCy | Warm RSS (KiB) | Final RSS (KiB) | Change |
| --- | --- | ---: | ---: | ---: |
| 3.13.14 | 3.8.14 | 340,024 | 372,792 | +32 MiB |
| 3.14.6 | 3.8.21 | 344,100 | 376,868 | +32 MiB |

### Earlier measurements before spaCy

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

Pairglot declares CTranslate2, SentencePiece, spaCy and preshed. The memory
runs used CTranslate2 4.9.5, SentencePiece 0.2.3, spaCy 3.8.21, preshed
3.0.16 and NumPy 2.6.0. The separate `xx_sent_ud_sm` 3.8.0 model wheel is
needed for default splitting. Only BPE archives need Sacremoses, tested at
0.1.1. Pairglot needs neither Argos Translate nor pySBD.
