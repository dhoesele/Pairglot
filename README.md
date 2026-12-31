# Pairglot

**TLDR** Pairglot translates plain text offline on the CPU. Load a trusted
local `.argosmodel` once, reuse its engine and tokenizer for as many requests as
you like, then call `unload` when you want to free it. Each translation includes
a numeric model score. You decide what to do with it.

Pairglot reads Pairtrain exports and existing SentencePiece or BPE 0.2
archives directly. Install the optional [`bpe` extra](#install-offline) for
BPE models. Pairglot runs independently of Argos Translate and the training
tools. There is no model index, automatic download, network translation,
telemetry, request cache or automatic eviction.

For default sentence splitting, [install the multilingual spaCy model
offline](#install-the-sentence-model-separately) alongside Pairglot. For
presegmented input, use `Runtime(split=False)` or `pairglot worker --presegmented`.

## Use it in Python

```python
from pathlib import Path
from pairglot import Runtime

archive = Path("models/en-de.argosmodel")
with Runtime(threads=1, via_english=False) as mt:
    pair = mt.load(archive)  # ("en", "de") from metadata
    for text in ("The car is red.", "The key is blue."):
        result = mt.translate(text, *pair)
        print(result["text"], result["score"])

    mt.unload(*pair)
    assert not mt.is_loaded(*pair)
    mt.load(archive)  # fresh engine in the same process
    again = mt.translate("The car is red.", *pair)
```

Keep the runtime alive across requests. All operations on one runtime are
serialized, including route selection, both translation steps and scoring.
Independent runtimes own separate copies of their models.

| Operation | Behavior |
| --- | --- |
| `Runtime(threads=1, via_english=True, split=True)` | Starts empty. Only `load` creates a resident translation direction. |
| `load(path, max_input_length=1024, max_decoding_length=256)` | Eagerly loads one direction. Repeating the original absolute path returns the existing pair, even if the file changed. Aliases that still refer to the same file also reuse it. Unload first to change the file or limits. A different file for a resident pair raises `ModelConflict`. |
| `is_loaded(source, target)`, `loaded_pairs()` | Inspect direct residents. The snapshot is a tuple of pairs in load order. |
| `translate(text, source, target)` | Returns a plain dictionary described by the `Translation` type. A missing route raises `RouteUnavailable`. |
| `unload(source, target)` | Waits for any current request. Returns `True` on release or `False` if absent. A busy engine that stays loaded raises `TimeoutError` and remains available for another unload attempt. |
| `close()` or context exit | Stops new loads and translations and tries every remaining release. A cleanup failure raises an `ExceptionGroup`. Call `close()` again to retry. Successful close is idempotent. |

Unloading drops the native engine, tokenizer and path. A subsequent load
reopens and validates the archive. Failed loads leave other models usable.
Pairglot checks native batch counts and verifies the unloaded state, retrying
for up to one second between native calls. This deadline cannot interrupt a
stalled native call. Allocators may retain reusable pages after release. For
complete address-space reclamation, close a dedicated worker.

## Routes, text and scores

Direct translation always wins. With `via_english=True`, a missing direct
direction can use exactly two loaded directions through `en`. Both must be
resident before any inference starts. Each step uses its own tokenizer.
A direct model error is returned immediately. Unloading a direct model can
make the English route eligible on the next request.

```python
from pairglot import Runtime

with Runtime() as mt:
    mt.load("models/es-en.argosmodel")
    mt.load("models/en-de.argosmodel")
    result = mt.translate("El coche es rojo.", "es", "de")
    print(result["route"], result["step_scores"])
```

An illustrative two-step result, with scores rounded for display, looks like this.

```json
{"text":"Das Auto ist rot.","score":0.9962,"route":["es","en","de"],"step_scores":[0.9962,0.99665]}
```

- Blank input and identical languages preserve the input exactly, even with no
  models loaded. The route is `[source]`, the score is `None` (JSON `null`)
  and `step_scores` is empty.
- By default, Pairglot runs spaCy on each nonblank line before trimming it.
  Every language uses `xx_sent_ud_sm` with the parser excluded and the trained
  `senter` before `sentencizer`. Pairglot ignores sentence starts on either side
  of a hyphen joining letters or digits, keeping names such as
  `Karl-Renner-Straße` together. The first request that needs inference and
  has a valid route loads one pipeline. All directions share it under the
  runtime lock. Unloading the last direction or closing the runtime releases it.
  If the local pipeline is missing, `translate` raises a recoverable
  `TranslationError` naming `xx_sent_ud_sm`. Pairglot never downloads a model
  or substitutes a different splitter.
- Use `split=False` for one segment per nonblank line without importing spaCy.
  Both modes preserve line endings (including CRLF and Unicode separators),
  blank lines, margins and whitespace between segments. Tokenizers may
  normalize whitespace inside a segment. Each step turns residual SentencePiece
  word boundaries (`▁`) into spaces after decoding and preserves ordinary
  underscores. BPE joins pieces marked with `@@` before detokenization.
  A pivot passes decoded text to the next model and keeps the original
  sentence boundaries for both steps.

### Choosing segment lengths

Keep source segments within the range of lengths the model saw during training.
Quality can drop on much longer sentences. If training capped sentences at
256 characters, aim for 256 characters or fewer and split longer sentences
at natural breaks.

Check the training units. Pairglot's `max_input_length` counts SentencePiece
or BPE tokens, so there is no fixed conversion from characters. For example,
Pairtrain's `max_length=256` includes two special tokens, leaving up to 254
source pieces. Use `mt.load(archive, max_input_length=254)` to match that limit.

The defaults allow 1,024 source pieces per segment and 256 output decoding
steps including any prefix and end token. Use integers from 1 to 100,000
for `max_input_length` and 1 to 10,000 for `max_decoding_length`. Invalid
settings raise `ValueError`.

Pairglot never truncates or splits a segment further to fit the limit.
An oversized segment, incomplete output, failed decode or invalid score
raises `TranslationError` for the whole request. The model stays loaded.

### Scores

Each step selects one hypothesis with beam size 4, length penalty 0.2 and
unknown-token replacement. A second pass uses CTranslate2's `score_batch` on
the selected pieces. Pairglot checks token alignment, skips the forced prefix
and counts one end token per segment. The step score is
`exp(sum(log_probs) / token_count)` across **all** its segments. A longer
segment therefore contributes in proportion to its number of scored tokens.
Scoring uses the original pieces, including any continuation markers.
Repeating a segment with the same token probabilities leaves the score
unchanged.

The direct score is the step score. For an English pivot the overall score is
the smaller of the two, with both returned in route order. Values range from
0 to 1. They measure how confidently the model predicted the selected tokens.
They do not estimate the probability that a translation is correct. Scores can
have different distributions across models. Pairglot returns even very low scores
without thresholds, flags, retries or quality decisions.

## Persistent command

Run `pairglot worker --threads 1` or `python -m pairglot worker --threads 1`.
Send one UTF-8 JSON object per line on stdin. The worker flushes one JSON reply
per line on stdout. Encode line breaks in `text` with JSON escapes.

The **16 MiB limit** covers the entire encoded JSON request including its line
ending (the worker translates one sentence at a time by default or one nonblank
line at a time with `--presegmented`). The worker discards longer JSON lines
through the next newline or EOF and sends one `InvalidRequest` reply per line.

Keep paragraph breaks in long documents. By default, spaCy reads each nonblank
line of `text` in full before splitting it into sentences. The tested pipeline
has a limit of 1,000,000 characters per line. Both modes enforce the model's
[per-segment limits](#choosing-segment-lengths).

```jsonl
{"op":"load","path":"models/en-de.argosmodel"}
{"op":"loaded_pairs"}
{"op":"is_loaded","source":"en","target":"de"}
{"op":"translate","source":"en","target":"de","text":"The car is red.\nThe key is blue."}
{"op":"unload","source":"en","target":"de"}
{"op":"load","path":"models/en-de.argosmodel","max_input_length":512,"max_decoding_length":256}
{"op":"close"}
```

Success replies have the form `{"ok":true,"result":["en","de"]}` for a load.
For translation, `result` is the same four-field dictionary as in Python.
Inspection and unload return the corresponding Python values as JSON. Close
returns `null` and exits. EOF also releases all residents.

A recoverable error produces a reply such as
`{"ok":false,"error":{"code":"RouteUnavailable","message":"No loaded route for this direction."}}`.
The next line can use the same models. Other codes include `InvalidRequest`,
`ModelNotFound`, `InvalidPackage`, `UnsupportedPackage`, `ModelConflict`,
`TranslationError`, `TimeoutError`, `RuntimeClosed`, `CleanupError`, `IOError`
and `InternalError`. Startup and shutdown diagnostics go to stderr.
The worker uses the same multilingual splitter by default. Use `--direct-only`
to disable pivoting and `--presegmented` to skip spaCy and translate by line.

By default the worker trusts its parent to choose any local model path. To
restrict loads, run `pairglot worker --model-root /srv/models` and send a path
such as `en-de.argosmodel` relative to that directory. Absolute paths under
the resolved root also work. The worker rejects `..` components, missing
paths and symlinks that lead outside the root with `InvalidRequest`. The
directory must exist at startup. Keep it read-only to untrusted users so
they cannot replace a file or directory between validation and opening.

## CPU budget and placement

- `threads=N` or `--threads N` configures one CTranslate2 worker per model
  and N intra-operation threads. Use an integer from 1 to 256.
  Inactive models may have waiting threads.
  The OS can schedule inference on any allowed CPU.
- `pairglot worker --cores 2` also applies Linux affinity before native
  imports. It selects one allowed logical CPU from each of two distinct
  physical cores using sysfs sibling lists, checks the resulting mask and
  sets the inference budget to two. Choose 1 to 256 available cores. Missing
  topology, unsupported platforms and impossible counts fail at startup.

For a dedicated Linux Python process, call `from pairglot import pin_cores`
and then `pin_cores(2)` **before** numerical imports or starting other
threads. Construct `Runtime(threads=2)` afterwards. This explicit helper
changes affinity and clears inherited OpenMP binding settings. Importing
Pairglot and creating a runtime leave the host's environment and affinity
alone. Use an OS-managed CPU set when external enforcement is required.

## Install offline

**Pairglot requires Python 3.13 or later.** Use compatible CTranslate2,
SentencePiece, spaCy and preshed wheels. The `preshed>=3.0.16` minimum
matters for memory use when processing many unique words in spaCy memory zones.
In a [local measurement](docs/verification.md#measurements-with-the-default-splitter),
the first translations with spaCy added about 306 MiB of RSS to a process
that already held an English → German model.

On a trusted preparation machine matching the target OS, architecture and
Python version, build the project and collect wheels in an empty `wheelhouse`.
These Linux shell commands use GNU `sha256sum` and `awk`.

```sh
uv build &&
python -m pip download --only-binary=:all: --dest wheelhouse dist/pairglot-0.1.0-py3-none-any.whl &&
(cd wheelhouse && sha256sum -- *.whl > SHA256SUMS)
```

For BPE archives, use `'dist/pairglot-0.1.0-py3-none-any.whl[bpe]'` as the
wheel argument to `pip download` above. This also collects Sacremoses and its
dependencies before hashing. Only a BPE load imports Sacremoses. If it is
missing, `load` raises `UnsupportedPackage` and existing directions stay usable.

Copy only the listed wheels and your own model archives to the disconnected
machine. Obtain `wheelhouse/SHA256SUMS` through a trusted channel. Repacked
wheels need hashes for the exact local copies. In a fresh virtual environment,
check the wheels and pass only the listed files and hashes to pip.

```sh
(
  cd wheelhouse &&
  sha256sum --strict -c SHA256SUMS &&
  awk '{print "./" $2 " --hash=sha256:" $1}' SHA256SUMS |
    python -m pip install --no-index --no-cache-dir --only-binary=:all: --require-hashes -r /dev/stdin
) &&
python -m pip check
```

### Install the sentence model separately

The Pairglot wheel and the translation archives do not include
[`xx_sent_ud_sm` 3.8.0](https://github.com/explosion/spacy-models/releases/tag/xx_sent_ud_sm-3.8.0).
For default splitting, obtain the model wheel on the preparation machine.
You can skip this step if you always use presegmented input.

```sh
python -m pip download --only-binary=:all: --no-deps --dest splitter \
  https://github.com/explosion/spacy-models/releases/download/xx_sent_ud_sm-3.8.0/xx_sent_ud_sm-3.8.0-py3-none-any.whl
```

Copy the `splitter` directory to the disconnected machine. Verify the
release checksum and install the model into the same environment as Pairglot.

```sh
(
  cd splitter &&
  echo '1b5fb9321723b395f76458d2a13b7a3673c537eb58c0a9df3778f4e0950180b4  xx_sent_ud_sm-3.8.0-py3-none-any.whl' | sha256sum --strict -c - &&
  python -m pip install --no-index --no-cache-dir --no-deps ./xx_sent_ud_sm-3.8.0-py3-none-any.whl
) &&
python -m pip check
```

## Package format and trust

Use **trusted local archives**. Native parsers process the tokenizer and
weights. Pairglot validates structure and limits but does not authenticate
models. A supported ZIP has one top-level directory containing these files.

```text
metadata.json
sentencepiece.model
model/config.json
model/model.bin
model/shared_vocabulary.json
```

Separate `model/source_vocabulary.json` and `model/target_vocabulary.json`
can replace the shared vocabulary. Vocabularies are JSON arrays of strings.
Metadata gives distinct `from_code` and `to_code` values, an optional
`type` of `translate` and an optional single-token `target_prefix`.
Codes are case-insensitive in archives and requests. Returned pairs and
routes use lowercase, so `EN` becomes `en` and `pt-BR` becomes `pt-br`.
Hyphens and underscores remain distinct. Bundled NLP pipelines, metadata
links and unrelated files are ignored.

`bpe.model` can replace `sentencepiece.model`. If both are present,
SentencePiece takes precedence. The BPE file is UTF-8 with a `#version: 0.2`
header followed by pairs of symbols, one merge per line in rank order.
Sacremoses normalizes punctuation and tokenizes in the source language,
then detokenizes in the target language. Each resident BPE model holds its
own merge table and keeps no cache of input words.

Use a single-disk ZIP or ZIP64 archive with standard fixed-size end records.
Before opening the ZIP, Pairglot checks the file size (5 GiB plus 64 MiB of
overhead), central directory (1 MiB) and entry count (1,024). Required
entries use stored or deflated ZIP compression. The uncompressed limits are
5 GiB in total, 4 GiB for weights, 64 MiB per
vocabulary or tokenizer, 1 MiB for configuration and 64 KiB for metadata.
Pairglot streams weights into a private temporary directory with only the
named CTranslate2 files. Allow space for them in the system temporary
directory. The ZIP is closed and the directory removed before `load` returns.
Translation needs no further archive access.

For a service, run the worker as an unprivileged user in a separate container
with networking disabled, a read-only model mount, a private size-limited
temporary directory and CPU, memory and process limits. Give the worker
`--model-root` pointing at the mount. Let a trusted parent select approved
models, set request deadlines and terminate a stalled worker. Archive and
request limits alone cannot bound native parser memory or inference time.

See [verification](docs/verification.md) for reproducible tests, memory
measurements, dependency versions and limits of the evidence.

## License

Pairglot is available under the [MIT license](LICENSE). CTranslate2 (MIT) and
SentencePiece (Apache-2.0) keep their own licenses. Models and training data
have separate redistribution terms. Neither is included.

Pairglot is an independent project.
It is not affiliated with Argos Translate or endorsed by it.
