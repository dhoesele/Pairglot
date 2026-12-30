# Pairglot

**TLDR** Pairglot translates plain text offline on the CPU. Load a trusted
local `.argosmodel` once, reuse its engine and tokenizer for as many requests as
you like, then call `unload` when you want to free it. Each translation includes
a numeric model score. You decide what to do with it.

Pairglot reads Pairtrain exports directly. It runs independently of Argos
Translate and the training tools. There is no model index, automatic download,
network translation, telemetry, request cache or automatic eviction.

## Use it in Python

```python
from pathlib import Path
from pairglot import Runtime

archive = Path("models/en-de.argosmodel")
with Runtime(threads=1, via_english=False) as mt:
    pair = mt.load(archive)                  # ("en", "de") from metadata
    for text in ("The car is red.", "The key is blue."):
        result = mt.translate(text, *pair)
        print(result["text"], result["score"])

    mt.unload(*pair)
    assert not mt.is_loaded(*pair)
    mt.load(archive)                         # fresh engine in the same process
    again = mt.translate("The car is red.", *pair)
```

Keep the runtime alive across requests. All operations on one runtime are
serialized, including route selection, both translation steps and scoring.
Independent runtimes own separate copies of their models.

| Operation | Behavior |
| --- | --- |
| `Runtime(threads=1, via_english=True, split=True)` | Starts empty. Only `load` creates a resident model. |
| `load(path, max_input_length=1024, max_decoding_length=256)` | Eagerly loads one direction. Repeating the same absolute path returns the existing pair, even if the file changed. Unload first to change the file or limits. A different path for a resident pair raises `ModelConflict`. |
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
- The default splitter uses line breaks, `. ! ?` followed by whitespace, and
  `。！？` with or without whitespace. Abbreviations, decimal punctuation and
  quotes can confuse it. Use `split=False` for one segment per line. Both modes
  preserve line endings, blank lines, margins and separator whitespace. SentencePiece
  may normalize whitespace inside a segment. A pivot keeps the original boundaries.
- Set per-model limits on `load` to suit the model. The defaults allow 1,024
  source pieces per segment and 256 decoding steps including any prefix and
  end token. An oversized input, incomplete output, failed decode or invalid
  score raises `TranslationError` for the whole request. The model stays loaded.

Each step selects one hypothesis with beam size 4, length penalty 0.2 and
unknown-token replacement. A second pass uses CTranslate2's `score_batch` on
the selected pieces. Pairglot checks token alignment, skips the forced prefix
and counts one end token per segment. The step score is
`exp(sum(log_probs) / token_count)` across **all** its segments. A longer
segment therefore contributes in proportion to its number of scored tokens.

The direct score is the step score. For an English pivot the overall score is
the smaller of the two, with both returned in route order. Values range from
0 to 1. A high value can accompany a wrong translation, and scores can have
different distributions across models. Pairglot returns even very low scores
without thresholds, flags, retries or quality decisions.

## Persistent command

Run `pairglot worker --threads 1` or `python -m pairglot worker --threads 1`.
Send one UTF-8 JSON object per line on stdin. The worker flushes one JSON reply
per line on stdout. Encode line breaks in text with JSON escapes.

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
Use `--direct-only` to disable pivoting and `--presegmented` for line splitting.

## CPU budget and placement

- `threads=N` or `--threads N` configures one CTranslate2 worker per model
  and N intra-operation threads. Inactive models may have waiting threads.
  The OS can schedule inference on any allowed CPU.
- `pairglot worker --cores 2` also applies Linux affinity before native
  imports. It selects one allowed logical CPU from each of two distinct
  physical cores using sysfs sibling lists, checks the resulting mask and
  sets the inference budget to two. Use any positive available count. Missing
  topology, unsupported platforms and impossible counts fail at startup.

For a dedicated Linux Python process, call `from pairglot import pin_cores`
and then `pin_cores(2)` **before** numerical imports or starting other
threads. Construct `Runtime(threads=2)` afterwards. This explicit helper
changes affinity and clears inherited OpenMP binding settings. Importing
Pairglot and creating a runtime leave the host's environment and affinity
alone. Use an OS-managed CPU set when external enforcement is required.

## Install offline

Use Python 3.11 or later with compatible CTranslate2 and SentencePiece wheels.
On a connected preparation machine matching the target OS, architecture and
Python version, build the local project and collect its dependency wheels.

```sh
uv build
python -m pip download --only-binary=:all: --dest wheelhouse dist/pairglot-0.1.0-py3-none-any.whl
```

Copy the wheel directory and your own model archives to the disconnected
machine. In a fresh virtual environment, install from that directory.

```sh
python -m pip install --no-index --find-links=wheelhouse pairglot==0.1.0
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
Use exact language codes such as `en`, `de` or `pt-BR`. Legacy BPE-only
packages and bundled NLP pipelines are unsupported. Metadata links and
unrelated files are ignored.

Required entries use stored or deflated ZIP compression. Limits are 1,024
entries and 5 GiB uncompressed in total, 4 GiB for weights, 64 MiB per
vocabulary or tokenizer, 1 MiB for configuration and 64 KiB for metadata.
Pairglot streams weights into a private temporary directory with only the
named CTranslate2 files. Allow space for them in the system temporary
directory. The ZIP is closed and the directory removed before `load` returns.
Translation needs no further archive access.

See [verification](docs/verification.md) for reproducible tests, memory
measurements, dependency versions and limits of the evidence.

## License

Pairglot is available under the [MIT license](LICENSE). CTranslate2 (MIT) and
SentencePiece (Apache-2.0) keep their own licenses. Models and training data
have separate redistribution terms. Neither is included.

Pairglot is an independent project.
It is not affiliated with Argos Translate or endorsed by it.
