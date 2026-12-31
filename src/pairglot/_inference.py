"""Short-lived request data, segmentation and model scoring."""

import itertools
import math
import re
import unicodedata

from ._validation import valid_text
from .errors import TranslationError

_LINES = re.compile(r"(\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029])")
_HYPHENS = "-\u2010\u2011"  # hyphen-minus, hyphen, non-breaking hyphen


def load_splitter():
    """Load the local multilingual pipeline only when a runtime needs it."""
    try:
        import spacy

        nlp = spacy.load("xx_sent_ud_sm", exclude=["parser"])
        if "senter" not in nlp.pipe_names:
            raise ValueError("Missing trained sentence recognizer.")
        # Keep the trained senter first. The sentencizer fills unset boundaries.
        nlp.add_pipe("sentencizer")
    except Exception:  # noqa: BLE001 - Hide local paths from spaCy loader errors.
        raise TranslationError(
            "Could not load the sentence splitter. Install spaCy and xx_sent_ud_sm 3.8.0 locally."
        ) from None
    return nlp


def _inside_hyphenated_word(line, boundary):
    # The trained splitter can start a sentence on either side of the hyphen.
    for i in (boundary - 1, boundary):
        if 0 < i < len(line) - 1 and line[i] in _HYPHENS and line[i + 1].isalnum():
            left = i - 1
            # A decomposed accent may separate a letter from its hyphen.
            while left >= 0 and unicodedata.category(line[left]).startswith("M"):
                left -= 1
            return left >= 0 and line[left].isalnum()
    return False


def _parts(text, nlp):
    lines = _LINES.split(text)
    if nlp is None:
        return lines

    parts = []
    for line in lines:
        if not line or line.isspace():
            parts.append(line)
            continue
        try:
            # Only character offsets may outlive the zone, never Docs or Spans.
            with nlp.memory_zone():
                starts = [sent.start_char for sent in nlp(line).sents]
        except Exception:  # noqa: BLE001 - spaCy errors can include the source line.
            raise TranslationError(
                "Could not split a line with xx_sent_ud_sm."
            ) from None
        if not starts:
            raise TranslationError(
                "xx_sent_ud_sm returned no sentences for a nonblank line."
            )

        # Slice up to the next start so even whitespace omitted by spaCy survives.
        start = 0
        for end in starts[1:]:
            if _inside_hyphenated_word(line, end):
                continue
            parts.append(line[start:end])
            start = end
        parts.append(line[start:])
    return parts


def _segment(model, source):
    prefix = model.prefix
    (result,) = model.engine.translate_batch(
        [source],
        target_prefix=[prefix] if prefix else None,
        beam_size=4,
        length_penalty=0.2,
        num_hypotheses=1,
        replace_unknowns=True,
        return_end_token=True,
        max_input_length=0,
        max_decoding_length=model.max_decoding_length,
    )
    tokens = result.hypotheses[0]
    if not tokens or tokens[-1] != model.eos or len(tokens) > model.max_decoding_length:
        raise TranslationError("Incomplete output. Try a shorter segment.")
    if tokens[: len(prefix)] != prefix or model.eos in tokens[:-1]:
        raise TranslationError("Unexpected target prefix or end token.")

    # score_batch adds EOS and skips the forced prefix via offset.
    (scored,) = model.engine.score_batch(
        [source], [tokens[:-1]], offset=len(prefix), max_input_length=0
    )
    expected = tokens[len(prefix) :]
    log_probs = scored.log_probs
    if scored.tokens != expected or len(log_probs) != len(expected):
        raise TranslationError("Scored tokens do not match the generated output.")
    if not all(
        type(p) in (float, int) and math.isfinite(p) and p <= 0 for p in log_probs
    ):
        raise TranslationError("Invalid token log probabilities.")
    text = model.decode(expected[:-1])
    if not valid_text(text) or not text.strip():
        raise TranslationError("The decoder returned an invalid or empty segment.")
    return text.strip(), math.fsum(log_probs), len(log_probs)


def _step(model, segments):
    sources = []
    for segment in segments:
        pieces = model.tokenizer.encode(segment, out_type=str)
        if not pieces or len(pieces) > model.max_input_length:
            raise TranslationError(
                f"Expected 1 to {model.max_input_length} input pieces per segment."
            )
        sources.append(pieces)

    output, sums, count = [], [], 0
    for source in sources:
        text, total, size = _segment(model, source)
        output.append(text)
        sums.append(total)
        count += size
    return output, math.exp(math.fsum(sums) / count)


def translate_steps(text, route, models, nlp):
    parts = _parts(text, nlp)
    segments = [part.strip() for part in parts if part and not part.isspace()]
    scores = []
    for pair in itertools.pairwise(route):
        try:
            segments, score = _step(models[pair], segments)
        except TranslationError:
            raise
        except Exception:  # noqa: BLE001 - Native errors can expose text or tokens.
            raise TranslationError(
                "Could not encode, translate, score or decode the segment."
            ) from None
        scores.append(score)

    translated = iter(segments)
    for i, part in enumerate(parts):
        if body := part.strip():
            parts[i] = part.replace(body, next(translated), 1)
    return {
        "text": "".join(parts),
        "score": min(scores),
        "route": route,
        "step_scores": scores,
    }
