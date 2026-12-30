"""Short-lived request data, segmentation and model scoring."""

import math
import re

from ._validation import valid_text
from .errors import TranslationError

_NEWLINE = r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]"
_LINES = re.compile(rf"({_NEWLINE})")
_SENTENCES = re.compile(rf"({_NEWLINE}|(?<=[.!?])\s+|(?<=[。！？])\s*)")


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
    if tokens[:len(prefix)] != prefix or model.eos in tokens[:-1]:
        raise TranslationError("Unexpected target prefix or end token.")

    # score_batch adds EOS and skips the forced prefix via offset.
    (scored,) = model.engine.score_batch(
        [source], [tokens[:-1]], offset=len(prefix), max_input_length=0
    )
    expected = tokens[len(prefix):]
    log_probs = scored.log_probs
    if scored.tokens != expected or len(log_probs) != len(expected):
        raise TranslationError("Scored tokens do not match the generated output.")
    if not all(type(p) in (float, int) and math.isfinite(p) and p <= 0 for p in log_probs):
        raise TranslationError("Invalid token log probabilities.")
    text = model.tokenizer.decode_pieces(expected[:-1])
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


def translate_steps(text, route, models, split):
    parts = (_SENTENCES if split else _LINES).split(text)
    segments = [part.strip() for part in parts if part and not part.isspace()]
    scores = []
    for pair in zip(route, route[1:]):
        try:
            segments, score = _step(models[pair], segments)
        except TranslationError:
            raise
        except Exception:
            # Native exceptions may contain the input or generated pieces.
            raise TranslationError(
                "Could not encode, translate, score or decode the segment."
            ) from None
        scores.append(score)

    translated = iter(segments)
    for i, part in enumerate(parts):
        if body := part.strip():
            parts[i] = part.replace(body, next(translated), 1)
    return dict(text="".join(parts), score=min(scores), route=route, step_scores=scores)
