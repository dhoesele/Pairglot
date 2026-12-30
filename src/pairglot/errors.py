"""Errors raised by Pairglot. Messages omit request contents."""


class PairglotError(Exception):
    """Base class for runtime and model failures."""


class RuntimeClosed(PairglotError):
    """The runtime has been closed."""


class ModelConflict(PairglotError):
    """A different archive already supplies this direction."""


class InvalidPackage(PairglotError):
    """The archive or its contents are invalid."""


class UnsupportedPackage(InvalidPackage):
    """The package needs an unsupported model or tokenizer."""


class RouteUnavailable(PairglotError):
    """The loaded directions cannot serve this request."""


class TranslationError(PairglotError):
    """A segment could not be translated and scored completely."""
