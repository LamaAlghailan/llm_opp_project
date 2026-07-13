"""Custom exceptions for the language model management system."""


class InvalidPromptError(Exception):
    """Raised when a prompt passed to a model is invalid.

    A prompt is considered invalid if it is not a string, is empty,
    or contains only whitespace.
    """
    pass
