"""A minimal tokenizer used to estimate token counts for prompts."""


class Tokenizer:
    """Splits text on whitespace and treats each resulting word as one token."""

    def __init__(self) -> None:
        pass

    def count_tokens(self, text: str) -> int:
        """Count the number of whitespace-separated tokens in `text`.

        Args:
            text: The text to tokenize.

        Returns:
            The number of tokens (words) found in `text`.
        """
        return len(text.split())
