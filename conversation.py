"""Conversation class: manages a chat session between a user and one language model."""

from typing import Dict, List

from models import LanguageModel
from exceptions import InvalidPromptError


class Conversation:
    """Tracks the back-and-forth message history between a user and a model."""

    def __init__(self, conversation_id: int, model: LanguageModel) -> None:
        """Create a conversation.

        Args:
            conversation_id: Unique identifier for this conversation.
            model: The LanguageModel instance this conversation talks to.
        """
        self.conversation_id = conversation_id
        self.model = model
        self.messages: List[Dict[str, str]] = []

    def send_message(self, prompt: str) -> str:
        """Send `prompt` to the model, record both sides of the exchange, return the response.

        Args:
            prompt: The user's message.

        Returns:
            The model's response.

        Raises:
            InvalidPromptError: If `prompt` is not a non-empty string.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidPromptError("Message must be a non-empty string.")

        self.messages.append({"role": "user", "content": prompt})
        response = self.model.generate_response(prompt)
        self.messages.append({"role": "assistant", "content": response})
        return response

    def display_history(self) -> None:
        """Print the full conversation history."""
        print(f"Conversation ID: {self.conversation_id}")
        for i, message in enumerate(self.messages, start=1):
            print(f"{i}. {message['role']}: {message['content']}")
