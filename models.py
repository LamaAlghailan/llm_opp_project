"""Language model classes: the abstract base class and its concrete subclasses."""

from abc import ABC, abstractmethod
from enum import Enum

from tokenizer import Tokenizer
from pricing import PricingPlan
from exceptions import InvalidPromptError


class ModelType(Enum):
    """Distinguishes chat models from embedding models."""
    CHAT = "chat"
    EMBEDDING = "embedding"


class LoggingMixin:
    """Mixin that adds a simple logging capability to any class that uses it."""

    def log(self, message: str) -> None:
        """Print a log line prefixed with [LOG]."""
        print(f"[LOG] {message}")


class LanguageModel(ABC):
    """Abstract base class for all language models.

    Cannot be instantiated directly because `generate_response` is abstract.
    """

    total_models: int = 0  # Class attribute: tracks how many models have been created

    def __init__(
        self,
        model_name: str,
        provider: str,
        max_tokens: int,
        temperature: float,
        pricing_plan: PricingPlan,
    ) -> None:
        """Create a language model.

        Args:
            model_name: Display name of the model.
            provider: The organization/provider of the model.
            max_tokens: Maximum tokens this model supports.
            temperature: Sampling temperature (0.0 to 2.0), validated via property.
            pricing_plan: A PricingPlan object (aggregation -- the plan outlives the model).
        """
        self.model_name = model_name
        self.provider = provider
        self.__max_tokens = max_tokens
        self.temperature = temperature  # goes through the @temperature.setter below
        self.pricing_plan = pricing_plan  # aggregation
        self.tokenizer = Tokenizer()  # composition: owned and created by this object
        self.model_type = ModelType.CHAT  # default; EmbeddingModel overrides this
        self.__is_active = True
        LanguageModel.total_models += 1

    # ---------------- Encapsulation / properties ----------------

    @property
    def max_tokens(self) -> int:
        """Read-only access to the private __max_tokens attribute."""
        return self.__max_tokens

    @property
    def temperature(self) -> float:
        return self.__temperature

    @temperature.setter
    def temperature(self, value: float) -> None:
        if not self.validate_temperature(value):
            raise ValueError("Temperature must be between 0.0 and 2.0.")
        self.__temperature = value

    @staticmethod
    def validate_temperature(temperature: float) -> bool:
        """Return True if `temperature` is within the allowed range [0.0, 2.0]."""
        return 0.0 <= temperature <= 2.0

    @property
    def is_active(self) -> bool:
        """Whether this model is currently active and eligible for selection."""
        return self.__is_active

    @is_active.setter
    def is_active(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("is_active must be a boolean (True or False).")
        self.__is_active = value

    # ---------------- Shared behavior ----------------

    def display_info(self) -> None:
        """Print the model's key attributes."""
        print(f"Model Name: {self.model_name}")
        print(f"Provider: {self.provider}")
        print(f"Max Tokens: {self.max_tokens}")
        print(f"Temperature: {self.temperature}")

    @staticmethod
    def validate_prompt(prompt) -> None:
        """Raise InvalidPromptError if `prompt` is not a non-blank string.

        Shared by every subclass's generate_response() to avoid duplicated
        validation logic (project rule: avoid duplicated code between children).
        """
        if not isinstance(prompt, str):
            raise InvalidPromptError("Prompt must be of type str.")
        if prompt.strip() == "":
            raise InvalidPromptError("Prompt cannot be empty or contain only spaces.")

    def calculate_request_cost(self, prompt: str) -> float:
        """Count tokens in `prompt`, price them via the pricing plan, and display the cost.

        Args:
            prompt: The prompt to price.

        Returns:
            The calculated cost as a float.
        """
        self.validate_prompt(prompt)
        num_tokens = self.tokenizer.count_tokens(prompt)
        cost = self.pricing_plan.calculate_cost(num_tokens)
        print(f"Request cost: ${cost:.4f}")
        return cost

    @classmethod
    def get_total_models(cls) -> int:
        """Return the total number of LanguageModel instances created."""
        return cls.total_models

    @abstractmethod
    def generate_response(self, prompt: str):
        """Subclasses must implement their own response generation."""
        raise NotImplementedError

    # ---------------- Magic methods ----------------

    def __str__(self) -> str:
        return f"{self.model_name} by {self.provider}"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model_name='{self.model_name}', provider='{self.provider}')"

    def __len__(self) -> int:
        return self.__max_tokens

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LanguageModel):
            return NotImplemented
        return self.model_name == other.model_name and self.provider == other.provider


class GPTModel(LanguageModel, LoggingMixin):
    """A simulated GPT-style chat model. Multiple inheritance: LanguageModel + LoggingMixin."""

    def __init__(
        self,
        model_name: str,
        provider: str,
        max_tokens: int,
        temperature: float,
        api_key: str,
        pricing_plan: PricingPlan,
    ) -> None:
        super().__init__(model_name, provider, max_tokens, temperature, pricing_plan)
        self.api_key = api_key

    def generate_response(self, prompt: str) -> str:
        """Return a simulated GPT response to `prompt`."""
        self.validate_prompt(prompt)
        self.log(f"Sending request to {self.model_name}")
        num_tokens = self.tokenizer.count_tokens(prompt)
        print(f"Input tokens: {num_tokens}")
        return f"GPT API response to: {prompt}"


class LlamaModel(LanguageModel, LoggingMixin):
    """A simulated local LLaMA-style chat model."""

    def __init__(
        self,
        model_name: str,
        provider: str,
        max_tokens: int,
        temperature: float,
        model_path: str,
        quantization: str,
        pricing_plan: PricingPlan,
    ) -> None:
        super().__init__(model_name, provider, max_tokens, temperature, pricing_plan)
        self.model_path = model_path
        self.quantization = quantization

    def generate_response(self, prompt: str) -> str:
        """Return a simulated local LLaMA response to `prompt`."""
        self.validate_prompt(prompt)
        self.log(f"Sending request to {self.model_name}")
        num_tokens = self.tokenizer.count_tokens(prompt)
        print(f"Input tokens: {num_tokens}")
        return f"Local Llama response to: {prompt}"


class EmbeddingModel(LanguageModel, LoggingMixin):
    """A simulated embedding model that returns a fixed embedding vector (Optional Challenge)."""

    def __init__(
        self,
        model_name: str,
        provider: str,
        max_tokens: int,
        temperature: float,
        pricing_plan: PricingPlan,
    ) -> None:
        super().__init__(model_name, provider, max_tokens, temperature, pricing_plan)
        self.model_type = ModelType.EMBEDDING
        self.embedding_vector = [0.12, 0.45, 0.88, 0.31]

    def generate_response(self, prompt: str) -> list:
        """Return a simulated embedding vector for `prompt`."""
        self.validate_prompt(prompt)
        self.log(f"Sending embedding request to {self.model_name}")
        return self.embedding_vector
