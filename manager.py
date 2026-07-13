"""ModelManager: keeps track of and selects from a collection of language models."""

from typing import Dict

from models import LanguageModel, ModelType


class ModelManager:
    """Manages a collection of LanguageModel objects, keyed by model_name."""

    def __init__(self) -> None:
        self.models: Dict[str, LanguageModel] = {}

    def add_model(self, model: LanguageModel) -> None:
        """Add `model` to the collection, keyed by its model_name."""
        if not isinstance(model, LanguageModel):
            raise TypeError("Only instances of LanguageModel (or its subclasses) can be added.")
        self.models[model.model_name] = model

    def remove_model(self, model_name: str) -> None:
        """Remove the model named `model_name` from the collection."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found in the manager.")
        del self.models[model_name]

    def get_model(self, model_name: str) -> LanguageModel:
        """Return the model named `model_name`."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found in the manager.")
        return self.models[model_name]

    def list_models(self) -> None:
        """Print the name of every managed model."""
        for model in self.models.values():
            print(model.model_name)

    def list_chat_models(self) -> None:
        """Print the name of every managed chat model."""
        for model in self.models.values():
            if model.model_type == ModelType.CHAT:
                print(model.model_name)

    def list_embedding_models(self) -> None:
        """Print the name of every managed embedding model."""
        for model in self.models.values():
            if model.model_type == ModelType.EMBEDDING:
                print(model.model_name)

    def select_model(self, provider: str, required_tokens: int) -> LanguageModel:
        """Return the first active model matching `provider` with enough max_tokens.

        Args:
            provider: The provider name to match.
            required_tokens: Minimum max_tokens the model must support.

        Raises:
            ValueError: If no active, matching model is found.
        """
        for model in self.models.values():
            if (
                model.provider == provider
                and len(model) >= required_tokens
                and model.is_active
            ):
                return model
        raise ValueError(
            f"No suitable active model found for provider '{provider}' "
            f"with at least {required_tokens} tokens."
        )
