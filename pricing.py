"""Pricing logic for language model requests."""


class PricingPlan:
    """Represents a pricing plan that converts a token count into a cost."""

    def __init__(self, plan_name: str, price_per_1000_tokens: float) -> None:
        """Create a pricing plan.

        Args:
            plan_name: Human-readable name of the plan (e.g. "Standard").
            price_per_1000_tokens: Cost, in currency units, per 1000 tokens.
        """
        self.plan_name = plan_name
        self.price_per_1000_tokens = price_per_1000_tokens

    def calculate_cost(self, token_count: int) -> float:
        """Calculate the cost of processing `token_count` tokens.

        Args:
            token_count: Number of tokens to price.

        Returns:
            The cost, using the formula: (tokens / 1000) * price_per_1000_tokens.
        """
        return (token_count / 1000) * self.price_per_1000_tokens
