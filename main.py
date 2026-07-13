"""Entry point: creates objects and demonstrates every feature of the system."""

from models import GPTModel, LlamaModel, EmbeddingModel
from pricing import PricingPlan
from manager import ModelManager
from conversation import Conversation
from exceptions import InvalidPromptError


def main() -> None:
    # ---- 1. Pricing plans ----
    standard_plan = PricingPlan(plan_name="Standard", price_per_1000_tokens=0.02)
    premium_plan = PricingPlan(plan_name="Premium", price_per_1000_tokens=0.05)

    # ---- 2. Models (GPT, Llama, and the optional EmbeddingModel) ----
    gpt = GPTModel(
        model_name="GPT-Model",
        provider="OpenAI",
        max_tokens=4096,
        temperature=0.7,
        api_key="secret-key",
        pricing_plan=standard_plan,
    )
    llama = LlamaModel(
        model_name="Llama-Model",
        provider="Local",
        max_tokens=8192,
        temperature=0.5,
        model_path="/models/llama",
        quantization="4-bit",
        pricing_plan=premium_plan,
    )
    embedder = EmbeddingModel(
        model_name="Embed-Model",
        provider="OpenAI",
        max_tokens=8191,
        temperature=0.0,
        pricing_plan=standard_plan,
    )

    print("=== Class attribute + class method ===")
    print("Total models created:", GPTModel.get_total_models())

    print("\n=== Polymorphism: same method call, different behavior ===")
    for model in [gpt, llama, embedder]:
        print(model.generate_response("Explain OOP"))

    print("\n=== display_info() ===")
    gpt.display_info()

    print("\n=== Encapsulation: temperature validation ===")
    gpt.temperature = 1.2
    print("New temperature:", gpt.temperature)
    try:
        gpt.temperature = 4
    except ValueError as e:
        print("Error:", e)

    print("\n=== Encapsulation: is_active ===")
    print("gpt.is_active:", gpt.is_active)
    gpt.is_active = False
    print("gpt.is_active after deactivation:", gpt.is_active)
    gpt.is_active = True  # reactivate so select_model can find it later

    print("\n=== Magic methods ===")
    print(str(gpt))
    print(repr(gpt))
    print(len(gpt))
    gpt_duplicate = GPTModel("GPT-Model", "OpenAI", 2048, 0.5, "other-key", standard_plan)
    print("gpt == gpt_duplicate:", gpt == gpt_duplicate)

    print("\n=== Exception handling ===")
    for bad_prompt in ["", "   ", 123]:
        try:
            gpt.generate_response(bad_prompt)
        except InvalidPromptError as e:
            print("Error:", e)

    print("\n=== Aggregation: request cost calculation ===")
    gpt.calculate_request_cost("Explain machine learning in a bit more detail")

    print("\n=== ModelManager ===")
    manager = ModelManager()
    manager.add_model(gpt)
    manager.add_model(llama)
    manager.add_model(embedder)

    print("All models:")
    manager.list_models()
    print("Chat models:")
    manager.list_chat_models()
    print("Embedding models:")
    manager.list_embedding_models()

    best = manager.select_model(provider="Local", required_tokens=4096)
    print("Selected model for provider='Local', required_tokens=4096:", best.model_name)

    print("\n=== Conversation ===")
    conversation = Conversation(conversation_id=1, model=gpt)
    conversation.send_message("Explain object-oriented programming")
    conversation.send_message("Give me one real-world example")
    conversation.display_history()


if __name__ == "__main__":
    main()
