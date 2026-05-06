from ragguard.config.models import PricingConfig


def estimate_generation_cost(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    pricing: PricingConfig,
) -> float:
    input_tokens = prompt_tokens or 0
    output_tokens = completion_tokens or 0
    return (
        input_tokens / 1_000_000 * pricing.generation.input_per_1m_tokens_usd
        + output_tokens / 1_000_000 * pricing.generation.output_per_1m_tokens_usd
    )
