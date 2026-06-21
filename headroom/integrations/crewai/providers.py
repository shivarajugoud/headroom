"""Provider detection for CrewAI models.

Automatically detects the correct Headroom provider based on the model
string passed to CrewAI's LLM class (e.g. "gpt-4o", "claude-3-5-sonnet-20241022").
"""

from __future__ import annotations

import logging
from typing import Any

from headroom.providers import (
    AnthropicProvider,
    CohereProvider,
    GoogleProvider,
    OpenAIProvider,
)
from headroom.providers.base import Provider

logger = logging.getLogger(__name__)


def get_headroom_provider(crewai_llm: Any) -> Provider:
    """Get the appropriate Headroom provider for a CrewAI LLM.

    Detection strategy:
    1. Inspect the model string for well-known provider prefixes/names
    2. Fall back to OpenAI provider (most compatible)

    Args:
        crewai_llm: A CrewAI LLM or BaseLLM instance.

    Returns:
        Appropriate Headroom Provider instance.

    Example:
        from crewai import LLM
        from headroom.integrations.crewai.providers import get_headroom_provider

        llm = LLM(model="gpt-4o")
        provider = get_headroom_provider(llm)  # Returns OpenAIProvider
    """
    model_str = get_model_name_from_crewai(crewai_llm).lower()

    # Anthropic / Claude
    if "claude" in model_str or "anthropic" in model_str:
        logger.debug(f"Detected AnthropicProvider from model string '{model_str}'")
        return AnthropicProvider()

    # Google / Gemini
    if "gemini" in model_str or "google" in model_str or "vertex" in model_str:
        logger.debug(f"Detected GoogleProvider from model string '{model_str}'")
        return GoogleProvider()

    # Cohere
    if "command" in model_str or "cohere" in model_str:
        logger.debug(f"Detected CohereProvider from model string '{model_str}'")
        return CohereProvider()

    # OpenAI and OpenAI-compatible (litellm prefixes like "groq/...", "mistral/...", etc.)
    logger.debug(f"Defaulting to OpenAIProvider for model string '{model_str}'")
    return OpenAIProvider()


def get_model_name_from_crewai(crewai_llm: Any) -> str:
    """Extract the model name from a CrewAI LLM instance.

    Args:
        crewai_llm: A CrewAI LLM or BaseLLM instance.

    Returns:
        Model name string (e.g. "gpt-4o", "claude-3-5-sonnet-20241022").
    """
    for attr in ["model", "model_name", "id"]:
        value = getattr(crewai_llm, attr, None)
        if value and isinstance(value, str):
            return value

    class_name = crewai_llm.__class__.__name__
    logger.warning(
        f"Could not extract model name from {class_name} "
        "(no 'model', 'model_name', or 'id' attribute). "
        "Defaulting to 'gpt-4o'. Token counting may be inaccurate."
    )
    return "gpt-4o"
