"""Tests for the CrewAI Headroom integration.

Covers:
1. HeadroomCrewAILLM — wrapper behaviour and delegation
2. Provider detection — get_headroom_provider / get_model_name_from_crewai
3. Optimization metrics tracking
4. crewai_available() helper
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

try:
    import crewai  # noqa: F401

    CREWAI_AVAILABLE = True
except ImportError:
    CREWAI_AVAILABLE = False

from headroom import HeadroomConfig, HeadroomMode

pytestmark = pytest.mark.skipif(not CREWAI_AVAILABLE, reason="CrewAI not installed")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_crewai_llm():
    """A minimal mock that looks like crewai.LLM(model='gpt-4o')."""
    mock = MagicMock()
    mock.__class__.__name__ = "LLM"
    mock.__class__.__module__ = "crewai.llm"
    mock.model = "gpt-4o"
    mock.temperature = 0.7
    mock.call.return_value = "Mock response from gpt-4o"
    return mock


@pytest.fixture
def mock_claude_llm():
    """A mock that looks like crewai.LLM(model='claude-3-5-sonnet-20241022')."""
    mock = MagicMock()
    mock.__class__.__name__ = "LLM"
    mock.model = "claude-3-5-sonnet-20241022"
    mock.temperature = 0.0
    mock.call.return_value = "Mock response from Claude"
    return mock


@pytest.fixture
def mock_gemini_llm():
    """A mock that looks like crewai.LLM(model='gemini/gemini-1.5-pro')."""
    mock = MagicMock()
    mock.__class__.__name__ = "LLM"
    mock.model = "gemini/gemini-1.5-pro"
    mock.temperature = None
    mock.call.return_value = "Mock response from Gemini"
    return mock


@pytest.fixture
def sample_messages():
    return [
        {"role": "system", "content": "You are a helpful research assistant."},
        {"role": "user", "content": "Summarise the latest AI news."},
    ]


# ---------------------------------------------------------------------------
# crewai_available()
# ---------------------------------------------------------------------------


class TestCrewAIAvailable:
    def test_returns_bool(self):
        from headroom.integrations.crewai import crewai_available

        assert isinstance(crewai_available(), bool)

    def test_returns_true_when_installed(self):
        from headroom.integrations.crewai import crewai_available

        assert crewai_available() is True


# ---------------------------------------------------------------------------
# HeadroomCrewAILLM — construction
# ---------------------------------------------------------------------------


class TestHeadroomCrewAILLMInit:
    def test_init_with_defaults(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        assert llm.wrapped_llm is mock_crewai_llm
        assert llm.headroom_config is not None
        assert llm.total_tokens_saved == 0
        assert llm.metrics_history == []

    def test_init_with_custom_config(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        config = HeadroomConfig(default_mode=HeadroomMode.AUDIT)
        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm, headroom_config=config)
        assert llm.headroom_config is config

    def test_init_raises_on_none_wrapped_llm(self):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        with pytest.raises(ValueError, match="wrapped_llm cannot be None"):
            HeadroomCrewAILLM(wrapped_llm=None)

    def test_model_attribute_inherited_from_wrapped(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        assert llm.model == "gpt-4o"

    def test_auto_detect_provider_default_true(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        assert llm._auto_detect_provider is True

    def test_auto_detect_provider_can_be_disabled(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm, auto_detect_provider=False)
        assert llm._auto_detect_provider is False


# ---------------------------------------------------------------------------
# Attribute delegation
# ---------------------------------------------------------------------------


class TestAttributeDelegation:
    def test_delegates_unknown_attribute(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        mock_crewai_llm.custom_setting = "custom_value"
        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        assert llm.custom_setting == "custom_value"

    def test_raises_on_missing_attribute(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        with pytest.raises(AttributeError):
            _ = llm._nonexistent_private_attr


# ---------------------------------------------------------------------------
# call() — the main intercept point
# ---------------------------------------------------------------------------


class TestCallMethod:
    def test_call_delegates_to_wrapped_llm(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        result = llm.call(sample_messages)
        assert result == "Mock response from gpt-4o"
        mock_crewai_llm.call.assert_called_once()

    def test_call_with_string_input(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        result = llm.call("What is the capital of France?")
        assert result == "Mock response from gpt-4o"
        mock_crewai_llm.call.assert_called_once()

    def test_call_passes_tools(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        tools = [{"type": "function", "function": {"name": "search"}}]
        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        llm.call(sample_messages, tools=tools)
        _, kwargs = mock_crewai_llm.call.call_args
        assert kwargs.get("tools") == tools

    def test_call_tracks_metrics(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        llm.call(sample_messages)
        assert len(llm.metrics_history) == 1
        m = llm.metrics_history[0]
        assert m.model == "gpt-4o"
        assert isinstance(m.timestamp, datetime)
        assert m.tokens_before >= 0
        assert m.tokens_after >= 0
        assert m.tokens_saved >= 0

    def test_call_accumulates_across_calls(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        llm.call(sample_messages)
        llm.call(sample_messages)
        assert len(llm.metrics_history) == 2

    def test_call_with_empty_messages(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        llm.call([])
        mock_crewai_llm.call.assert_called_once()

    def test_pipeline_error_recorded_in_metrics(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)

        with patch.object(
            type(llm),
            "pipeline",
            new_callable=lambda: property(lambda self: _failing_pipeline()),
        ):
            llm.call(sample_messages)

        assert len(llm.metrics_history) == 1
        assert "fallback:error" in llm.metrics_history[0].transforms_applied


def _failing_pipeline():
    p = MagicMock()
    p.apply.side_effect = RuntimeError("simulated pipeline failure")
    return p


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


class TestMetricsHelpers:
    def test_get_savings_summary_empty(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        summary = llm.get_savings_summary()
        assert summary["total_requests"] == 0
        assert summary["total_tokens_saved"] == 0
        assert summary["average_savings_percent"] == 0.0

    def test_get_savings_summary_after_calls(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        llm.call(sample_messages)
        llm.call(sample_messages)
        summary = llm.get_savings_summary()
        assert summary["total_requests"] == 2
        assert "total_tokens_before" in summary
        assert "total_tokens_after" in summary

    def test_reset_clears_metrics(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        llm.call(sample_messages)
        llm.reset()
        assert llm.metrics_history == []
        assert llm.total_tokens_saved == 0
        assert llm.get_savings_summary()["total_requests"] == 0

    def test_metrics_history_capped_at_100(self, mock_crewai_llm):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        msg = [{"role": "user", "content": "ping"}]
        for _ in range(120):
            llm.call(msg)
        assert len(llm.metrics_history) <= 100

    def test_metrics_history_returns_copy(self, mock_crewai_llm, sample_messages):
        from headroom.integrations.crewai import HeadroomCrewAILLM

        llm = HeadroomCrewAILLM(wrapped_llm=mock_crewai_llm)
        llm.call(sample_messages)
        assert llm.metrics_history is not llm.metrics_history


# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------


class TestProviderDetection:
    def test_openai_model_returns_openai_provider(self, mock_crewai_llm):
        from headroom.integrations.crewai.providers import get_headroom_provider
        from headroom.providers import OpenAIProvider

        mock_crewai_llm.model = "gpt-4o"
        assert isinstance(get_headroom_provider(mock_crewai_llm), OpenAIProvider)

    def test_claude_model_returns_anthropic_provider(self, mock_claude_llm):
        from headroom.integrations.crewai.providers import get_headroom_provider
        from headroom.providers import AnthropicProvider

        assert isinstance(get_headroom_provider(mock_claude_llm), AnthropicProvider)

    def test_gemini_model_returns_google_provider(self, mock_gemini_llm):
        from headroom.integrations.crewai.providers import get_headroom_provider
        from headroom.providers import GoogleProvider

        assert isinstance(get_headroom_provider(mock_gemini_llm), GoogleProvider)

    def test_cohere_model_returns_cohere_provider(self, mock_crewai_llm):
        from headroom.integrations.crewai.providers import get_headroom_provider
        from headroom.providers import CohereProvider

        mock_crewai_llm.model = "command-r-plus"
        assert isinstance(get_headroom_provider(mock_crewai_llm), CohereProvider)

    def test_unknown_model_defaults_to_openai_provider(self, mock_crewai_llm):
        from headroom.integrations.crewai.providers import get_headroom_provider
        from headroom.providers import OpenAIProvider

        mock_crewai_llm.model = "some-unknown-model-xyz"
        assert isinstance(get_headroom_provider(mock_crewai_llm), OpenAIProvider)

    def test_litellm_prefix_defaults_to_openai(self, mock_crewai_llm):
        from headroom.integrations.crewai.providers import get_headroom_provider
        from headroom.providers import OpenAIProvider

        mock_crewai_llm.model = "groq/llama-3.1-70b-versatile"
        assert isinstance(get_headroom_provider(mock_crewai_llm), OpenAIProvider)


# ---------------------------------------------------------------------------
# get_model_name_from_crewai
# ---------------------------------------------------------------------------


class TestGetModelName:
    def test_reads_model_attribute(self, mock_crewai_llm):
        from headroom.integrations.crewai.providers import get_model_name_from_crewai

        assert get_model_name_from_crewai(mock_crewai_llm) == "gpt-4o"

    def test_reads_model_name_attribute(self):
        from headroom.integrations.crewai.providers import get_model_name_from_crewai

        mock = MagicMock(spec=[])
        mock.model_name = "gpt-4-turbo"
        assert get_model_name_from_crewai(mock) == "gpt-4-turbo"

    def test_defaults_to_gpt4o_when_no_attr(self):
        from headroom.integrations.crewai.providers import get_model_name_from_crewai

        mock = MagicMock(spec=[])
        assert get_model_name_from_crewai(mock) == "gpt-4o"


# ---------------------------------------------------------------------------
# Top-level integrations re-export
# ---------------------------------------------------------------------------


class TestTopLevelReExport:
    def test_crewai_llm_importable_from_integrations(self):
        from headroom.integrations import HeadroomCrewAILLM  # noqa: F401

    def test_crewai_available_importable_from_integrations(self):
        from headroom.integrations import crewai_available

        assert crewai_available() is True
