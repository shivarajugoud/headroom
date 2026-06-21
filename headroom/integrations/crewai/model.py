"""CrewAI LLM wrapper for Headroom optimization.

This module provides HeadroomCrewAILLM, which wraps any CrewAI BaseLLM
to apply Headroom context compression before every API call.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

# CrewAI imports — optional dependency
try:
    from crewai import BaseLLM

    CREWAI_AVAILABLE = True
except ImportError:
    CREWAI_AVAILABLE = False
    BaseLLM = object  # type: ignore[misc,assignment]

from headroom import HeadroomConfig
from headroom.providers import OpenAIProvider
from headroom.transforms import TransformPipeline

from .providers import get_headroom_provider, get_model_name_from_crewai

logger = logging.getLogger(__name__)


def _check_crewai_available() -> None:
    """Raise ImportError if CrewAI is not installed."""
    if not CREWAI_AVAILABLE:
        raise ImportError(
            "CrewAI is required for this integration. Install with: pip install headroom-ai[crewai]"
        )


def crewai_available() -> bool:
    """Check if CrewAI is installed."""
    return CREWAI_AVAILABLE


class OptimizationMetrics:
    """Metrics from a single Headroom optimization pass."""

    def __init__(
        self,
        request_id: str,
        timestamp: datetime,
        tokens_before: int,
        tokens_after: int,
        tokens_saved: int,
        savings_percent: float,
        transforms_applied: list[str],
        model: str,
    ) -> None:
        self.request_id = request_id
        self.timestamp = timestamp
        self.tokens_before = tokens_before
        self.tokens_after = tokens_after
        self.tokens_saved = tokens_saved
        self.savings_percent = savings_percent
        self.transforms_applied = transforms_applied
        self.model = model


class HeadroomCrewAILLM(BaseLLM):  # type: ignore[misc]
    """CrewAI LLM wrapper that applies Headroom context compression.

    Extends crewai.BaseLLM and intercepts the ``call()`` method to compress
    the message list with Headroom before forwarding the (shorter) context
    to the underlying provider. Every other attribute and method is
    transparently delegated to the wrapped LLM, so this class is a
    drop-in replacement anywhere a CrewAI LLM is accepted.

    Example::

        from crewai import Agent, Task, Crew, LLM
        from headroom.integrations.crewai import HeadroomCrewAILLM

        base_llm = LLM(model="gpt-4o", temperature=0.2)
        llm = HeadroomCrewAILLM(wrapped_llm=base_llm)

        agent = Agent(role="Researcher", goal="...", backstory="...", llm=llm)
        task  = Task(description="...", expected_output="...", agent=agent)
        crew  = Crew(agents=[agent], tasks=[task])
        result = crew.kickoff()

        print(llm.get_savings_summary())

    With a custom Headroom config::

        from headroom import HeadroomConfig, HeadroomMode

        config = HeadroomConfig(default_mode=HeadroomMode.OPTIMIZE)
        llm = HeadroomCrewAILLM(wrapped_llm=base_llm, headroom_config=config)

    Attributes:
        wrapped_llm: The underlying CrewAI LLM.
        headroom_config: Headroom configuration (auto-created if not supplied).
        auto_detect_provider: When True, infer the Headroom provider from
            the model string (default: True).
        total_tokens_saved: Running total of tokens saved across all calls.
        metrics_history: Per-call OptimizationMetrics (last 100 calls).
    """

    def __init__(
        self,
        wrapped_llm: Any,
        headroom_config: HeadroomConfig | None = None,
        auto_detect_provider: bool = True,
    ) -> None:
        """Initialise the wrapper.

        Args:
            wrapped_llm: A CrewAI ``LLM`` or ``BaseLLM`` instance.
            headroom_config: Optional Headroom configuration.
            auto_detect_provider: Detect the Headroom provider from the
                model string (default: True).

        Raises:
            ImportError: If CrewAI is not installed.
            ValueError: If ``wrapped_llm`` is None.
        """
        _check_crewai_available()

        if wrapped_llm is None:
            raise ValueError("wrapped_llm cannot be None")

        # Initialise the parent BaseLLM with the model name and temperature
        model_name = get_model_name_from_crewai(wrapped_llm)
        temperature = getattr(wrapped_llm, "temperature", None)
        super().__init__(model=model_name, temperature=temperature)

        self._wrapped_llm: Any = wrapped_llm
        self._headroom_config: HeadroomConfig = headroom_config or HeadroomConfig()
        self._auto_detect_provider: bool = auto_detect_provider

        # Lazy-initialised internals
        self._pipeline: TransformPipeline | None = None
        self._headroom_provider: Any = None
        self._lock = threading.Lock()

        # Metrics
        self._metrics_history: list[OptimizationMetrics] = []
        self._total_tokens_saved: int = 0

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def wrapped_llm(self) -> Any:
        """The underlying CrewAI LLM."""
        return self._wrapped_llm

    @property
    def headroom_config(self) -> HeadroomConfig:
        """The Headroom configuration used for optimization."""
        return self._headroom_config

    @property
    def total_tokens_saved(self) -> int:
        """Running total of tokens saved (thread-safe)."""
        with self._lock:
            return self._total_tokens_saved

    @property
    def metrics_history(self) -> list[OptimizationMetrics]:
        """Copy of per-call OptimizationMetrics (thread-safe)."""
        with self._lock:
            return self._metrics_history.copy()

    # ------------------------------------------------------------------
    # Transparent attribute delegation to the wrapped LLM
    # ------------------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attribute access to the wrapped LLM."""
        if name.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
        return getattr(self._wrapped_llm, name)

    # ------------------------------------------------------------------
    # Pipeline (lazy, thread-safe)
    # ------------------------------------------------------------------

    @property
    def pipeline(self) -> TransformPipeline:
        """Lazily initialise the Headroom TransformPipeline."""
        if self._pipeline is None:
            with self._lock:
                if self._pipeline is None:
                    if self._auto_detect_provider:
                        self._headroom_provider = get_headroom_provider(self._wrapped_llm)
                        logger.debug(
                            "Auto-detected Headroom provider: "
                            f"{self._headroom_provider.__class__.__name__}"
                        )
                    else:
                        self._headroom_provider = OpenAIProvider()
                    self._pipeline = TransformPipeline(
                        config=self._headroom_config,
                        provider=self._headroom_provider,
                    )
        return self._pipeline

    # ------------------------------------------------------------------
    # Core optimization logic
    # ------------------------------------------------------------------

    def _normalize_messages(self, messages: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize messages to a list of OpenAI-format dicts.

        CrewAI can pass either a plain string or a list of message dicts
        to ``call()``. We always normalize to the list form so Headroom
        can inspect and compress the conversation.
        """
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        return [dict(m) for m in messages]

    def _optimize_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], OptimizationMetrics]:
        """Apply Headroom compression to a list of messages.

        Falls back gracefully to the original messages if the pipeline
        raises an unexpected error, so agent execution is never blocked.
        """
        request_id = str(uuid4())
        model = get_model_name_from_crewai(self._wrapped_llm)

        if not messages:
            return messages, OptimizationMetrics(
                request_id=request_id,
                timestamp=datetime.now(timezone.utc),
                tokens_before=0,
                tokens_after=0,
                tokens_saved=0,
                savings_percent=0.0,
                transforms_applied=[],
                model=model,
            )

        _ = self.pipeline  # ensure pipeline is ready
        model_limit = (
            self._headroom_provider.get_context_limit(model) if self._headroom_provider else 128_000
        )

        try:
            result = self.pipeline.apply(
                messages=messages,
                model=model,
                model_limit=model_limit,
            )
            optimized = result.messages
            tokens_before = result.tokens_before
            tokens_after = result.tokens_after
            transforms_applied = result.transforms_applied
        except (
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
            KeyError,
            IndexError,
            ImportError,
            OSError,
        ) as exc:
            logger.warning(
                f"Headroom optimization failed, using original messages: "
                f"{type(exc).__name__}: {exc}"
            )
            optimized = messages
            tokens_before = sum(len(str(m.get("content", ""))) // 4 for m in messages)
            tokens_after = tokens_before
            transforms_applied = ["fallback:error"]

        tokens_saved = max(0, tokens_before - tokens_after)
        savings_percent = (tokens_saved / tokens_before * 100) if tokens_before > 0 else 0.0

        metrics = OptimizationMetrics(
            request_id=request_id,
            timestamp=datetime.now(timezone.utc),
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_saved=tokens_saved,
            savings_percent=savings_percent,
            transforms_applied=transforms_applied,
            model=model,
        )

        with self._lock:
            self._metrics_history.append(metrics)
            self._total_tokens_saved += tokens_saved
            if len(self._metrics_history) > 100:
                self._metrics_history = self._metrics_history[-100:]

        return optimized, metrics

    # ------------------------------------------------------------------
    # CrewAI BaseLLM interface — the main intercept point
    # ------------------------------------------------------------------

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
    ) -> str | Any:
        """Call the LLM with Headroom-compressed messages.

        Compresses the message context with Headroom, then delegates to
        the wrapped LLM's ``call()`` implementation.

        Args:
            messages: Conversation messages (string or list of dicts).
            tools: Optional tool schemas for function calling.
            callbacks: Optional LiteLLM-style callbacks.
            available_functions: Optional mapping of function names to
                callables (for automatic function execution).

        Returns:
            LLM response (string or structured response object).
        """
        normalized = self._normalize_messages(messages)
        optimized, metrics = self._optimize_messages(normalized)

        logger.info(
            f"Headroom optimized: {metrics.tokens_before} → {metrics.tokens_after} tokens "
            f"({metrics.savings_percent:.1f}% saved)"
        )

        return self._wrapped_llm.call(
            optimized,
            tools=tools,
            callbacks=callbacks,
            available_functions=available_functions,
        )

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------

    def get_savings_summary(self) -> dict[str, Any]:
        """Return a summary of token savings across all calls."""
        with self._lock:
            history = self._metrics_history.copy()
            total_saved = self._total_tokens_saved

        if not history:
            return {
                "total_requests": 0,
                "total_tokens_saved": 0,
                "average_savings_percent": 0.0,
            }

        return {
            "total_requests": len(history),
            "total_tokens_saved": total_saved,
            "average_savings_percent": (sum(m.savings_percent for m in history) / len(history)),
            "total_tokens_before": sum(m.tokens_before for m in history),
            "total_tokens_after": sum(m.tokens_after for m in history),
        }

    def reset(self) -> None:
        """Reset all tracked metrics (thread-safe)."""
        with self._lock:
            self._metrics_history = []
            self._total_tokens_saved = 0
