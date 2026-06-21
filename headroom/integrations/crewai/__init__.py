"""CrewAI integration for Headroom SDK.

Provides context compression for CrewAI agents by wrapping any CrewAI
``LLM`` with ``HeadroomCrewAILLM``, which intercepts every ``call()``
and compresses the message context before it reaches the provider.

Example::

    from crewai import Agent, Task, Crew, LLM
    from headroom.integrations.crewai import HeadroomCrewAILLM

    base_llm = LLM(model="gpt-4o")
    llm = HeadroomCrewAILLM(wrapped_llm=base_llm)

    agent = Agent(role="Analyst", goal="...", backstory="...", llm=llm)
    task  = Task(description="...", expected_output="...", agent=agent)
    result = Crew(agents=[agent], tasks=[task]).kickoff()

    print(llm.get_savings_summary())
"""

from .model import (
    HeadroomCrewAILLM,
    OptimizationMetrics,
    crewai_available,
)
from .providers import get_headroom_provider, get_model_name_from_crewai

__all__ = [
    # Main wrapper
    "HeadroomCrewAILLM",
    "OptimizationMetrics",
    "crewai_available",
    # Provider detection helpers
    "get_headroom_provider",
    "get_model_name_from_crewai",
]
