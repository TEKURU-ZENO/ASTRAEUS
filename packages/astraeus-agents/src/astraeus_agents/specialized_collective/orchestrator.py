"""
Astraeus 24-Agent Full Collective Orchestrator (Programme F).
Coordinates end-to-end scientific research workflows across all six tiers,
enforcing independent evidence access, adversarial debate, and fail-closed vetoes.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Optional, Any
from astraeus_agents.specialized_collective.contracts import (
    AgentTier,
    AgentRoleEnum,
    AgentTaskEnvelope,
    AgentExecutionResult,
)
from astraeus_agents.specialized_collective.agents_registry import (
    SpecializedCollectiveRegistry,
)


@dataclass
class FullCollectiveDeliberation:
    investigation_id: str
    target_id: str
    all_agent_results: Dict[str, AgentExecutionResult]
    vetoing_agents: List[str]
    is_consensus_reached: bool
    final_verdict: str  # "INTERNAL_COLLECTIVE_ENDORSED_PRE_SUBMISSION", "REJECTED_OR_BLOCKED_BY_PEER_REVIEW"
    synthesis_statement: str
    deliberation_hash: str


class FullCollectiveOrchestrator:
    """Orchestrates scientific workflows across the complete 24-agent collective."""

    def __init__(self):
        self.registry = SpecializedCollectiveRegistry()

    def run_investigation(
        self,
        investigation_id: str,
        target_id: str,
        research_objective: str,
        empirical_evidence: Dict[str, Any],
        is_retrospective: bool = True,
    ) -> FullCollectiveDeliberation:
        """Executes a structured investigation engaging all 24 specialized agents."""
        results: Dict[str, AgentExecutionResult] = {}
        vetoing: List[str] = []

        all_agents = self.registry.get_all_agents()

        for role, agent in all_agents.items():
            # Build isolated task envelope for agent
            payload = f"{investigation_id}:{target_id}:{role.value}".encode("utf-8")
            t_hash = hashlib.sha256(payload).hexdigest()

            task = AgentTaskEnvelope(
                task_id=f"TASK-{investigation_id}-{role.name}",
                target_role=role,
                objective=research_objective,
                evidence_payload=empirical_evidence,
                provenance_hash=t_hash,
            )

            res = agent.execute_task(task)
            results[role.value] = res

            if res.has_blocking_veto:
                vetoing.append(role.value)

        consensus = (len(vetoing) == 0)

        if not consensus:
            verdict = "REJECTED_OR_BLOCKED_BY_PEER_REVIEW"
            statement = f"Investigation blocked by peer-review vetoes from: {vetoing}."
        elif is_retrospective:
            verdict = "INTERNAL_COLLECTIVE_ENDORSED_PRE_SUBMISSION"
            statement = "All 24 specialized agents in evidence-grounded consensus on historical benchmark."
        else:
            verdict = "ENDORSED_FOR_SCIENTIFIC_PUBLICATION"
            statement = "All 24 specialized agents unanimous in prospective empirical discovery."

        delib_payload = f"{investigation_id}:{target_id}:{verdict}:{len(vetoing)}".encode("utf-8")
        delib_hash = hashlib.sha256(delib_payload).hexdigest()

        return FullCollectiveDeliberation(
            investigation_id=investigation_id,
            target_id=target_id,
            all_agent_results=results,
            vetoing_agents=vetoing,
            is_consensus_reached=consensus,
            final_verdict=verdict,
            synthesis_statement=statement,
            deliberation_hash=delib_hash,
        )
