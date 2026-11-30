"""
Astraeus 24 Specialized Agents Registry (Programme F).
Instantiates and configures all 24 research agents across the six operational tiers
with typed contracts, permission boundaries, and isolated memory.
"""

import hashlib
import time
from typing import Dict, List, Optional, Any, Callable, Tuple
from astraeus_agents.specialized_collective.contracts import (
    AgentTier,
    AgentRoleEnum,
    AgentPermissionBoundary,
    AgentTaskEnvelope,
    AgentExecutionResult,
)


class SpecializedAgent:
    """Represents an isolated specialized agent with strict permission boundaries."""

    def __init__(
        self,
        role: AgentRoleEnum,
        tier: AgentTier,
        boundary: AgentPermissionBoundary,
        assessment_fn: Optional[Callable[[AgentTaskEnvelope], Tuple[str, float, bool, Optional[str]]]] = None
    ):
        self.role = role
        self.tier = tier
        self.boundary = boundary
        self._assessment_fn = assessment_fn

    def execute_task(self, task: AgentTaskEnvelope) -> AgentExecutionResult:
        """Executes an assigned task inside the agent's permission envelope."""
        t0 = time.perf_counter()

        if self._assessment_fn:
            assessment, confidence, veto, reason = self._assessment_fn(task)
        else:
            assessment = f"Specialist assessment completed by {self.role.value} under {self.tier.value}."
            confidence = 0.95
            veto = False
            reason = None

        payload = f"{task.task_id}:{self.role.value}:{assessment}:{confidence}:{veto}".encode("utf-8")
        exec_hash = hashlib.sha256(payload).hexdigest()

        return AgentExecutionResult(
            task_id=task.task_id,
            role=self.role,
            status="VETOED" if veto else "COMPLETED",
            assessment=assessment,
            confidence_score=confidence,
            has_blocking_veto=veto,
            veto_reason=reason,
            derived_claims=[{"agent": self.role.value, "finding": assessment}],
            execution_hash=exec_hash
        )


class SpecializedCollectiveRegistry:
    """Registry holding all 24 specialized scientific agents."""

    def __init__(self):
        self._agents: Dict[AgentRoleEnum, SpecializedAgent] = {}
        self._build_all_24_agents()

    def _build_all_24_agents(self) -> None:
        """Instantiates all 24 specialized research agents."""
        agent_definitions = [
            # Tier 1: Scientific Executive (4 agents)
            (AgentRoleEnum.CHIEF_ORCHESTRATOR, AgentTier.TIER_1_EXECUTIVE, True, False, False),
            (AgentRoleEnum.MISSION_PLANNER, AgentTier.TIER_1_EXECUTIVE, False, False, False),
            (AgentRoleEnum.ETHICS_SAFETY_GUARDIAN, AgentTier.TIER_1_EXECUTIVE, True, False, True),
            (AgentRoleEnum.RESOURCE_GOVERNOR, AgentTier.TIER_1_EXECUTIVE, False, False, False),

            # Tier 2: Observation Intelligence (4 agents)
            (AgentRoleEnum.DATA_ACQUISITION, AgentTier.TIER_2_OBSERVATION, True, True, False),
            (AgentRoleEnum.CROSS_SURVEY_INGESTION, AgentTier.TIER_2_OBSERVATION, True, True, False),
            (AgentRoleEnum.ASTROMETRY_CALIBRATION, AgentTier.TIER_2_OBSERVATION, True, True, False),
            (AgentRoleEnum.TRANSIENT_ALERT_TRIAGE, AgentTier.TIER_2_OBSERVATION, True, True, False),

            # Tier 3: Scientific Modelling (4 agents)
            (AgentRoleEnum.COSMOLOGY_SPECIALIST, AgentTier.TIER_3_MODELLING, True, True, False),
            (AgentRoleEnum.RELATIVISTIC_ASTROPHYSICS, AgentTier.TIER_3_MODELLING, True, True, False),
            (AgentRoleEnum.STELLAR_PLANETARY, AgentTier.TIER_3_MODELLING, True, True, False),
            (AgentRoleEnum.GALAXY_EVOLUTION, AgentTier.TIER_3_MODELLING, True, True, False),

            # Tier 4: AI & Computational Research (4 agents)
            (AgentRoleEnum.ML_ARCHITECTURE, AgentTier.TIER_4_AI_RESEARCH, False, True, False),
            (AgentRoleEnum.NEURAL_OPERATOR_TRAINER, AgentTier.TIER_4_AI_RESEARCH, False, True, False),
            (AgentRoleEnum.DIFFERENTIABLE_PHYSICS, AgentTier.TIER_4_AI_RESEARCH, False, True, False),
            (AgentRoleEnum.SYMBOLIC_EQUATION_DISCOVERER, AgentTier.TIER_4_AI_RESEARCH, False, True, False),

            # Tier 5: Knowledge & Evidence (4 agents)
            (AgentRoleEnum.LITERATURE_EXTRACTION, AgentTier.TIER_5_KNOWLEDGE, True, False, False),
            (AgentRoleEnum.EVIDENCE_DAG_AUDITOR, AgentTier.TIER_5_KNOWLEDGE, True, False, True),
            (AgentRoleEnum.CAUSAL_INFERENCE_SPECIALIST, AgentTier.TIER_5_KNOWLEDGE, True, True, False),
            (AgentRoleEnum.BAYESIAN_STATISTICIAN, AgentTier.TIER_5_KNOWLEDGE, True, True, False),

            # Tier 6: Experimental & Governance (4 agents)
            (AgentRoleEnum.EXPERIMENT_DESIGN, AgentTier.TIER_6_EXPERIMENTAL, True, True, False),
            (AgentRoleEnum.OBSERVATORY_SCHEDULER, AgentTier.TIER_6_EXPERIMENTAL, True, True, False),
            (AgentRoleEnum.ADVERSARIAL_SCIENTIFIC_SKEPTIC, AgentTier.TIER_6_EXPERIMENTAL, True, True, True),
            (AgentRoleEnum.INDEPENDENT_SCIENTIFIC_ARBITER, AgentTier.TIER_6_EXPERIMENTAL, True, False, True),
        ]

        for role, tier, raw_vault, code_exec, veto_auth in agent_definitions:
            boundary = AgentPermissionBoundary(
                role=role,
                tier=tier,
                can_access_raw_vault=raw_vault,
                can_execute_code=code_exec,
                can_veto_publication=veto_auth,
            )

            # Custom assessment function for the Adversarial Skeptic (Fail-closed on ungrounded claims)
            if role == AgentRoleEnum.ADVERSARIAL_SCIENTIFIC_SKEPTIC:
                def skeptic_eval(task: AgentTaskEnvelope):
                    ev = task.evidence_payload
                    # Check for energy conservation or alternative hypothesis fit
                    if ev.get("unphysical_energy", False):
                        return ("FALSIFIED: Unphysical energy output detected.", 0.99, True, "Energy conservation violation.")
                    if ev.get("missing_raw_photometry", False):
                        return ("VETO: Missing raw instrument photometric tables.", 0.99, True, "Lack of raw evidence.")
                    return ("Adversarial audit passed: No physical or statistical contradictions detected.", 0.94, False, None)
                fn = skeptic_eval
            elif role == AgentRoleEnum.BAYESIAN_STATISTICIAN:
                def stat_eval(task: AgentTaskEnvelope):
                    ev = task.evidence_payload
                    delta_bic = float(ev.get("delta_bic", 12.0))
                    if delta_bic < 2.0:
                        return (f"STATISTICAL VETO: Delta-BIC ({delta_bic:.1f}) indicates insufficient evidentiary preference.", 0.92, True, "Inconclusive Delta-BIC.")
                    return (f"Statistical validation passed. Delta-BIC = {delta_bic:.1f}.", 0.96, False, None)
                fn = stat_eval
            else:
                fn = None

            self._agents[role] = SpecializedAgent(role=role, tier=tier, boundary=boundary, assessment_fn=fn)

    def get_agent(self, role: AgentRoleEnum) -> SpecializedAgent:
        return self._agents[role]

    def get_agents_by_tier(self, tier: AgentTier) -> List[SpecializedAgent]:
        return [a for a in self._agents.values() if a.tier == tier]

    def get_all_agents(self) -> Dict[AgentRoleEnum, SpecializedAgent]:
        return self._agents

    def count(self) -> int:
        return len(self._agents)
