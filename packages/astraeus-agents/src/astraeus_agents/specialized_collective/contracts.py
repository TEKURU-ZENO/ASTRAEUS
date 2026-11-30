"""
Astraeus 24-Agent Collective Contracts (Programme F).
Typed contracts, security permissions, and operational tiers for the
24 specialized research agents.
"""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
from typing import Dict, List, Optional, Any


class AgentTier(str, Enum):
    TIER_1_EXECUTIVE = "Tier 1: Scientific Executive"
    TIER_2_OBSERVATION = "Tier 2: Observation Intelligence"
    TIER_3_MODELLING = "Tier 3: Scientific Modelling"
    TIER_4_AI_RESEARCH = "Tier 4: AI & Computational Research"
    TIER_5_KNOWLEDGE = "Tier 5: Knowledge & Evidence"
    TIER_6_EXPERIMENTAL = "Tier 6: Experimental & Governance"


class AgentRoleEnum(str, Enum):
    # Tier 1: Scientific Executive
    CHIEF_ORCHESTRATOR = "Chief Orchestrator"
    MISSION_PLANNER = "Mission Planner"
    ETHICS_SAFETY_GUARDIAN = "Ethics & Safety Guardian"
    RESOURCE_GOVERNOR = "Resource Governor"

    # Tier 2: Observation Intelligence
    DATA_ACQUISITION = "Data Acquisition Agent"
    CROSS_SURVEY_INGESTION = "Cross-Survey Ingestion Agent"
    ASTROMETRY_CALIBRATION = "Astrometry & Calibration Agent"
    TRANSIENT_ALERT_TRIAGE = "Transient Alert Triage Agent"

    # Tier 3: Scientific Modelling
    COSMOLOGY_SPECIALIST = "Cosmology Specialist"
    RELATIVISTIC_ASTROPHYSICS = "Relativistic Astrophysics Agent"
    STELLAR_PLANETARY = "Stellar & Planetary Agent"
    GALAXY_EVOLUTION = "Galaxy Evolution Agent"

    # Tier 4: AI & Computational Research
    ML_ARCHITECTURE = "ML Architecture Specialist"
    NEURAL_OPERATOR_TRAINER = "Neural Operator Trainer"
    DIFFERENTIABLE_PHYSICS = "Differentiable Physics Agent"
    SYMBOLIC_EQUATION_DISCOVERER = "Symbolic Equation Discoverer"

    # Tier 5: Knowledge & Evidence
    LITERATURE_EXTRACTION = "Literature Extraction Agent"
    EVIDENCE_DAG_AUDITOR = "Evidence DAG Auditor"
    CAUSAL_INFERENCE_SPECIALIST = "Causal Inference Specialist"
    BAYESIAN_STATISTICIAN = "Bayesian Statistician"

    # Tier 6: Experimental & Governance
    EXPERIMENT_DESIGN = "Experiment Design Agent"
    OBSERVATORY_SCHEDULER = "Observatory Scheduler Agent"
    ADVERSARIAL_SCIENTIFIC_SKEPTIC = "Adversarial Scientific Skeptic"
    INDEPENDENT_SCIENTIFIC_ARBITER = "Independent Scientific Arbiter"


@dataclass
class AgentPermissionBoundary:
    """Security and execution boundary for a specialized agent."""
    role: AgentRoleEnum
    tier: AgentTier
    can_access_raw_vault: bool
    can_execute_code: bool
    can_veto_publication: bool
    max_memory_mb: int = 4096
    max_cpu_seconds: float = 60.0


@dataclass
class AgentTaskEnvelope:
    """Typed input envelope delivering task and isolated evidence."""
    task_id: str
    target_role: AgentRoleEnum
    objective: str
    evidence_payload: Dict[str, Any]
    provenance_hash: str


@dataclass
class AgentExecutionResult:
    """Typed output envelope returned by an agent."""
    task_id: str
    role: AgentRoleEnum
    status: str  # "COMPLETED", "VETOED", "ERROR"
    assessment: str
    confidence_score: float
    has_blocking_veto: bool
    veto_reason: Optional[str]
    derived_claims: List[Dict[str, Any]]
    execution_hash: str
