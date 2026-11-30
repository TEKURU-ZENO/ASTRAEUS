"""
Astraeus Computational Universe Engine Contracts (Programme D).
Formal interfaces, state tensors, boundary conditions, and validity envelopes
for the six specialized physical simulation engines.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import hashlib
from typing import Dict, List, Optional, Any, Tuple
import numpy as np


class EngineDomain(str, Enum):
    COSMIC_STRUCTURE = "Cosmic Structure"
    GALAXY_EVOLUTION = "Galaxy Evolution"
    RELATIVISTIC_PHYSICS = "Relativistic Physics"
    GRAVITATIONAL_WAVES = "Gravitational Waves"
    PLANETARY_DYNAMICS = "Planetary Dynamics"
    PLANETARY_ATMOSPHERES = "Planetary Atmospheres"


@dataclass
class SimulationEnvelope:
    """Defines the physical parameter boundaries within which the solver is mathematically valid."""
    min_spatial_scale_mpc: float
    max_spatial_scale_mpc: float
    time_span_gyr: float
    dimensionless_invariants: Dict[str, float] = field(default_factory=dict)
    conservation_tolerance: float = 1e-5


@dataclass
class SimulationResult:
    """Standardized output container across all 6 engines."""
    engine_domain: EngineDomain
    target_id: str
    execution_time_sec: float
    conservation_error: float
    is_valid: bool
    state_tensors: Dict[str, np.ndarray]
    metrics: Dict[str, float]
    provenance_hash: str


class BaseSimulationEngine(ABC):
    """Abstract base class for all 6 Computational Universe simulation engines."""

    @abstractmethod
    def get_domain(self) -> EngineDomain:
        pass

    @abstractmethod
    def get_validity_envelope(self) -> SimulationEnvelope:
        pass

    @abstractmethod
    def forward_simulate(self, initial_state: Dict[str, Any], **kwargs) -> SimulationResult:
        pass

    @abstractmethod
    def verify_conservation_laws(self, state: Dict[str, Any]) -> Tuple[bool, float]:
        pass
