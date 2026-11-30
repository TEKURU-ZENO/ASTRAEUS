"""
Astraeus Computational Universe Engine Package (Programme D).
Provides six specialized domain simulation engines and a unified orchestrator.
"""

from engines.computational_universe.contracts import (
    EngineDomain,
    SimulationEnvelope,
    SimulationResult,
    BaseSimulationEngine,
)
from engines.computational_universe.cosmic_structure import CosmicStructureEngine
from engines.computational_universe.galaxy_evolution import GalaxyEvolutionEngine
from engines.computational_universe.relativistic_engine import RelativisticPhysicsEngine
from engines.computational_universe.gravitational_wave_engine import GravitationalWaveEngine
from engines.computational_universe.planetary_dynamics_engine import PlanetaryDynamicsEngine
from engines.computational_universe.atmospheric_engine import AtmosphericRadiativeTransferEngine
from engines.computational_universe.orchestrator import ComputationalUniverseOrchestrator

__all__ = [
    "EngineDomain",
    "SimulationEnvelope",
    "SimulationResult",
    "BaseSimulationEngine",
    "CosmicStructureEngine",
    "GalaxyEvolutionEngine",
    "RelativisticPhysicsEngine",
    "GravitationalWaveEngine",
    "PlanetaryDynamicsEngine",
    "AtmosphericRadiativeTransferEngine",
    "ComputationalUniverseOrchestrator",
]
