"""
Astraeus Computational Universe Orchestrator (Programme D).
Provides unified orchestration, physical validation envelopes, and cryptographic
provenance across all six simulation engines.
"""

from typing import Dict, List, Optional, Any
from engines.computational_universe.contracts import (
    BaseSimulationEngine,
    EngineDomain,
    SimulationResult
)
from engines.computational_universe.cosmic_structure import CosmicStructureEngine
from engines.computational_universe.galaxy_evolution import GalaxyEvolutionEngine
from engines.computational_universe.relativistic_engine import RelativisticPhysicsEngine
from engines.computational_universe.gravitational_wave_engine import GravitationalWaveEngine
from engines.computational_universe.planetary_dynamics_engine import PlanetaryDynamicsEngine
from engines.computational_universe.atmospheric_engine import AtmosphericRadiativeTransferEngine


class ComputationalUniverseOrchestrator:
    """Central manager coordinating execution of the six simulation engines."""

    def __init__(self):
        self._engines: Dict[EngineDomain, BaseSimulationEngine] = {
            EngineDomain.COSMIC_STRUCTURE: CosmicStructureEngine(),
            EngineDomain.GALAXY_EVOLUTION: GalaxyEvolutionEngine(),
            EngineDomain.RELATIVISTIC_PHYSICS: RelativisticPhysicsEngine(),
            EngineDomain.GRAVITATIONAL_WAVES: GravitationalWaveEngine(),
            EngineDomain.PLANETARY_DYNAMICS: PlanetaryDynamicsEngine(),
            EngineDomain.PLANETARY_ATMOSPHERES: AtmosphericRadiativeTransferEngine(),
        }

    def get_engine(self, domain: EngineDomain) -> BaseSimulationEngine:
        if domain not in self._engines:
            raise KeyError(f"Simulation engine for domain '{domain}' not found.")
        return self._engines[domain]

    def list_available_engines(self) -> List[str]:
        return [d.value for d in self._engines.keys()]

    def run_simulation(self, domain: EngineDomain, initial_state: Dict[str, Any], **kwargs) -> SimulationResult:
        engine = self.get_engine(domain)
        return engine.forward_simulate(initial_state, **kwargs)

    def run_all_benchmark_simulations(self) -> Dict[str, SimulationResult]:
        """Runs representative physical benchmarks across all 6 engines."""
        return {
            EngineDomain.COSMIC_STRUCTURE.value: self.run_simulation(
                EngineDomain.COSMIC_STRUCTURE, {"sim_id": "COSMIC-BENCH-001", "num_particles": 500}
            ),
            EngineDomain.GALAXY_EVOLUTION.value: self.run_simulation(
                EngineDomain.GALAXY_EVOLUTION, {"galaxy_id": "GALAXY-BENCH-001", "log_halo_mass_msun": 12.2}
            ),
            EngineDomain.RELATIVISTIC_PHYSICS.value: self.run_simulation(
                EngineDomain.RELATIVISTIC_PHYSICS, {"spacetime_id": "RELATIVISTIC-BENCH-001", "mass_primary_msun": 35.0}
            ),
            EngineDomain.GRAVITATIONAL_WAVES.value: self.run_simulation(
                EngineDomain.GRAVITATIONAL_WAVES, {"event_id": "GW-BENCH-001", "m1_msun": 30.0, "m2_msun": 25.0}
            ),
            EngineDomain.PLANETARY_DYNAMICS.value: self.run_simulation(
                EngineDomain.PLANETARY_DYNAMICS, {"system_id": "PLANET-BENCH-001", "num_planets": 3, "orbits": 500}
            ),
            EngineDomain.PLANETARY_ATMOSPHERES.value: self.run_simulation(
                EngineDomain.PLANETARY_ATMOSPHERES, {"planet_name": "ATMOS-BENCH-001", "equilibrium_temp_k": 1100.0}
            ),
        }
