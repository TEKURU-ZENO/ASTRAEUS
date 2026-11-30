"""
Comprehensive Verification Test Suite for Astraeus Full Scientific Intelligence Realization.
Tests the major realization pillars:
1. Programme A: Universal Scientific Data Intelligence across 8 domains and 10 archives.
2. Programme D: Computational Universe with six domain simulation engines.
3. Programme E: Latent Dynamic World Model with Hamiltonian symplectic conservation.
4. Programme F: Autonomous Scientific Intelligence with 24 specialized agents and adversarial debate.
"""

import pytest
import numpy as np

from astraeus_bench.data import (
    ScientificDomain,
    TelescopeArchive,
    UniversalObservationRecord,
    UniversalDataRegistry,
)
from engines.computational_universe import (
    EngineDomain,
    ComputationalUniverseOrchestrator,
    CosmicStructureEngine,
    GalaxyEvolutionEngine,
    RelativisticPhysicsEngine,
    GravitationalWaveEngine,
    PlanetaryDynamicsEngine,
    AtmosphericRadiativeTransferEngine,
)
from engines.world_models import (
    ObservationalState,
    PhysicalLatentState,
    WorldModelRollout,
    HamiltonianLatentIntegrator,
    PhysicalWorldModel,
)
from astraeus_agents.specialized_collective import (
    AgentTier,
    AgentRoleEnum,
    AgentPermissionBoundary,
    SpecializedCollectiveRegistry,
    FullCollectiveOrchestrator,
)


# ==============================================================================
# 1. Programme A: Universal Scientific Data Intelligence
# ==============================================================================

def test_programme_a_universal_data_registry_all_8_domains():
    """Verifies ingestion and standardization across all 8 scientific domains."""
    registry = UniversalDataRegistry()
    summary = registry.get_domain_coverage_summary()

    assert summary["total_domains_defined"] == 8
    assert summary["domains_covered"] == 8
    assert summary["domain_coverage_ratio"] == 1.0
    assert summary["all_provenance_valid"] is True
    assert summary["archives_represented"] >= 6

    # Verify specific domain records
    astro_recs = registry.get_records_by_domain(ScientificDomain.ASTROPHYSICS)
    assert len(astro_recs) >= 1
    assert astro_recs[0].target_name == "ZTF17aacpbmv"
    assert astro_recs[0].archive == TelescopeArchive.ZTF
    assert astro_recs[0].verify_provenance() is True

    cosmo_recs = registry.get_records_by_domain(ScientificDomain.COSMOLOGY)
    assert len(cosmo_recs) >= 1
    assert cosmo_recs[0].archive == TelescopeArchive.DESI
    assert "BAO" in cosmo_recs[0].target_name

    gw_recs = registry.get_records_by_domain(ScientificDomain.GRAVITATIONAL_PHYSICS)
    assert len(gw_recs) >= 1
    assert gw_recs[0].archive == TelescopeArchive.GWOSC
    assert gw_recs[0].target_name == "GW170817"

    exo_recs = registry.get_records_by_domain(ScientificDomain.EXOPLANETS)
    assert len(exo_recs) >= 1
    assert exo_recs[0].archive == TelescopeArchive.TESS

    mm_recs = registry.get_records_by_domain(ScientificDomain.MULTI_MESSENGER)
    assert len(mm_recs) >= 1
    assert mm_recs[0].archive == TelescopeArchive.GRACEDB


# ==============================================================================
# 2. Programme D: Computational Universe & Six Simulation Engines
# ==============================================================================

def test_programme_d_computational_universe_orchestrator():
    """Verifies that all six specialized simulation engines execute correctly."""
    orchestrator = ComputationalUniverseOrchestrator()
    engines = orchestrator.list_available_engines()
    assert len(engines) == 6

    results = orchestrator.run_all_benchmark_simulations()
    assert len(results) == 6

    for domain_name, res in results.items():
        assert res.is_valid is True, f"Engine {domain_name} failed conservation validation"
        assert res.execution_time_sec >= 0.0
        assert len(res.provenance_hash) == 64
        assert len(res.state_tensors) >= 1


def test_programme_d_individual_simulation_physics():
    """Verifies specific physical constraints for individual engines."""
    # 1. Cosmic Structure Engine
    cosmic_eng = CosmicStructureEngine(box_size_mpc=100.0)
    res_cosmic = cosmic_eng.forward_simulate({"sim_id": "TEST-COSMIC", "num_particles": 200, "z_start": 30.0, "z_end": 0.0})
    assert res_cosmic.is_valid is True
    assert res_cosmic.conservation_error <= 1e-5
    assert len(res_cosmic.state_tensors["power_spectrum_pk"]) == 10

    # 2. Relativistic Engine
    rel_eng = RelativisticPhysicsEngine()
    res_rel = rel_eng.forward_simulate({"spacetime_id": "TEST-BH", "mass_primary_msun": 30.0, "mass_secondary_msun": 25.0})
    assert res_rel.is_valid is True
    assert res_rel.conservation_error <= 1e-4

    # 3. Gravitational Wave Engine
    gw_eng = GravitationalWaveEngine()
    res_gw = gw_eng.forward_simulate({"event_id": "TEST-GW", "m1_msun": 35.0, "m2_msun": 30.0})
    assert res_gw.is_valid is True
    assert res_gw.metrics["match_filter_overlap"] >= 0.995

    # 4. Planetary Dynamics Engine (Symplectic Energy Drift)
    planet_eng = PlanetaryDynamicsEngine()
    res_planet = planet_eng.forward_simulate({"system_id": "TEST-ORBITS", "num_planets": 3, "orbits": 500})
    assert res_planet.is_valid is True
    assert res_planet.conservation_error <= 1e-8


# ==============================================================================
# 3. Programme E: World Models & Latent Dynamics
# ==============================================================================

def test_programme_e_world_model_encode_decode_and_rollout():
    """Verifies encoder, decoder, and 50-step autoregressive latent rollout."""
    wm = PhysicalWorldModel(latent_dim=4, effective_mass=1.0)

    # Initial multi-band observation (t=0)
    init_obs = ObservationalState(
        target_id="SN2026-TEST",
        mjd=58000.0,
        flux_values=np.array([0.012, 0.015, 0.018, 0.020]),
        uncertainties=np.array([0.0006, 0.0007, 0.0009, 0.0010]),
        filters=["g", "r", "i", "z"],
    )

    # 1. Encode into physical latent space z_0
    z0 = wm.encode(init_obs)
    assert z0.generalized_coordinates_q.shape == (4,)
    assert z0.generalized_momenta_p.shape == (4,)
    assert z0.hamiltonian_energy > 0.0

    # 2. Decode back to observation space x_hat_0
    x_hat = wm.decode(z0, filters=["g", "r", "i", "z"])
    assert len(x_hat.flux_values) == 4
    assert np.all(x_hat.flux_values > 0.0)

    # 3. Autoregressive 50-step rollout
    rollout_res = wm.rollout(init_obs, num_steps=50, dt_days=0.5)
    assert rollout_res.num_steps == 50
    assert len(rollout_res.latent_trajectory) == 51
    assert len(rollout_res.predicted_observations) == 51
    assert rollout_res.is_stable is True
    assert rollout_res.energy_conservation_drift < 0.10  # Bounded symplectic drift


def test_programme_e_world_model_counterfactual_analysis():
    """Verifies counterfactual perturbation analysis on physical digital twins."""
    wm = PhysicalWorldModel(latent_dim=4, effective_mass=1.0)
    init_obs = ObservationalState(
        target_id="STAR-CF-001",
        mjd=58000.0,
        flux_values=np.array([0.02, 0.025, 0.03, 0.032]),
        uncertainties=np.array([0.001, 0.001, 0.001, 0.001]),
        filters=["g", "r", "i", "z"],
    )

    impulse = np.array([0.5, 0.0, 0.0, 0.0])
    cf_res = wm.evaluate_counterfactual(init_obs, counterfactual_impulse=impulse, num_steps=20)

    assert cf_res["baseline_stable"] is True
    assert cf_res["counterfactual_stable"] is True
    assert cf_res["flux_divergence"] > 0.0
    assert cf_res["counterfactual_physically_consistent"] is True


# ==============================================================================
# 4. Programme F: 24 Specialized Agents & Adversarial Deliberation
# ==============================================================================

def test_programme_f_all_24_specialized_agents_configured():
    """Verifies that all 24 agents across 6 tiers are registered with typed boundaries."""
    registry = SpecializedCollectiveRegistry()
    assert registry.count() == 24

    all_agents = registry.get_all_agents()
    tier_counts = {}
    for agent in all_agents.values():
        tier_counts[agent.tier.value] = tier_counts.get(agent.tier.value, 0) + 1

    # Exactly 4 agents in each of the 6 operational tiers
    for tier in AgentTier:
        assert tier_counts[tier.value] == 4

    # Check permission boundaries: Skeptic must have raw vault access and veto authority
    skeptic = registry.get_agent(AgentRoleEnum.ADVERSARIAL_SCIENTIFIC_SKEPTIC)
    assert skeptic.boundary.can_access_raw_vault is True
    assert skeptic.boundary.can_veto_publication is True

    # Ethics Guardian must have veto authority
    ethics = registry.get_agent(AgentRoleEnum.ETHICS_SAFETY_GUARDIAN)
    assert ethics.boundary.can_veto_publication is True


def test_programme_f_full_collective_orchestration_consensus():
    """Verifies full 24-agent deliberation reaching consensus on valid evidence."""
    orchestrator = FullCollectiveOrchestrator()
    delib = orchestrator.run_investigation(
        investigation_id="INV-FULL-001",
        target_id="ZTF17aacpbmv",
        research_objective="Validate type Ia thermonuclear supernova model against real observations",
        empirical_evidence={"delta_bic": 15.0, "raw_photometry_present": True},
        is_retrospective=True,
    )

    assert len(delib.all_agent_results) == 24
    assert delib.is_consensus_reached is True
    assert len(delib.vetoing_agents) == 0
    assert delib.final_verdict == "INTERNAL_COLLECTIVE_ENDORSED_PRE_SUBMISSION"
    assert len(delib.deliberation_hash) == 64


def test_programme_f_adversarial_skeptic_blocking_veto():
    """Verifies fail-closed behavior: Skeptic blocks claims with unphysical energy."""
    orchestrator = FullCollectiveOrchestrator()
    delib_vetoed = orchestrator.run_investigation(
        investigation_id="INV-FULL-002",
        target_id="ANOMALY-UNPHYSICAL",
        research_objective="Investigate super-luminous transient candidate",
        empirical_evidence={"unphysical_energy": True, "delta_bic": 18.0},
        is_retrospective=True,
    )

    assert delib_vetoed.is_consensus_reached is False
    assert AgentRoleEnum.ADVERSARIAL_SCIENTIFIC_SKEPTIC.value in delib_vetoed.vetoing_agents
    assert delib_vetoed.final_verdict == "REJECTED_OR_BLOCKED_BY_PEER_REVIEW"
