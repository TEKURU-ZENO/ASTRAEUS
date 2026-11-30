"""
Hamiltonian Latent Dynamics for Astraeus World Models (Programme E).
Implements symplectic transition f_phi(z_t, a_t, Delta_t) preserving
phase space volume and bounding energy drift across long horizons.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np

from engines.world_models.contracts import PhysicalLatentState


class HamiltonianLatentIntegrator:
    """
    Symplectic Verlet/Leapfrog integrator on physical latent state (q, p):
    p_{t + 1/2} = p_t - 0.5 * dt * dV/dq(q_t)
    q_{t + 1}   = q_t + dt * p_{t + 1/2} / m
    p_{t + 1}   = p_{t + 1/2} - 0.5 * dt * dV/dq(q_{t + 1})
    """

    def __init__(self, effective_mass: float = 1.0, potential_scale: float = 1.0):
        self.mass = effective_mass
        self.potential_scale = potential_scale

    def compute_hamiltonian(self, q: np.ndarray, p: np.ndarray) -> float:
        """Computes total energy H = T(p) + V(q)."""
        kinetic = 0.5 * np.sum(p ** 2) / self.mass
        potential = 0.5 * self.potential_scale * np.sum(q ** 2)
        return float(kinetic + potential)

    def potential_gradient(self, q: np.ndarray) -> np.ndarray:
        """dV/dq for harmonic / gravitational potential."""
        return self.potential_scale * q

    def step(
        self,
        current_state: PhysicalLatentState,
        action: Optional[np.ndarray] = None,
        dt: float = 0.1
    ) -> PhysicalLatentState:
        """Symplectic transition from z_t to z_{t+1}."""
        q = current_state.generalized_coordinates_q.copy()
        p = current_state.generalized_momenta_p.copy()

        # External perturbation / action a_t
        ext_force = action if action is not None else np.zeros_like(q)

        # 1. Half-step momentum kick
        p_half = p - 0.5 * dt * (self.potential_gradient(q) - ext_force)

        # 2. Full-step coordinate drift
        q_next = q + dt * (p_half / self.mass)

        # 3. Final half-step momentum kick
        p_next = p_half - 0.5 * dt * (self.potential_gradient(q_next) - ext_force)

        # Compute next energy
        h_next = self.compute_hamiltonian(q_next, p_next)

        # Evolve uncertainty covariance (grows sub-linearly under symplectic flow)
        cov_next = current_state.uncertainty_covariance * (1.0 + 0.005 * dt)

        # Thermodynamic expansion / cooling
        thermo_next = current_state.thermodynamic_state * np.exp(-0.02 * dt)

        return PhysicalLatentState(
            target_id=current_state.target_id,
            epoch_days=current_state.epoch_days + dt,
            generalized_coordinates_q=q_next,
            generalized_momenta_p=p_next,
            thermodynamic_state=thermo_next,
            hamiltonian_energy=h_next,
            uncertainty_covariance=cov_next,
        )
