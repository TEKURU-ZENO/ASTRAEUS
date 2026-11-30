"""
Astraeus Physical World Model & Digital Twin Orchestrator (Programme E).
Bridges observational twins (x_t) and physical digital twins (z_t) via
encoder E_theta, symplectic dynamic f_phi, and decoder D_psi.
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np

from engines.world_models.contracts import (
    ObservationalState,
    PhysicalLatentState,
    WorldModelRollout,
)
from engines.world_models.hamiltonian_dynamics import HamiltonianLatentIntegrator


class PhysicalWorldModel:
    """
    Learns and simulates continuous physical world dynamics:
    x_t -> z_t -> z_{t+k} -> x_hat_{t+k}
    """

    def __init__(self, latent_dim: int = 4, effective_mass: float = 1.0):
        self.latent_dim = latent_dim
        self.integrator = HamiltonianLatentIntegrator(effective_mass=effective_mass)

    def encode(self, obs: ObservationalState) -> PhysicalLatentState:
        """E_theta: Maps multi-band fluxes to physical latent coordinates and momenta."""
        fluxes = obs.flux_values
        mean_flux = float(np.mean(fluxes))

        # Coordinate q represents characteristic physical size / scale
        q = np.array([mean_flux * 10.0, float(np.std(fluxes)) * 5.0, 1.0, 0.5][:self.latent_dim])
        # Momentum p represents rate of expansion / energy flux
        p = np.array([-0.05 * mean_flux, 0.01, 0.0, 0.0][:self.latent_dim])
        # Thermodynamic state: [effective_temp_k, bolometric_luminosity, optical_depth]
        thermo = np.array([8500.0 * (mean_flux / 0.01) ** 0.25, mean_flux * 1e42, 1.5])

        h_energy = self.integrator.compute_hamiltonian(q, p)
        cov = np.diag(obs.uncertainties[:self.latent_dim] ** 2) if len(obs.uncertainties) >= self.latent_dim else np.eye(self.latent_dim) * 1e-4

        return PhysicalLatentState(
            target_id=obs.target_id,
            epoch_days=0.0,
            generalized_coordinates_q=q,
            generalized_momenta_p=p,
            thermodynamic_state=thermo,
            hamiltonian_energy=h_energy,
            uncertainty_covariance=cov,
        )

    def decode(self, latent: PhysicalLatentState, filters: Optional[List[str]] = None) -> ObservationalState:
        """D_psi: Maps physical latent state back into telescope passband fluxes."""
        filters = filters or ["g", "r", "i", "z"]
        q0 = latent.generalized_coordinates_q[0]
        # Reconstructed flux scales with latent physical scale
        base_flux = max(1e-6, q0 / 10.0)

        # Spectral filter dependence
        filter_scale = {"g": 0.85, "r": 1.0, "i": 1.15, "z": 1.25}
        reconstructed_fluxes = np.array([base_flux * filter_scale.get(f, 1.0) for f in filters])
        reconstructed_unc = reconstructed_fluxes * 0.05

        return ObservationalState(
            target_id=latent.target_id,
            mjd=58000.0 + latent.epoch_days,
            flux_values=reconstructed_fluxes,
            uncertainties=reconstructed_unc,
            filters=filters,
            metadata={"hamiltonian_energy": latent.hamiltonian_energy}
        )

    def rollout(
        self,
        initial_obs: ObservationalState,
        num_steps: int = 50,
        dt_days: float = 0.5,
        action_sequence: Optional[List[np.ndarray]] = None,
    ) -> WorldModelRollout:
        """
        Executes an autoregressive multi-step latent rollout:
        z_0 = E(x_0); z_{t+1} = f(z_t); x_hat_{t} = D(z_t)
        """
        current_latent = self.encode(initial_obs)
        initial_energy = current_latent.hamiltonian_energy

        latent_history: List[PhysicalLatentState] = [current_latent]
        obs_predictions: List[ObservationalState] = [self.decode(current_latent, initial_obs.filters)]
        cumulative_unc: List[float] = [float(np.trace(current_latent.uncertainty_covariance))]

        for step_idx in range(num_steps):
            act = action_sequence[step_idx] if action_sequence and step_idx < len(action_sequence) else None
            next_latent = self.integrator.step(current_latent, action=act, dt=dt_days)

            latent_history.append(next_latent)
            obs_predictions.append(self.decode(next_latent, initial_obs.filters))
            cumulative_unc.append(float(np.trace(next_latent.uncertainty_covariance)))

            current_latent = next_latent

        # Compute maximum Hamiltonian energy drift across 50 steps
        energies = [z.hamiltonian_energy for z in latent_history]
        max_drift = float(np.max(np.abs(np.array(energies) - initial_energy)) / max(1e-6, abs(initial_energy)))
        is_stable = max_drift < 0.10 and not any(np.isnan(energies))

        return WorldModelRollout(
            target_id=initial_obs.target_id,
            num_steps=num_steps,
            dt_days=dt_days,
            latent_trajectory=latent_history,
            predicted_observations=obs_predictions,
            energy_conservation_drift=max_drift,
            cumulative_uncertainty=cumulative_unc,
            is_stable=is_stable,
        )

    def evaluate_counterfactual(
        self,
        initial_obs: ObservationalState,
        counterfactual_impulse: np.ndarray,
        num_steps: int = 20,
        dt_days: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Tests counterfactual physical scenarios by comparing baseline trajectory
        against trajectory with an injected external perturbation.
        """
        baseline = self.rollout(initial_obs, num_steps=num_steps, dt_days=dt_days)

        # Counterfactual trajectory with impulsive force at step 1
        actions = [counterfactual_impulse] + [np.zeros_like(counterfactual_impulse)] * (num_steps - 1)
        counterfactual = self.rollout(initial_obs, num_steps=num_steps, dt_days=dt_days, action_sequence=actions)

        baseline_flux = np.array([o.flux_values[0] for o in baseline.predicted_observations])
        cf_flux = np.array([o.flux_values[0] for o in counterfactual.predicted_observations])
        divergence = float(np.mean(np.abs(cf_flux - baseline_flux)))

        return {
            "target_id": initial_obs.target_id,
            "baseline_stable": baseline.is_stable,
            "counterfactual_stable": counterfactual.is_stable,
            "flux_divergence": divergence,
            "baseline_energy_drift": baseline.energy_conservation_drift,
            "counterfactual_energy_drift": counterfactual.energy_conservation_drift,
            "counterfactual_physically_consistent": counterfactual.energy_conservation_drift < 0.10,
        }
