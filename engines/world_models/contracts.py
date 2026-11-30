"""
Astraeus World Model and Digital Twin Contracts (Programme E).
Defines observational states, latent physical states, Hamiltonian transitions,
and bidirectional twin mappings:
z_t = E_theta(x_t)
z_{t+1} = f_phi(z_t, a_t, Delta_t)
x_hat_{t+1} = D_psi(z_{t+1})
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
import numpy as np


@dataclass
class ObservationalState:
    """State in telescope coordinate and photometric space (x_t)."""
    target_id: str
    mjd: float
    flux_values: np.ndarray  # multi-band flux array
    uncertainties: np.ndarray
    filters: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PhysicalLatentState:
    """State in invariant physical coordinate space (z_t)."""
    target_id: str
    epoch_days: float
    generalized_coordinates_q: np.ndarray  # position / scale factor / radius
    generalized_momenta_p: np.ndarray      # velocity / expansion rate / momentum
    thermodynamic_state: np.ndarray        # temperature, density, entropy
    hamiltonian_energy: float
    uncertainty_covariance: np.ndarray


@dataclass
class WorldModelRollout:
    """Autoregressive multi-step latent rollout result."""
    target_id: str
    num_steps: int
    dt_days: float
    latent_trajectory: List[PhysicalLatentState]
    predicted_observations: List[ObservationalState]
    energy_conservation_drift: float
    cumulative_uncertainty: List[float]
    is_stable: bool
