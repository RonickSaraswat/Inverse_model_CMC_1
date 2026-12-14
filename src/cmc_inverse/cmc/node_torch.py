"""Differentiable PyTorch CMC dynamics for the Stage 4 inverse architecture.

Re-implements cmc_inverse/cmc/node.py as batched autograd-compatible tensors so that
gradients flow through the simulation — required for the predictive
error-correction loop and end-to-end training.

Design contract:
- CMC parameters are passed as tensors (not nn.Parameters) so the inference
  network treats them as latent variables and differentiates through them.
- `cmc_derivatives` is a pure function; the simulation loop lives in
  `CMCSimulator.forward`.
- Parameters are packed into a flat vector of length N_PARAMS = 19:
      [tau_e, tau_i, H_e, H_i, g0..g8, s0..s5]
  matching the gain indexing in cmc.py _default_gains(). ``g0..g8`` are the nine
  between-population intrinsic projections; ``s0..s5`` are the six within-population
  recurrent (self) connections, one per population, applied on the diagonal of W.

Self-connections (added 2026-07-26)
-----------------------------------
Recurrent self-connections in the canonical microcircuit are *universally
inhibitory* — in SPM12's ``spm_fx_cmc.m`` the four self terms (ss->ss, ii->ii,
sp->sp, dp->dp) all enter with a negative sign. We follow that convention here:
every population carries one self-connection, negated inside ``_build_W``.

Two consequences matter for the E/I estimands:

* the self-connections of the *inhibitory* populations (I_s, I_g, I_d) are the
  model's only I->I edges, i.e. the only disinhibitory (E/I-increasing) class
  besides recurrent excitation. Without them the E/I sign taxonomy is incomplete.
* the self-connection of the superficial pyramidal population is the *pyramidal
  self-inhibition* parameter that the DCM literature actually reports as its E/I
  readout (Adams et al. 2022, Biol Psychiatry 91(2):202-215; Hauke et al. 2025
  parameterise exactly the E and I self-connections as ``g_ee``/``g_ii``).
- `constrain_params` maps unconstrained network outputs to positive values
  via softplus + floor, keeping the physics stable.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

# Population indices — must match cmc_inverse/cmc/node.py
_IDX_ES: int = 0
_IDX_IS: int = 1
_IDX_EG: int = 2
_IDX_IG: int = 3
_IDX_ED: int = 4
_IDX_ID: int = 5

N_POPS: int = 6
N_STATE: int = 12  # v (6) + u (6)
N_SELF: int = 6  # one recurrent self-connection per population
N_PARAMS: int = 19  # tau_e, tau_i, H_e, H_i, g0..g8, s0..s5

# Parameter indices inside the N_PARAMS vector
_P_TAU_E: int = 0
_P_TAU_I: int = 1
_P_H_E: int = 2
_P_H_I: int = 3
_P_GAINS: slice = slice(4, 19)  # 9 between-population gains + 6 self-connections
_P_CROSS: slice = slice(0, 9)  # within the gains block: g0..g8
_P_SELF: slice = slice(9, 15)  # within the gains block: s0..s5, indexed by population

# Sigmoid constants — match populations.py
_R_MAX: float = 5e-3
_RHO: float = 0.56
_V0: float = 6.0

# Tonic extrinsic background drive (ms^-1), the Jansen-Rit p(t) term.
#
# Without it the network is driven only by inter-regional coupling starting from
# the zero-state resting rate S(0) = 0.168 Hz, so it settles ~1-2 orders of
# magnitude below cortical resting rates and sits deep in the lower tail of the
# sigmoid, at 12-17% of peak input-output gain. Every intrinsic coupling
# parameter's influence on the observable is attenuated by that factor before any
# identifiability question is posed.
#
# Jansen & Rit's canonical background input is p(t) = 120-320 pulses/s
# = 0.12-0.32 ms^-1. At the steady state of the alpha-kernel ODE,
# v = H*tau*p, so with H_e = 4 mV and tau_e = 4 ms a drive of 0.375 ms^-1 places
# the population exactly at the sigmoid centre v_0 = 6 mV. The intrinsic gains of
# this model are already Jansen-Rit derived (33.75 = 0.25 x 135), so restoring
# this term completes that parameterisation rather than introducing a new one.
#
# Default 0.0 reproduces the pre-2026-07-27 behaviour exactly.
DEFAULT_BACKGROUND_DRIVE: float = 0.0

# Population receiving the extrinsic drive. In the canonical microcircuit the
# driving (thalamic / feedforward) input arrives at the granular layer, i.e. the
# spiny-stellate population (Bastos et al. 2012), which is E_g here.
DEFAULT_BACKGROUND_DRIVE_POP: int = _IDX_EG

# Default values in constrained (positive) space, matching cmc.py defaults
DEFAULT_PARAMS: list[float] = [
    4.0,  # tau_e  (ms)
    16.0,  # tau_i  (ms)
    4.0,  # H_e    (mV)
    32.0,  # H_i    (mV)
    33.75,  # g0: I_s → E_s (inhibitory sign applied inside _build_W)
    128.0,  # g1: E_g → E_s
    128.0,  # g2: E_d → E_s
    33.75,  # g3: E_s → I_s
    33.75,  # g4: I_g → E_g
    33.75,  # g5: E_g → I_g
    128.0,  # g6: E_s → E_d
    33.75,  # g7: I_d → E_d
    33.75,  # g8: E_d → I_d
    # Self-connections, universally inhibitory (sign applied in _build_W).
    # Set at the canonical local-inhibitory gain, which is the same order as the
    # between-population terms — matching SPM12 spm_fx_cmc.m, where the self
    # terms (4,4,4,1) sit inside the same 1-8 band as the cross terms.
    33.75,  # s0: E_s → E_s  (superficial pyramidal self-inhibition)
    33.75,  # s1: I_s → I_s  (I→I: disinhibition)
    33.75,  # s2: E_g → E_g
    33.75,  # s3: I_g → I_g  (I→I: disinhibition)
    33.75,  # s4: E_d → E_d  (deep pyramidal self-inhibition)
    33.75,  # s5: I_d → I_d  (I→I: disinhibition)
]


# Physical bounds (low, high) per CMC parameter. Each row is one parameter in
# the canonical order: tau_e, tau_i, H_e, H_i, then 9 gains g0..g8.
#
# Bounds are chosen wider than the simulator's sampling distribution so that
# the inverse model can represent values slightly outside the training range
# without saturating. Under a unit-Gaussian prior on the unconstrained vector,
# raw ~ 0 decodes to the midpoint of each parameter's range — so the encoder
# does not need to produce large unconstrained values (and incur a quadratic
# KL penalty) to reach physical values like H_i = 32.
PARAM_BOUNDS: list[tuple[float, float]] = [
    (2.0, 8.0),  # tau_e   — simulator samples [3, 6]
    (8.0, 30.0),  # tau_i   — simulator samples [12, 20]
    (2.0, 8.0),  # H_e     — simulator samples [3, 6]
    (15.0, 60.0),  # H_i     — simulator samples [24, 40]
    (5.0, 100.0),  # g0  I_s -> E_s   (default 33.75)
    (50.0, 250.0),  # g1  E_g -> E_s   (default 128)
    (50.0, 250.0),  # g2  E_d -> E_s   (default 128)
    (5.0, 100.0),  # g3  E_s -> I_s
    (5.0, 100.0),  # g4  I_g -> E_g
    (5.0, 100.0),  # g5  E_g -> I_g
    (50.0, 250.0),  # g6  E_s -> E_d   (default 128)
    (5.0, 100.0),  # g7  I_d -> E_d
    (5.0, 100.0),  # g8  E_d -> I_d
    (5.0, 100.0),  # s0  E_s -> E_s  (self, inhibitory)
    (5.0, 100.0),  # s1  I_s -> I_s  (self, inhibitory)
    (5.0, 100.0),  # s2  E_g -> E_g  (self, inhibitory)
    (5.0, 100.0),  # s3  I_g -> I_g  (self, inhibitory)
    (5.0, 100.0),  # s4  E_d -> E_d  (self, inhibitory)
    (5.0, 100.0),  # s5  I_d -> I_d  (self, inhibitory)
]

_PARAM_LOW = torch.tensor([lo for lo, _ in PARAM_BOUNDS], dtype=torch.float32)
_PARAM_HIGH = torch.tensor([hi for _, hi in PARAM_BOUNDS], dtype=torch.float32)
_PARAM_RANGE = _PARAM_HIGH - _PARAM_LOW


# Simulator sampling ranges in physical space, in the same canonical order as
# PARAM_BOUNDS. tau_e, tau_i, H_e, H_i are drawn uniformly inside these
# intervals by training.simulate. Gains g0..g8 are currently held at their
# canonical default values (no variation across samples), so a near-delta
# prior is appropriate for them.
PARAM_SAMPLING: list[tuple[float, float]] = [
    (3.0, 6.0),  # tau_e
    (12.0, 20.0),  # tau_i
    (3.0, 6.0),  # H_e
    (24.0, 40.0),  # H_i
    (33.75, 33.75),  # g0
    (128.0, 128.0),  # g1
    (128.0, 128.0),  # g2
    (33.75, 33.75),  # g3
    (33.75, 33.75),  # g4
    (33.75, 33.75),  # g5
    (128.0, 128.0),  # g6
    (33.75, 33.75),  # g7
    (33.75, 33.75),  # g8
    (33.75, 33.75),  # s0
    (33.75, 33.75),  # s1
    (33.75, 33.75),  # s2
    (33.75, 33.75),  # s3
    (33.75, 33.75),  # s4
    (33.75, 33.75),  # s5
]


def _raw_prior_moments(n_grid: int = 4096, std_floor: float = 0.05) -> tuple[Tensor, Tensor]:
    """Per-parameter mean and std of the raw (pre-sigmoid-affine) distribution
    implied by uniform sampling in physical space.

    For each parameter we evaluate the inverse transform on a dense grid of
    physical values inside the sampling interval and take empirical moments.
    Returns tensors of shape [N_PARAMS]. Std is floored so degenerate fixed
    parameters (lo == hi) give a tight but non-zero Gaussian prior.
    """
    lo = torch.tensor([s[0] for s in PARAM_SAMPLING], dtype=torch.float32)
    hi = torch.tensor([s[1] for s in PARAM_SAMPLING], dtype=torch.float32)
    grid = torch.linspace(0.0, 1.0, n_grid + 2)[1:-1]
    samples = lo[:, None] + (hi - lo)[:, None] * grid[None, :]
    u = ((samples - _PARAM_LOW[:, None]) / _PARAM_RANGE[:, None]).clamp(1e-4, 1 - 1e-4)
    raw = torch.log(u / (1 - u))
    mean = raw.mean(dim=1)
    std = raw.std(dim=1, unbiased=False).clamp_min(std_floor)
    return mean, std


# Moments of the data-matched prior on the unconstrained CMC parameter vector.
# These are precomputed at import time so the KL term can use closed-form
# Gaussian-to-Gaussian divergence without re-running the integration.
#
# Precomputing at import is what makes ``refresh_raw_prior_moments`` necessary:
# anything that moves the operating point after import moves the *draw* without
# moving these, and the two silently disagree. See that function.
THETA_PRIOR_MEAN, THETA_PRIOR_STD = _raw_prior_moments()
THETA_PRIOR_LOG_STD = THETA_PRIOR_STD.log()


def set_param_sampling_interval(index: int, low: float, high: float) -> None:
    """Redeclare the physical interval a parameter is sampled from.

    ``PARAM_SAMPLING`` is mutated in place rather than rebound so that any module
    holding a reference to the list observes the change.
    """

    if not 0 <= int(index) < N_PARAMS:
        raise ValueError(f"index must be in [0, {N_PARAMS}), got {index}")
    if not math.isfinite(low) or not math.isfinite(high) or high < low:
        raise ValueError(f"invalid sampling interval ({low}, {high})")
    PARAM_SAMPLING[int(index)] = (float(low), float(high))


def set_param_bounds_interval(index: int, low: float, high: float) -> None:
    """Redeclare the physical box a parameter is represented in.

    Unlike ``set_param_sampling_interval`` this touches the *parameterisation*,
    not the draw: ``PARAM_BOUNDS`` defines the sigmoid-affine map between raw and
    physical coordinates, so moving it moves ``theta_raw`` for a fixed physical
    value, the log metric, and the raw prior moments derived from the sampling
    intervals. Callers must follow this with ``refresh_raw_prior_moments()``.

    Why the derived tensors are mutated rather than rebound
    ------------------------------------------------------
    ``_PARAM_LOW``, ``_PARAM_HIGH`` and ``_PARAM_RANGE`` are computed once at
    import, and at least four modules bind them by name at module scope
    (``evaluation.prior_collapse``, ``scripts.run_b0_prior_collapse``,
    ``scripts.run_estimable_direction_naming``, ``scripts.run_ei_identifiability``).
    Rebinding here would leave every one of those holding the old box while the
    node used the new one -- the same class of silent two-declaration defect that
    ``refresh_raw_prior_moments`` exists to fix. ``copy_`` means every holder of
    the object sees the change.

    The self-connection floor is the motivating case: ``PARAM_BOUNDS`` for s0-s5
    is ``(5.0, 100.0)`` while every self-gain that passes the admissibility gate
    lies below 5.0, so the admissible and representable sets are disjoint and the
    anchor clamps. The floor is not a physiological constraint -- the block
    comment above ``PARAM_BOUNDS`` derives it from encoder saturation and KL cost
    -- so it is a legitimate thing to vary.
    """

    if not 0 <= int(index) < N_PARAMS:
        raise ValueError(f"index must be in [0, {N_PARAMS}), got {index}")
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError(f"invalid bounds interval ({low}, {high}); need high > low")
    PARAM_BOUNDS[int(index)] = (float(low), float(high))
    with torch.no_grad():
        _PARAM_LOW[int(index)] = float(low)
        _PARAM_HIGH[int(index)] = float(high)
        _PARAM_RANGE.copy_(_PARAM_HIGH - _PARAM_LOW)


def refresh_raw_prior_moments() -> tuple[Tensor, Tensor]:
    """Re-derive ``THETA_PRIOR_*`` from the current ``PARAM_SAMPLING``, in place.

    Why in place, and why this exists at all
    ----------------------------------------
    The raw prior moments are computed once at import from ``PARAM_SAMPLING``.
    The *draw*, however, reads ``cmc.node._default_gains()``, which the operating
    -point helpers patch at run time. Those are two independent declarations of
    the same sampling distribution, and nothing kept them in agreement: patching
    the self-connection gain from the canonical 33.75 to the anchor's 1.6875
    moved every drawn ``s0..s5`` to raw -9.2102 while this prior went on
    asserting -0.8348 with a standard deviation of 0.05 -- a 167.5-sigma
    disagreement on six of nineteen parameters, in every region. Any fit run that
    way is pulled to a prior mean the data were never generated near, and its
    truth z-scores measure the bug rather than the inference.

    The update is done with ``copy_`` rather than by rebinding the module
    attributes because ``evaluation.prior_collapse`` imports
    ``THETA_PRIOR_LOG_STD`` at module scope. Rebinding would leave that copy
    stale and reintroduce exactly the class of defect this function fixes;
    mutating the tensors means every holder of the object sees the new values.

    Returns the refreshed ``(mean, std)`` for convenience.
    """

    mean, std = _raw_prior_moments()
    with torch.no_grad():
        THETA_PRIOR_MEAN.copy_(mean)
        THETA_PRIOR_STD.copy_(std)
        THETA_PRIOR_LOG_STD.copy_(std.log())
    return THETA_PRIOR_MEAN, THETA_PRIOR_STD


def raw_value_of_physical(index: int, physical: float) -> float:
    """Return the raw (pre-sigmoid-affine) coordinate of a physical value.

    Used to state what the prior mean *should* be for a pinned parameter, so a
    patch can be verified rather than assumed to have taken effect.
    """

    low = float(_PARAM_LOW[int(index)])
    rng = float(_PARAM_RANGE[int(index)])
    u = min(max((float(physical) - low) / rng, 1e-4), 1 - 1e-4)
    return float(math.log(u / (1.0 - u)))


def constrain_params(params_raw: Tensor) -> Tensor:
    """Map unconstrained network output to physical CMC parameters.

    Per-parameter sigmoid-affine:  constrained = low + (high - low) * sigmoid(raw).

    Each of the 13 parameters has its own (low, high) bound from PARAM_BOUNDS,
    matched to the simulator's physical units. With raw ~ 0, the output is the
    midpoint of the parameter's range — which means a unit-Gaussian prior on
    the unconstrained vector places its mass over the entire physical range.
    """
    low = _PARAM_LOW.to(dtype=params_raw.dtype, device=params_raw.device)
    rng = _PARAM_RANGE.to(dtype=params_raw.dtype, device=params_raw.device)
    return low + rng * torch.sigmoid(params_raw)


def default_params_raw(dtype: torch.dtype = torch.float32) -> Tensor:
    """Return the unconstrained vector that decodes to DEFAULT_PARAMS.

    Inverse of  constrained = low + range * sigmoid(raw)  is the logit:
        raw = log(u / (1 - u)),  u = (constrained - low) / range
    """
    p = torch.tensor(DEFAULT_PARAMS, dtype=dtype)
    low = _PARAM_LOW.to(dtype=dtype)
    rng = _PARAM_RANGE.to(dtype=dtype)
    u = ((p - low) / rng).clamp(1e-4, 1 - 1e-4)
    return torch.log(u / (1 - u))


def sigmoid_cmc(v: Tensor) -> Tensor:
    """CMC firing-rate sigmoid S(v) = r_max / (1 + exp(-rho*(v - v0)))."""
    out: Tensor = _R_MAX / (1.0 + torch.exp(-_RHO * (v - _V0)))
    return out


def _build_W(gains: Tensor) -> Tensor:
    """Construct per-region weight matrix W from gains.

    Args:
        gains: [..., 15] non-negative gain scalars — nine between-population
            projections g0..g8 followed by six self-connections s0..s5, one per
            population in the canonical index order (E_s, I_s, E_g, I_g, E_d, I_d).

    Returns:
        W: [..., 6, 6]  row=target, col=source; inhibitory edges are negated here

    The six diagonal terms are the recurrent self-connections and are negated
    unconditionally: in the canonical microcircuit, self-connections are
    universally inhibitory regardless of whether the population is excitatory or
    inhibitory (SPM12 ``spm_fx_cmc.m``). A self-connection on an inhibitory
    population is therefore an I->I edge, whose net effect is disinhibition.
    """
    batch = gains.shape[:-1]
    W = torch.zeros(*batch, 6, 6, dtype=gains.dtype, device=gains.device)
    W[..., 0, 1] = -gains[..., 0]  # I_s → E_s  (inhibitory)
    W[..., 0, 2] = gains[..., 1]  # E_g → E_s
    W[..., 0, 4] = gains[..., 2]  # E_d → E_s
    W[..., 1, 0] = gains[..., 3]  # E_s → I_s
    W[..., 2, 3] = -gains[..., 4]  # I_g → E_g  (inhibitory)
    W[..., 3, 2] = gains[..., 5]  # E_g → I_g
    W[..., 4, 0] = gains[..., 6]  # E_s → E_d
    W[..., 4, 5] = -gains[..., 7]  # I_d → E_d  (inhibitory)
    W[..., 5, 4] = gains[..., 8]  # E_d → I_d
    for pop in range(N_POPS):  # self-connections, universally inhibitory
        W[..., pop, pop] = -gains[..., 9 + pop]
    return W


def cmc_derivatives(
    state: Tensor,
    ext_input: Tensor,
    params: Tensor,
    cortical_mask: Tensor | None = None,
) -> Tensor:
    """CMC ODE right-hand side for a batch of regions.

    Implements (model_spec.md Section 3):
        r_k = S(v_k)
        dv_k/dt = u_k
        du_k/dt = kappa_k * H_k * (sum_j W[k,j]*r_j + ext_k) - 2*kappa_k*u_k - kappa_k^2*v_k

    Args:
        state:        [..., 12] — [v_0..v_5, u_0..u_5]
        ext_input:    [..., 6]  — per-population external drive in ms⁻¹
        params:       [..., N_PARAMS] — constrained (positive) CMC parameters
        cortical_mask:[..., 6] — binary mask silencing inactive populations

    Returns:
        dstate: [..., 12]
    """
    v = state[..., :N_POPS]  # [..., 6]
    u = state[..., N_POPS:]  # [..., 6]

    # Expand scalar time constants to per-population vectors
    tau_e = params[..., _P_TAU_E : _P_TAU_E + 1]
    tau_i = params[..., _P_TAU_I : _P_TAU_I + 1]
    H_e = params[..., _P_H_E : _P_H_E + 1]
    H_i = params[..., _P_H_I : _P_H_I + 1]

    kappa_e = 1.0 / tau_e
    kappa_i = 1.0 / tau_i

    # E/I alternating: E_s(0), I_s(1), E_g(2), I_g(3), E_d(4), I_d(5)
    kappa = torch.cat([kappa_e, kappa_i, kappa_e, kappa_i, kappa_e, kappa_i], dim=-1)
    H = torch.cat([H_e, H_i, H_e, H_i, H_e, H_i], dim=-1)

    W = _build_W(params[..., _P_GAINS])  # [..., 6, 6]
    r = sigmoid_cmc(v)  # [..., 6]

    if cortical_mask is not None:
        r = r * cortical_mask

    # W @ r: batched matrix-vector product
    input_current = (W @ r.unsqueeze(-1)).squeeze(-1) + ext_input  # [..., 6]

    dv = u
    du = kappa * H * input_current - 2.0 * kappa * u - kappa**2 * v

    if cortical_mask is not None:
        dv = dv * cortical_mask
        du = du * cortical_mask

    return torch.cat([dv, du], dim=-1)


class CMCSimulator(nn.Module):
    """Differentiable Euler integrator for the whole-brain CMC system.

    No learnable parameters — pure physics. Gradient flows through the Euler
    unrolling, so the inference network can backprop through simulations.

    Note: for long simulations (>200 steps), consider wrapping the loop body
    with torch.utils.checkpoint.checkpoint to trade compute for memory.
    """

    def __init__(
        self,
        dt: float = 1.0,
        background_drive: float | None = None,
        background_drive_pop: int | None = None,
    ) -> None:
        super().__init__()
        self.dt = dt
        # Plain floats/ints, not buffers, so a diagnostic sweep can set them on an
        # already-constructed model without rebuilding the graph.
        self.background_drive: float = (
            DEFAULT_BACKGROUND_DRIVE if background_drive is None else float(background_drive)
        )
        self.background_drive_pop: int = (
            DEFAULT_BACKGROUND_DRIVE_POP
            if background_drive_pop is None
            else int(background_drive_pop)
        )
        # Optional time-varying stimulus [n_steps, R] (ms^-1) added to the granular
        # (spiny stellate) population at each Euler step, the DCM-ERP input. A plain
        # attribute, None by default, so every existing result is bit-identical.
        self.stimulus: Tensor | None = None

    def forward(
        self,
        x0: Tensor,
        params: Tensor,
        g_ff: Tensor,
        g_fb: Tensor,
        n_steps: int,
        cortical_masks: Tensor | None = None,
        distances: Tensor | None = None,
    ) -> Tensor:
        """Euler-integrate the whole-brain CMC with laminar inter-regional coupling.

        Coupling (model_spec.md Section 4):
            FF: E_s(src) → E_g(tgt): ext[tgt, EG] += g_ff[tgt,src] * r_es[src]
            FB: E_d(src) → E_s(tgt): ext[tgt, ES] += g_fb[tgt,src] * r_ed[src]

        g_ff and g_fb are the *complete* effective coupling matrices — any SC
        masking or polysynaptic weighting must be applied by the caller before
        passing them here. The simulator does not re-multiply by SC.

        Args:
            x0:            [B, R, 12]  initial state
            params:        [B, R, N_PARAMS]  constrained CMC parameters
            g_ff:          [B, R, R]  feedforward effective connectivity
            g_fb:          [B, R, R]  feedback effective connectivity
            n_steps:       number of Euler steps
            cortical_masks:[R, 6] or [B, R, 6]  binary population activity masks

        Returns:
            trajectory: [B, n_steps+1, R, 12]
        """
        B, R, _ = x0.shape
        dtype, device = x0.dtype, x0.device

        if cortical_masks is not None and cortical_masks.dim() == 2:
            masks: Tensor | None = cortical_masks.unsqueeze(0).expand(B, -1, -1)
        else:
            masks = cortical_masks

        steps = [x0]
        state = x0

        for k in range(n_steps):
            r = sigmoid_cmc(state[:, :, :N_POPS])  # [B, R, 6]
            r_es = r[:, :, _IDX_ES]  # [B, R]
            r_ed = r[:, :, _IDX_ED]  # [B, R]

            ext = torch.zeros(B, R, N_POPS, dtype=dtype, device=device)
            if self.background_drive != 0.0:
                ext[:, :, self.background_drive_pop] = (
                    ext[:, :, self.background_drive_pop] + self.background_drive
                )
            if self.stimulus is not None:
                ext[:, :, _IDX_EG] = ext[:, :, _IDX_EG] + self.stimulus[k].to(dtype)
            ext[:, :, _IDX_EG] = ext[:, :, _IDX_EG] + torch.bmm(g_ff, r_es.unsqueeze(2)).squeeze(2)
            ext[:, :, _IDX_ES] = ext[:, :, _IDX_ES] + torch.bmm(g_fb, r_ed.unsqueeze(2)).squeeze(2)

            state = state + self.dt * cmc_derivatives(state, ext, params, cortical_mask=masks)
            state = state.clamp(-500.0, 500.0)  # prevent runaway with untrained params
            steps.append(state)

        return torch.stack(steps, dim=1)  # [B, n_steps+1, R, 12]
