"""Log-coordinate (fractional) E/I estimands, their gradients, and the Stage-0 gate.

Why this module exists
----------------------
The pre-revision certificate targeted *differences* of physical parameters
(``H_e - H_i``, ``tau_e - tau_i``, ``E->I gains  -  I->E gains``). Co-author
review established that all three were mis-specified as *constructs*, upstream
of any identifiability question:

* E/I is a **ratio**, so the scale form must be a (log-)ratio, not a difference
  in mV or ms;
* ``tau_e - tau_i`` has no biophysical referent at all - a shorter excitatory
  time constant is not "more excitation" - so it is **demoted**: it is retained
  only as the vehicle that exposes the coordinate trap, never as an E/I estimand;
* the coupling grouping was derived from *source-population labels* rather than
  from the model's **signed** connectivity, and it opposed two groups that push
  E/I in the *same* direction while omitting the only E/I-increasing group.

This module therefore does two things. It defines each estimand as a
**log-linear functional** so that ratios become differences of logs and stay
compatible with the linear (Fisher/Laplace) certificate machinery, and it
attaches a machine-readable **Stage-0 construct record** to every estimand so
the construct check is an artefact, not a claim in prose.

The log-linear functional
-------------------------
Every estimand here has the form

    f(theta) = (1/R) * sum_r  sum_k  w_k * log( sum_{p in G_k} phi[r, p] )

for groups ``G_k`` of physical parameters with weights ``w_k``. Its gradient in
raw (unconstrained) theta coordinates, which is the coordinate the FIM is built
in, is

    df/dtheta[r, p] = (1/R) * sum_k w_k * [p in G_k] * deriv[r, p] / S_k[r],
    S_k[r] = sum_{q in G_k} phi[r, q],   deriv = d phi / d theta.

A note on ``log(sum)`` versus ``mean(log)``: they are different functionals in
general, but their gradients coincide exactly when every member of a group holds
the same physical value. At this project's anchor the nine coupling gains sit at
their canonical defaults (g1, g2, g6 = 128; the rest = 33.75), so the two agree
there. ``log(sum)`` is implemented because it is what the corrected estimand
literally says; ``assert_log_sum_equals_mean_log_gradient`` checks the agreement
numerically rather than assuming it.

Coordinate invariance of the certificate (important)
----------------------------------------------------
The contraction

    kappa(c) = c' (F + Pi_c)^+ c  /  c' Pi^-1 c,    Pi_c = c c' / (c' Pi^-1 c)

is invariant under any invertible change of variables with Jacobian ``G`` acting
simultaneously on all three objects (F -> G F G, Pi -> G Pi G, c -> G c). Moving
to log coordinates therefore **cannot** change kappa for a fixed scalar
functional; ``kappa_congruence_invariance_residual`` verifies this numerically.
What log coordinates *do* change is (a) which scalar functional is being asked
about, and (b) the alignment score ``rho``, which is metric-dependent because
eigenvectors are not congruence-invariant. That asymmetry is the coordinate trap
stated precisely: the certificate is coordinate-free, the rescue machinery is not.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Mapping, Sequence

import numpy as np
import torch

from cmc_inverse.cmc.node_torch import N_PARAMS, constrain_params
from cmc_inverse.evaluation.prior_collapse import raw_physical_derivative

__all__ = [
    "PARAM_SLOT",
    "Stage0Record",
    "LogGroupTerm",
    "LogLinearFunctional",
    "EI_ESTIMANDS",
    "IDENTITY_AXES",
    "log_metric_jacobian_diag",
    "physical_metric_jacobian_diag",
    "physical_values_flat",
    "restricted_fisher",
    "plane_stiff_direction",
    "kappa_congruence_invariance_residual",
    "assert_log_sum_equals_mean_log_gradient",
]


# Short parameter aliases for the canonical ``node_torch`` slot order
# [tau_e, tau_i, H_e, H_i, g0..g8]. Verified against
# ``evaluation.estimable_directions.PARAM_NAMES`` and ``node_torch._build_W``.
PARAM_SLOT: dict[str, int] = {
    "tau_e": 0,
    "tau_i": 1,
    "H_e": 2,
    "H_i": 3,
    "g0": 4,  # I_s -> E_s   (signed -)  target: superficial pyramidal
    "g1": 5,  # E_g -> E_s   (signed +)  target: superficial pyramidal
    "g2": 6,  # E_d -> E_s   (signed +)  target: superficial pyramidal
    "g3": 7,  # E_s -> I_s   (signed +)  target: interneuron
    "g4": 8,  # I_g -> E_g   (signed -)  target: granular (spiny stellate)
    "g5": 9,  # E_g -> I_g   (signed +)  target: interneuron
    "g6": 10,  # E_s -> E_d   (signed +)  target: deep pyramidal
    "g7": 11,  # I_d -> E_d   (signed -)  target: deep pyramidal
    "g8": 12,  # E_d -> I_d   (signed +)  target: interneuron
    # Recurrent self-connections, one per population, all signed - (SPM12
    # spm_fx_cmc.m: self-connections are universally inhibitory).
    "s0": 13,  # E_s -> E_s   (signed -)  target: superficial pyramidal
    "s1": 14,  # I_s -> I_s   (signed -)  target: interneuron   [I->I]
    "s2": 15,  # E_g -> E_g   (signed -)  target: granular (spiny stellate)
    "s3": 16,  # I_g -> I_g   (signed -)  target: interneuron   [I->I]
    "s4": 17,  # E_d -> E_d   (signed -)  target: deep pyramidal
    "s5": 18,  # I_d -> I_d   (signed -)  target: interneuron   [I->I]
}

# Groups by *effect on E/I*, derived from the signed W in node_torch._build_W,
# never from source-population labels. The effect of an edge is
# ``sign(W) x (+1 if the target is excitatory else -1)``, which yields the full
# four-way taxonomy: E->E and I->I raise E/I; E->I and I->E lower it.
#
# Since the self-connections were added, the model carries all four classes. The
# three inhibitory self-connections (s1, s3, s5) are its only I->I edges, and
# they are E/I-*increasing* because inhibiting an inhibitory population is
# disinhibition. Before they existed the E/I-increasing set was recurrent
# excitation alone, which made the taxonomy incomplete.
_EI_INCREASING: tuple[str, ...] = ("g1", "g2", "g6", "s1", "s3", "s5")
_EI_DECREASING: tuple[str, ...] = ("g0", "g3", "g4", "g5", "g7", "g8", "s0", "s2", "s4")
# Restricted to edges that terminate on a *pyramidal* population (E_s, E_d), the
# populations whose postsynaptic currents the lead field actually sees. g3/g5/g8
# and s1/s3/s5 terminate on interneurons; g4 and s2 terminate on the granular
# stellate population.
_EI_INCREASING_PYRAMIDAL: tuple[str, ...] = ("g1", "g2", "g6")
_EI_DECREASING_PYRAMIDAL: tuple[str, ...] = ("g0", "g7", "s0", "s4")

# The self-connection classes, split by target type. These are the direct
# analogues of Hauke et al. (2025), who parameterise E/I as the self-connections
# of excitatory pyramidal and inhibitory cells (their ``g_ee`` and ``g_ii``).
_SELF_EXCITATORY: tuple[str, ...] = ("s0", "s2", "s4")
_SELF_INHIBITORY: tuple[str, ...] = ("s1", "s3", "s5")


@dataclass(frozen=True)
class Stage0Record:
    """Construct-check provenance carried with every estimand (project change P1).

    The four checks are run *before* any Fisher computation. They are recorded as
    data so that the artefact, not the prose, is the source of truth for whether
    an estimand was well-posed.

    Attributes:
        scale_form: C0.1 - ratio / log-ratio where the mechanism is multiplicative.
        sign_derivation: C0.2 - where the grouping's signs came from.
        biophysical_referent: C0.3 - what mechanism acts on this quantity.
        reference_population: C0.4 - at which population the quantity is defined.
        is_ei_estimand: False for quantities retained for diagnostic purposes only.
    """

    scale_form: str
    sign_derivation: str
    biophysical_referent: str
    reference_population: str
    is_ei_estimand: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LogGroupTerm:
    """One ``w * log(sum of physical parameters)`` term of a log-linear functional."""

    weight: float
    params: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.params:
            raise ValueError("a log group must contain at least one parameter")
        if len(set(self.params)) != len(self.params):
            raise ValueError(f"duplicate parameter in log group {self.params}")
        for name in self.params:
            if name not in PARAM_SLOT:
                raise ValueError(f"unknown CMC parameter {name!r}")
        if not np.isfinite(self.weight) or self.weight == 0.0:
            raise ValueError(f"group weight must be finite and non-zero, got {self.weight}")

    @property
    def slots(self) -> tuple[int, ...]:
        return tuple(PARAM_SLOT[name] for name in self.params)


@dataclass(frozen=True)
class LogLinearFunctional:
    """A node-averaged linear combination of logs of sums of physical parameters."""

    name: str
    terms: tuple[LogGroupTerm, ...]
    description: str
    stage0: Stage0Record
    aliases: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError(f"functional {self.name!r} has no terms")
        seen: set[int] = set()
        for term in self.terms:
            overlap = seen.intersection(term.slots)
            if overlap:
                raise ValueError(
                    f"functional {self.name!r} reuses parameter slot(s) {sorted(overlap)} "
                    "across groups; the gradient would be ambiguous"
                )
            seen.update(term.slots)

    def evaluate(self, theta_raw: np.ndarray) -> float:
        """Return the scalar value of the functional at ``theta_raw`` [R, 13]."""

        phys = _physical_matrix(theta_raw)
        n_regions = int(phys.shape[0])
        total = 0.0
        for term in self.terms:
            group_sum = phys[:, list(term.slots)].sum(axis=1)
            if np.any(group_sum <= 0.0):
                raise ValueError(
                    f"functional {self.name!r}: non-positive group sum; log is undefined"
                )
            total += float(term.weight) * float(np.sum(np.log(group_sum)))
        return total / float(n_regions)

    def raw_gradient(self, theta_raw: np.ndarray) -> np.ndarray:
        """Return ``df/dtheta_raw`` as a flat ``[R * 13]`` vector.

        This is the covector the certificate consumes: the FIM is built with
        respect to raw theta, so a scalar target must enter as its raw gradient.
        """

        raw = _validate_theta_raw(theta_raw)
        phys = _physical_matrix(raw)
        deriv = raw_physical_derivative(raw)  # [R, 13], d phi / d theta
        n_regions = int(raw.shape[0])
        grad = np.zeros((n_regions, N_PARAMS), dtype=np.float64)
        for term in self.terms:
            slots = list(term.slots)
            group_sum = phys[:, slots].sum(axis=1)  # [R]
            if np.any(group_sum <= 0.0):
                raise ValueError(
                    f"functional {self.name!r}: non-positive group sum; log is undefined"
                )
            grad[:, slots] += float(term.weight) * deriv[:, slots] / group_sum[:, None]
        return (grad / float(n_regions)).reshape(-1)

    def log_gradient(self, theta_raw: np.ndarray) -> np.ndarray:
        """Return ``df/d(log phi)`` as a flat ``[R * 13]`` vector.

        This is the same functional expressed in the project's default metric
        (P2): the coefficient vector in fractional-perturbation coordinates. It
        equals ``raw_gradient / (d log phi / d theta)`` componentwise.
        """

        raw = _validate_theta_raw(theta_raw)
        out: np.ndarray = self.raw_gradient(raw) / log_metric_jacobian_diag(raw)
        return out

    def tangent(self, theta_raw: np.ndarray) -> np.ndarray:
        """Return the raw-theta *tangent* that moves every region's logs uniformly.

        For a single-parameter functional ``mean_r log phi_p`` this is the
        direction along which each region's ``log phi_p`` increases by the same
        amount. It is the contravariant partner of ``raw_gradient`` and is the
        correct column to build a restricted Fisher matrix from (see
        ``restricted_fisher``). It is *not* proportional to the gradient unless
        every region shares the same local Jacobian.
        """

        raw = _validate_theta_raw(theta_raw)
        n_regions = int(raw.shape[0])
        inv_log_jac = 1.0 / log_metric_jacobian_diag(raw)  # d theta / d log phi
        vec = np.zeros(n_regions * N_PARAMS, dtype=np.float64)
        for term in self.terms:
            for slot in term.slots:
                for region in range(n_regions):
                    idx = region * N_PARAMS + slot
                    vec[idx] += float(term.weight) * inv_log_jac[idx]
        return vec

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "terms": [{"weight": float(t.weight), "params": list(t.params)} for t in self.terms],
            "stage0": self.stage0.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _validate_theta_raw(theta_raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(theta_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != N_PARAMS:
        raise ValueError(f"theta_raw must have shape [R, {N_PARAMS}], got {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("theta_raw contains non-finite values")
    return raw


def _physical_matrix(theta_raw: np.ndarray) -> np.ndarray:
    raw = _validate_theta_raw(theta_raw)
    return (
        constrain_params(torch.as_tensor(raw, dtype=torch.float64))
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64, copy=False)
    )


def physical_values_flat(theta_raw: np.ndarray) -> np.ndarray:
    """Return the flattened physical parameter vector ``phi`` at ``theta_raw``."""

    return _physical_matrix(theta_raw).reshape(-1)


def physical_metric_jacobian_diag(theta_raw: np.ndarray) -> np.ndarray:
    """Return ``d phi / d theta`` flattened - the *physical*-perturbation metric."""

    return raw_physical_derivative(_validate_theta_raw(theta_raw)).reshape(-1)


def log_metric_jacobian_diag(theta_raw: np.ndarray) -> np.ndarray:
    """Return ``d log(phi) / d theta`` flattened - the *fractional* metric (P2).

    This is the single diagonal factor that turns every raw-theta object into its
    log-coordinate counterpart, and the only thing that changes between the
    published physical-metric analysis and the log-metric one.
    """

    raw = _validate_theta_raw(theta_raw)
    deriv = raw_physical_derivative(raw).reshape(-1)
    phys = _physical_matrix(raw).reshape(-1)
    if np.any(phys <= 0.0):
        raise ValueError("physical parameters must be positive to take logs")
    out: np.ndarray = deriv / phys
    if not np.all(np.isfinite(out)) or np.any(np.abs(out) <= 0.0):
        raise ValueError("log-metric Jacobian must be finite and non-zero")
    return out


# --------------------------------------------------------------------------- #
# The estimand registry
# --------------------------------------------------------------------------- #


def _stage0_ratio(referent: str, population: str, *, sign_source: str) -> Stage0Record:
    return Stage0Record(
        scale_form="log-ratio (multiplicative mechanism)",
        sign_derivation=sign_source,
        biophysical_referent=referent,
        reference_population=population,
        is_ei_estimand=True,
    )


EI_ESTIMANDS: dict[str, LogLinearFunctional] = {
    # --- C3: the two genuine E/I ratios ------------------------------------- #
    "log_gain_ratio": LogLinearFunctional(
        name="log_gain_ratio",
        terms=(
            LogGroupTerm(1.0, ("H_e",)),
            LogGroupTerm(-1.0, ("H_i",)),
        ),
        description="log(H_e / H_i) - the synaptic-gain E/I ratio (replaces H_e - H_i).",
        stage0=_stage0_ratio(
            "peak amplitude of the excitatory vs inhibitory postsynaptic kernel",
            "pyramidal (kernel gains are shared across populations in this CMC)",
            sign_source="kernel polarity: H_e drives depolarising, H_i hyperpolarising PSPs",
        ),
    ),
    "log_effective_drive_ratio": LogLinearFunctional(
        name="log_effective_drive_ratio",
        terms=(
            LogGroupTerm(1.0, ("H_e",)),
            LogGroupTerm(1.0, ("tau_e",)),
            LogGroupTerm(-1.0, ("H_i",)),
            LogGroupTerm(-1.0, ("tau_i",)),
        ),
        description=(
            "log((H_e*tau_e)/(H_i*tau_i)) - the effective-drive E/I ratio. tau enters "
            "multiplicatively because the delivered charge scales with the synaptic "
            "kernel integral ~ H*tau, never as a standalone difference."
        ),
        stage0=_stage0_ratio(
            "delivered synaptic charge (alpha-kernel integral ~ H*tau)",
            "pyramidal",
            sign_source="kernel polarity; tau enters inside the ratio, not as a contrast",
        ),
    ),
    # --- C4/C6: the corrected coupling ratio, two reference-population reads -- #
    "log_coupling_ratio_effect_grouped": LogLinearFunctional(
        name="log_coupling_ratio_effect_grouped",
        terms=(
            LogGroupTerm(1.0, _EI_INCREASING),
            LogGroupTerm(-1.0, _EI_DECREASING),
        ),
        description=(
            "log(g1+g2+g6+s1+s3+s5) - log(g0+g3+g4+g5+g7+g8+s0+s2+s4): every "
            "intrinsic edge that raises E/I against every edge that lowers it. Both "
            "E->I and I->E lower E/I, so the pre-revision contrast differenced two "
            "same-signed groups; it also omitted E->E entirely. The E/I-increasing "
            "set now contains both classes that raise E/I - recurrent excitation "
            "(g1,g2,g6) and disinhibition via the I->I self-connections (s1,s3,s5)."
        ),
        stage0=_stage0_ratio(
            "directed intrinsic coupling balance of the microcircuit",
            "circuit-wide (every intrinsic edge, grouped by its effect on E/I)",
            sign_source=(
                "signed W in node_torch._build_W, as sign(W) x target type; "
                "not source-population labels"
            ),
        ),
    ),
    "log_coupling_ratio_pyramidal": LogLinearFunctional(
        name="log_coupling_ratio_pyramidal",
        terms=(
            LogGroupTerm(1.0, _EI_INCREASING_PYRAMIDAL),
            LogGroupTerm(-1.0, _EI_DECREASING_PYRAMIDAL),
        ),
        description=(
            "log(g1+g2+g6) - log(g0+g7+s0+s4): the same balance restricted to edges "
            "that terminate on a pyramidal population (E_s, E_d). These are the "
            "currents the lead field actually measures, so this is the C0.4-strict "
            "reading. It now includes the two pyramidal self-inhibition terms s0 and "
            "s4 in the denominator. g3/g5/g8 and s1/s3/s5 terminate on interneurons "
            "and g4/s2 on the granular stellate population, so they are excluded."
        ),
        stage0=_stage0_ratio(
            "directed coupling balance seen at the EEG-generating populations",
            "pyramidal (E_s, E_d) - the populations generating the measured currents",
            sign_source="signed W in node_torch._build_W, by edge target",
        ),
    ),
    # --- The DCM-literature estimand: self-inhibition (Hauke 2025, Adams 2022) -- #
    "log_self_inhibition_ratio": LogLinearFunctional(
        name="log_self_inhibition_ratio",
        terms=(
            LogGroupTerm(1.0, ("s1",)),
            LogGroupTerm(-1.0, ("s0",)),
        ),
        description=(
            "log(s1 / s0) = log(g_ii / g_ee): the superficial-layer self-inhibition "
            "ratio. This is the estimand the model-based E/I literature actually "
            "reports - Hauke et al. (2025) parameterise E/I as the self-connections "
            "of excitatory pyramidal and inhibitory cells (g_ee, g_ii), and Adams et "
            "al. (2022) read E/I off pyramidal self-inhibition. Self-inhibition is "
            "inverse excitability, so E/I rises when s1 (interneuron self-inhibition, "
            "i.e. disinhibition) rises or s0 (pyramidal self-inhibition) falls - "
            "hence g_ii in the numerator."
        ),
        stage0=_stage0_ratio(
            "recurrent self-inhibition = inverse excitability of each cell class",
            "superficial pyramidal (E_s) vs superficial interneuron (I_s)",
            sign_source=(
                "self-connections are universally inhibitory (SPM12 spm_fx_cmc.m); "
                "effect on E/I follows from the target's type"
            ),
        ),
    ),
    "log_self_inhibition_ratio_all_layers": LogLinearFunctional(
        name="log_self_inhibition_ratio_all_layers",
        terms=(
            LogGroupTerm(1.0, _SELF_INHIBITORY),
            LogGroupTerm(-1.0, _SELF_EXCITATORY),
        ),
        description=(
            "log(s1+s3+s5) - log(s0+s2+s4): the self-inhibition E/I ratio pooled "
            "over all three layers. The node-averaged, laminae-pooled counterpart of "
            "log_self_inhibition_ratio; reported alongside it because this CMC has "
            "three E and three I populations where the four-population CMC has one "
            "interneuron pool."
        ),
        stage0=_stage0_ratio(
            "recurrent self-inhibition = inverse excitability, pooled over layers",
            "all excitatory vs all inhibitory populations",
            sign_source=(
                "self-connections are universally inhibitory; effect on E/I follows "
                "from the target's type"
            ),
        ),
    ),
    # --- C3: the demoted quantity. NOT an E/I estimand. ---------------------- #
    "log_tau_ratio": LogLinearFunctional(
        name="log_tau_ratio",
        terms=(
            LogGroupTerm(1.0, ("tau_e",)),
            LogGroupTerm(-1.0, ("tau_i",)),
        ),
        description=(
            "log(tau_e / tau_i). DEMOTED: retained solely as the vehicle that exposes "
            "the coordinate trap, and as the (1,-1) direction of the time-scale plane "
            "test. A shorter excitatory time constant is not 'more excitation', so this "
            "is not an E/I estimand and must never be reported as one."
        ),
        stage0=Stage0Record(
            scale_form="log-ratio",
            sign_derivation="n/a - not derived from an E/I mechanism",
            biophysical_referent=(
                "NONE as an E/I quantity (C0.3 FAILED). tau acts on E/I only "
                "multiplicatively inside the effective drive H*tau."
            ),
            reference_population="n/a",
            is_ei_estimand=False,
        ),
    ),
    "log_tau_common_mode": LogLinearFunctional(
        name="log_tau_common_mode",
        terms=(
            LogGroupTerm(1.0, ("tau_e",)),
            LogGroupTerm(1.0, ("tau_i",)),
        ),
        description=(
            "log(tau_e * tau_i) - the (1,1) common time-scaling direction. Diagnostic "
            "only: under exact time-scale invariance this would be a null direction, "
            "which is the premise the reference-parameter argument (C12) needs."
        ),
        stage0=Stage0Record(
            scale_form="log-sum",
            sign_derivation="n/a - diagnostic direction",
            biophysical_referent="global time-scale of the synaptic kernels",
            reference_population="n/a",
            is_ei_estimand=False,
        ),
    ),
}


def _identity(name: str, params: tuple[str, ...], description: str) -> LogLinearFunctional:
    return LogLinearFunctional(
        name=name,
        terms=(LogGroupTerm(1.0, params),),
        description=description,
        stage0=Stage0Record(
            scale_form="log level",
            sign_derivation="n/a - single named axis",
            biophysical_referent="single parameter (or group sum) reported for identity only",
            reference_population="n/a",
            is_ei_estimand=False,
        ),
    )


# Named single-axis directions in log coordinates, used only for the K3
# collapse check: if the recovered coordinate d* is >= 0.9 aligned with one of
# these, the "ratio" has collapsed onto a single quantity wearing a ratio's label.
IDENTITY_AXES: dict[str, LogLinearFunctional] = {
    "log_tau_e": _identity("log_tau_e", ("tau_e",), "log tau_e"),
    "log_tau_i": _identity("log_tau_i", ("tau_i",), "log tau_i"),
    "log_H_e": _identity("log_H_e", ("H_e",), "log H_e"),
    "log_H_i": _identity("log_H_i", ("H_i",), "log H_i"),
    "log_E_to_E_gains": _identity(
        "log_E_to_E_gains", _EI_INCREASING_PYRAMIDAL, "log(g1+g2+g6) - recurrent excitatory"
    ),
    "log_E_to_I_gains": _identity(
        "log_E_to_I_gains", ("g3", "g5", "g8"), "log(g3+g5+g8) - excitatory onto inhibitory"
    ),
    "log_I_to_E_gains": _identity(
        "log_I_to_E_gains", ("g0", "g4", "g7"), "log(g0+g4+g7) - inhibitory onto excitatory"
    ),
    "log_I_to_I_gains": _identity(
        "log_I_to_I_gains",
        _SELF_INHIBITORY,
        "log(s1+s3+s5) - the I->I (disinhibitory) self-connections",
    ),
    "log_pyramidal_self_inhibition": _identity(
        "log_pyramidal_self_inhibition",
        ("s0",),
        "log(s0) - superficial pyramidal self-inhibition; the single parameter "
        "Adams et al. (2022) report as loss of pyramidal synaptic gain",
    ),
    "log_interneuron_self_inhibition": _identity(
        "log_interneuron_self_inhibition",
        ("s1",),
        "log(s1) - superficial interneuron self-inhibition (Hauke et al. g_ii)",
    ),
    "log_pyramidal_inhibition": _identity(
        "log_pyramidal_inhibition",
        _EI_DECREASING_PYRAMIDAL,
        "log(g0+g7+s0+s4) - all inhibition terminating on pyramidal populations",
    ),
}


def resolve_functional(name: str) -> LogLinearFunctional:
    """Look a functional up in either registry, with a helpful error."""

    if name in EI_ESTIMANDS:
        return EI_ESTIMANDS[name]
    if name in IDENTITY_AXES:
        return IDENTITY_AXES[name]
    known = sorted(set(EI_ESTIMANDS) | set(IDENTITY_AXES))
    raise ValueError(f"unknown log functional {name!r}; known: {known}")


# --------------------------------------------------------------------------- #
# Restricted Fisher in a named 2-D plane (B4 / comment C12)
# --------------------------------------------------------------------------- #


def restricted_fisher(
    fim: np.ndarray,
    tangents: Sequence[np.ndarray],
) -> np.ndarray:
    """Return ``T' F T`` for a set of raw-theta tangent directions.

    ``tangents`` must be *contravariant* directions (columns of ``d theta / d m``
    for the sub-model coordinates ``m``), not gradients. With tangents built by
    ``LogLinearFunctional.tangent`` for ``m = (mean_r log tau_e, mean_r log tau_i)``,
    the result is exactly the Fisher information for that parameter pair with all
    other parameters held fixed, in squared log units - so its eigenvectors can be
    read directly as combinations of the two log time constants.
    """

    fim_np = np.asarray(fim, dtype=np.float64)
    if fim_np.ndim != 2 or fim_np.shape[0] != fim_np.shape[1]:
        raise ValueError(f"fim must be square, got {fim_np.shape}")
    if not np.all(np.isfinite(fim_np)):
        raise ValueError("fim contains non-finite values")
    if len(tangents) < 2:
        raise ValueError("at least two tangent directions are required")
    columns = []
    for idx, vec in enumerate(tangents):
        arr = np.asarray(vec, dtype=np.float64)
        if arr.shape != (fim_np.shape[0],):
            raise ValueError(f"tangent {idx} has shape {arr.shape}, expected {(fim_np.shape[0],)}")
        if not np.all(np.isfinite(arr)) or float(np.linalg.norm(arr)) <= 0.0:
            raise ValueError(f"tangent {idx} must be finite and non-zero")
        columns.append(arr)
    basis = np.stack(columns, axis=1)
    sym = 0.5 * (fim_np + fim_np.T)
    out = basis.T @ sym @ basis
    return 0.5 * (out + out.T)


_PLANE_LANDMARKS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("common_mode_(1,1)", (1.0, 1.0)),
    ("ratio_(1,-1)", (1.0, -1.0)),
    ("tau_i_only_(0,1)", (0.0, 1.0)),
    ("tau_e_only_(1,0)", (1.0, 0.0)),
)


def plane_stiff_direction(fisher_2x2: np.ndarray) -> dict[str, object]:
    """Diagnose the stiff eigenvector of a 2x2 restricted Fisher matrix.

    Returns the eigenvalues (descending), the stiff eigenvector, its angle in
    degrees folded into ``[0, 180)``, and its absolute cosine against the four
    landmark directions that make the C12 argument decidable:

    * ``(1, 1)``  - only common time-scaling is seen; the ratio is unidentifiable;
    * ``(1, -1)`` - the ratio itself is identified (the reviewer's reading);
    * ``(0, 1)``  - only tau_i is seen (this project's reading);
    * ``(1, 0)``  - only tau_e is seen.
    """

    mat = np.asarray(fisher_2x2, dtype=np.float64)
    if mat.shape != (2, 2):
        raise ValueError(f"expected a 2x2 matrix, got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("restricted Fisher contains non-finite values")
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    stiff = eigvecs[:, 0]
    if stiff[np.argmax(np.abs(stiff))] < 0.0:  # fix an arbitrary global sign
        stiff = -stiff
    angle = float(np.degrees(np.arctan2(stiff[1], stiff[0])) % 180.0)
    landmarks = [
        {
            "direction": label,
            "abs_cosine": float(abs(stiff @ np.asarray(vec)) / np.linalg.norm(np.asarray(vec))),
        }
        for label, vec in _PLANE_LANDMARKS
    ]
    landmarks.sort(key=lambda item: float(item["abs_cosine"]), reverse=True)  # type: ignore[arg-type]
    lam_max = float(eigvals[0])
    lam_min = float(eigvals[1])
    return {
        "eigenvalues_descending": [lam_max, lam_min],
        "stiff_eigenvector": [float(stiff[0]), float(stiff[1])],
        "stiff_angle_deg": angle,
        "eigenvalue_ratio": float(lam_max / lam_min) if lam_min > 0.0 else float("inf"),
        "landmark_abs_cosines": landmarks,
        "nearest_landmark": str(landmarks[0]["direction"]),
        "coordinate_order": ["mean_log_tau_e", "mean_log_tau_i"],
    }


def plane_prior_normalised_direction(
    fisher_2x2: np.ndarray, prior_2x2: np.ndarray
) -> dict[str, object]:
    """``plane_stiff_direction``, on prior-normalised Fisher information instead of on ``F`` alone.

    Why this replaces it
    --------------------
    ``plane_stiff_direction`` eigendecomposes ``T' F T`` and measures landmark
    angles with a Euclidean cosine. Neither object is coordinate-free -- the same
    defect that moved the certificate's ``rho`` by up to 187x between coordinate
    systems -- so the reported "the stiff direction is tau_e" was a statement
    about the parameterisation as much as about the physics.

    The repair is the same one: restrict *both* ``F`` and the prior precision to
    the plane with the same contravariant basis ``T``, and take the generalized
    eigenproblem of the pair. For ``v = T a`` the Rayleigh quotient is

        lambda(a) = (a' T'FT a) / (a' T'Pi T a),

    and under any reparameterisation ``theta = G phi`` we have ``F -> G'FG``,
    ``Pi -> G'PiG`` and ``T -> G^-1 T``, so ``T'FT`` and ``T'PiT`` are each
    *identical*, not merely equivalent. Landmark angles are measured in the prior
    metric ``Pi_S`` for the same reason.

    ``kappa`` per direction is ``1 / (1 + lambda)``, the same prior-to-posterior
    variance ratio the rest of the certificate reports.

    Both arguments are 2x2 and in the coordinate order
    ``(mean_r log tau_e, mean_r log tau_i)``.
    """

    from scipy.linalg import eigh

    fim = np.asarray(fisher_2x2, dtype=np.float64)
    prior = np.asarray(prior_2x2, dtype=np.float64)
    for name, mat in (("fisher_2x2", fim), ("prior_2x2", prior)):
        if mat.shape != (2, 2):
            raise ValueError(f"{name} must be 2x2, got {mat.shape}")
        if not np.all(np.isfinite(mat)):
            raise ValueError(f"{name} contains non-finite values")
    fim = 0.5 * (fim + fim.T)
    prior = 0.5 * (prior + prior.T)
    if float(np.linalg.eigvalsh(prior)[0]) <= 0.0:
        raise ValueError("prior_2x2 must be positive definite to define a metric")

    eigvals, eigvecs = eigh(fim, prior)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    stiff = eigvecs[:, 0]
    if stiff[np.argmax(np.abs(stiff))] < 0.0:  # fix an arbitrary global sign
        stiff = -stiff

    def _prior_cosine(a: np.ndarray, b: np.ndarray) -> float:
        num = float(a @ prior @ b)
        den = float(np.sqrt((a @ prior @ a) * (b @ prior @ b)))
        return abs(num) / den if den > 0.0 else 0.0

    landmarks = [
        {"direction": label, "abs_cosine": _prior_cosine(stiff, np.asarray(vec))}
        for label, vec in _PLANE_LANDMARKS
    ]
    landmarks.sort(key=lambda item: float(item["abs_cosine"]), reverse=True)  # type: ignore[arg-type]

    lam_max, lam_min = float(eigvals[0]), float(eigvals[1])
    # The angle is reported in the prior metric's own orthonormal frame, so that
    # it means the same thing the cosines do.
    root = np.linalg.cholesky(prior).T  # root' root = prior
    whitened = root @ stiff
    whitened = whitened / max(float(np.linalg.norm(whitened)), 1e-300)
    return {
        "generalized_eigenvalues_descending": [lam_max, lam_min],
        "kappa_descending": [
            1.0 / (1.0 + lam_max),
            1.0 / (1.0 + lam_min),
        ],
        "stiff_eigenvector": [float(stiff[0]), float(stiff[1])],
        "stiff_angle_deg_prior_metric": float(
            np.degrees(np.arctan2(whitened[1], whitened[0])) % 180.0
        ),
        "eigenvalue_ratio": float(lam_max / lam_min) if lam_min > 0.0 else float("inf"),
        "landmark_abs_cosines": landmarks,
        "nearest_landmark": str(landmarks[0]["direction"]),
        "coordinate_order": ["mean_log_tau_e", "mean_log_tau_i"],
        "metric": "prior-normalised; invariant under reparameterisation",
    }


# --------------------------------------------------------------------------- #
# Numerical self-checks (run as part of the analysis, written to the artefact)
# --------------------------------------------------------------------------- #


def kappa_congruence_invariance_residual(
    fim: np.ndarray,
    prior_diag: np.ndarray,
    contrast: np.ndarray,
    jacobian_diag: np.ndarray,
    *,
    rcond: float,
) -> dict[str, float]:
    """Compare kappa computed in raw coordinates against log coordinates.

    The two must agree exactly in exact arithmetic (see the module docstring).
    Any residual here is numerical conditioning, not a modelling choice, and is
    reported so the claim is checked rather than asserted.
    """

    from cmc_inverse.evaluation.prior_collapse import (
        confounder_scaled_prior_precision,
        laplace_contrast_diagnostic,
    )

    fim_np = np.asarray(fim, dtype=np.float64)
    pi = np.asarray(prior_diag, dtype=np.float64)
    c = np.asarray(contrast, dtype=np.float64)
    g_inv = 1.0 / np.asarray(jacobian_diag, dtype=np.float64)  # d theta / d log phi

    kappa_raw = float(
        laplace_contrast_diagnostic(
            fim_np,
            confounder_scaled_prior_precision(pi, c, scale=0.0),
            c,
            rcond=rcond,
        ).contraction_ratio
    )
    fim_log = (g_inv[:, None] * fim_np) * g_inv[None, :]
    prior_log = pi * g_inv * g_inv
    c_log = c * g_inv
    kappa_log = float(
        laplace_contrast_diagnostic(
            fim_log,
            confounder_scaled_prior_precision(prior_log, c_log, scale=0.0),
            c_log,
            rcond=rcond,
        ).contraction_ratio
    )
    return {
        "kappa_raw_coordinates": kappa_raw,
        "kappa_log_coordinates": kappa_log,
        "abs_difference": float(abs(kappa_raw - kappa_log)),
    }


def assert_log_sum_equals_mean_log_gradient(
    theta_raw: np.ndarray,
    functional: LogLinearFunctional,
    *,
    atol: float = 1e-12,
) -> dict[str, float]:
    """Check ``log(sum)`` against ``mean(log)`` gradients for this functional.

    They agree exactly when the members of every group share a physical value,
    which holds at this project's anchor because the coupling gains sit at their
    canonical defaults. Reported rather than assumed.
    """

    raw = _validate_theta_raw(theta_raw)
    phys = _physical_matrix(raw)
    deriv = raw_physical_derivative(raw)
    n_regions = int(raw.shape[0])
    mean_log_grad = np.zeros((n_regions, N_PARAMS), dtype=np.float64)
    for term in functional.terms:
        slots = list(term.slots)
        mean_log_grad[:, slots] += (
            float(term.weight) * deriv[:, slots] / (len(slots) * phys[:, slots])
        )
    mean_log_flat = (mean_log_grad / float(n_regions)).reshape(-1)
    log_sum_grad = functional.raw_gradient(raw)
    diff = float(np.max(np.abs(log_sum_grad - mean_log_flat)))
    scale = max(float(np.max(np.abs(log_sum_grad))), 1e-300)
    return {
        "max_abs_gradient_difference": diff,
        "max_rel_gradient_difference": diff / scale,
        "agrees_within_atol": bool(diff <= atol),
    }


def finite_difference_gradient(
    theta_raw: np.ndarray,
    functional: LogLinearFunctional,
    *,
    step: float = 1e-5,
) -> np.ndarray:
    """Central-difference gradient of ``functional`` in raw theta, for validation."""

    raw = _validate_theta_raw(theta_raw)
    flat = raw.reshape(-1).copy()
    grad = np.zeros_like(flat)
    for idx in range(flat.size):
        plus = flat.copy()
        minus = flat.copy()
        plus[idx] += step
        minus[idx] -= step
        grad[idx] = (
            functional.evaluate(plus.reshape(raw.shape))
            - functional.evaluate(minus.reshape(raw.shape))
        ) / (2.0 * step)
    return grad


def stage0_table(functionals: Mapping[str, LogLinearFunctional]) -> list[dict[str, object]]:
    """Return the Stage-0 construct-check table as serialisable rows."""

    return [func.to_dict() for _, func in sorted(functionals.items())]
