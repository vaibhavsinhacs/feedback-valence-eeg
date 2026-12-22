"""Q-learning (Rescorla-Wagner 1972) model of the probabilistic selection task (Frank et al. 2004).

Likelihood, simulation and the unconstrained optimizer coordinates of the one-rate and separate-rate models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.special import expit

MODELS = ("one_rate", "separate_rate")


@dataclass(frozen=True)
class QLearningParameters:
    """Constrained parameters; ``alpha_positive`` = ``alpha_negative`` = alpha for the one-rate model."""

    alpha_positive: float
    alpha_negative: float
    beta: float


@dataclass(frozen=True)
class ChoiceSequence:
    """Integer-coded choices (0..n_options-1) and binary rewards of one participant."""

    chosen: np.ndarray
    unchosen: np.ndarray
    reward: np.ndarray
    n_options: int = 6

    def __post_init__(self) -> None:
        chosen = np.asarray(self.chosen)
        unchosen = np.asarray(self.unchosen)
        reward = np.asarray(self.reward).astype(float)
        if not (chosen.ndim == unchosen.ndim == reward.ndim == 1) or not (len(chosen) == len(unchosen) == len(reward) > 0):
            raise ValueError("chosen, unchosen and reward must be non-empty vectors of equal length.")
        if not (np.issubdtype(chosen.dtype, np.integer) and np.issubdtype(unchosen.dtype, np.integer)):
            raise TypeError("Option indices must be integers.")
        if np.any((chosen < 0) | (chosen >= self.n_options) | (unchosen < 0) | (unchosen >= self.n_options)) or np.any(chosen == unchosen):
            raise ValueError("Option indices must be distinct and lie in [0, n_options).")
        if not np.isin(reward, [0.0, 1.0]).all():
            raise ValueError("Rewards must be coded 0 or 1.")
        object.__setattr__(self, "chosen", chosen.astype(np.int64, copy=True))
        object.__setattr__(self, "unchosen", unchosen.astype(np.int64, copy=True))
        object.__setattr__(self, "reward", reward.astype(float, copy=True))

    @property
    def n_trials(self) -> int:
        return len(self.reward)


def validate_parameters(parameters: QLearningParameters) -> None:
    """Learning rates in [0, 1], beta finite and positive; raises ValueError otherwise."""
    if not np.isfinite(parameters.beta) or parameters.beta <= 0.0:
        raise ValueError("beta must be finite and strictly positive.")
    for value in (parameters.alpha_positive, parameters.alpha_negative):
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("Learning rates must lie in [0, 1].")


def choice_probability(q_chosen: float, q_unchosen: float, beta: float, epsilon: float) -> float:
    """P = clip(logistic(beta (q_chosen - q_unchosen)), epsilon, 1 - epsilon)."""
    probability = float(expit(float(beta) * (float(q_chosen) - float(q_unchosen))))
    return float(np.clip(probability, epsilon, 1.0 - epsilon))


def log_likelihood(sequence: ChoiceSequence, parameters: QLearningParameters, settings: Mapping[str, Any]) -> float:
    """Choice log likelihood sum_t log P(a_t).

    Values of all options start at Q_0 = ``initial_value``. On trial t, with chosen a_t and unchosen u_t,
    P(a_t) = clip(logistic(beta (Q_t(a_t) - Q_t(u_t))), eps, 1 - eps) is evaluated before the update;
    only the chosen value is then updated, Q(a_t) <- Q(a_t) + alpha delta_t with delta_t = r_t - Q_t(a_t),
    alpha = alpha_+ if delta_t >= 0 else alpha_- (alpha_+ = alpha_- in the one-rate model).
    """
    validate_parameters(parameters)
    q = np.full(sequence.n_options, float(settings["initial_value"]), dtype=float)
    beta, epsilon = float(parameters.beta), float(settings["probability_epsilon"])
    alpha_positive, alpha_negative = float(parameters.alpha_positive), float(parameters.alpha_negative)
    total = 0.0
    for chosen, unchosen, reward in zip(sequence.chosen, sequence.unchosen, sequence.reward):
        q_chosen = float(q[chosen])
        total += float(np.log(choice_probability(q_chosen, float(q[unchosen]), beta, epsilon)))
        delta = float(reward) - q_chosen
        q[chosen] = q_chosen + (alpha_positive if delta >= 0.0 else alpha_negative) * delta
    return float(total)


def trajectory(sequence: ChoiceSequence, parameters: QLearningParameters, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Per-trial latent variables of :func:`log_likelihood` and the log likelihood.

    Per-trial arrays q_chosen_pre, q_unchosen_pre, choice_probability, prediction_error (r - Q(a)),
    alpha_used, q_chosen_post; scalars log_likelihood and negative_log_likelihood.
    """
    validate_parameters(parameters)
    q = np.full(sequence.n_options, float(settings["initial_value"]), dtype=float)
    epsilon = float(settings["probability_epsilon"])
    n = sequence.n_trials
    out = {key: np.empty(n) for key in ("q_chosen_pre", "q_unchosen_pre", "choice_probability", "prediction_error", "alpha_used", "q_chosen_post")}
    total = 0.0
    for t in range(n):
        chosen, unchosen, reward = int(sequence.chosen[t]), int(sequence.unchosen[t]), float(sequence.reward[t])
        q_chosen, q_unchosen = float(q[chosen]), float(q[unchosen])
        probability = choice_probability(q_chosen, q_unchosen, parameters.beta, epsilon)
        delta = reward - q_chosen
        alpha = float(parameters.alpha_positive) if delta >= 0.0 else float(parameters.alpha_negative)
        post = q_chosen + alpha * delta
        total += float(np.log(probability))
        q[chosen] = post
        for key, value in (("q_chosen_pre", q_chosen), ("q_unchosen_pre", q_unchosen), ("choice_probability", probability),
                           ("prediction_error", delta), ("alpha_used", alpha), ("q_chosen_post", post)):
            out[key][t] = value
    out["log_likelihood"] = float(total)
    out["negative_log_likelihood"] = float(-total)
    return out


def softplus(x: float) -> float:
    """log(1 + exp(x)), computed as logaddexp(0, x)."""
    return float(np.logaddexp(0.0, float(x)))


def inverse_softplus(y: float, linear_threshold: float) -> float:
    """x with softplus(x) = y > 0: y + log(-expm1(-y)), or y itself above ``linear_threshold``."""
    if not np.isfinite(y) or y <= 0.0:
        raise ValueError("inverse_softplus requires a finite positive value.")
    if y > linear_threshold:
        return float(y)
    return float(y + np.log(-np.expm1(-y)))


def from_unconstrained(theta: np.ndarray, model: str, settings: Mapping[str, Any]) -> QLearningParameters:
    """theta -> parameters: alpha = logistic(theta_alpha), beta = softplus(theta_beta) + beta_floor.

    theta = [alpha, beta] (one-rate) or [alpha_+, alpha_-, beta] (separate-rate).
    """
    values = np.asarray(theta, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("theta must be a finite vector.")
    beta = softplus(values[-1]) + float(settings["beta_floor"])
    if model == "one_rate" and len(values) == 2:
        alpha = float(expit(values[0]))
        return QLearningParameters(alpha, alpha, beta)
    if model == "separate_rate" and len(values) == 3:
        return QLearningParameters(float(expit(values[0])), float(expit(values[1])), beta)
    raise ValueError(f"theta of length {len(values)} does not match model {model}.")


def to_unconstrained(parameters: QLearningParameters, model: str, settings: Mapping[str, Any]) -> np.ndarray:
    """Inverse of ``from_unconstrained``: logit(alpha) = log(alpha) - log1p(-alpha); inverse softplus of beta - floor."""
    validate_parameters(parameters)

    def logit(alpha: float) -> float:
        if not 0.0 < alpha < 1.0:
            raise ValueError("The inverse transform requires 0 < alpha < 1.")
        return float(np.log(alpha) - np.log1p(-alpha))

    floor = float(settings["beta_floor"])
    if parameters.beta <= floor:
        raise ValueError("The inverse transform requires beta > beta_floor.")
    beta = inverse_softplus(float(parameters.beta) - floor, float(settings["softplus_linear_threshold"]))
    if model == "one_rate":
        return np.array([logit(float(parameters.alpha_positive)), beta], dtype=float)
    if model == "separate_rate":
        return np.array([logit(float(parameters.alpha_positive)), logit(float(parameters.alpha_negative)), beta], dtype=float)
    raise ValueError(f"Unknown model: {model}")


def negative_log_likelihood(theta: np.ndarray, sequence: ChoiceSequence, model: str, settings: Mapping[str, Any]) -> float:
    """Optimizer objective: -log likelihood at ``from_unconstrained(theta)``; 1e12 if not finite."""
    value = float(-log_likelihood(sequence, from_unconstrained(theta, model, settings), settings))
    return value if np.isfinite(value) else 1e12


def simulate_choices(
    offered_pairs: np.ndarray,
    reward_probabilities: np.ndarray,
    parameters: QLearningParameters,
    seed: int,
    settings: Mapping[str, Any],
) -> ChoiceSequence:
    """Simulate choices and rewards on a fixed schedule of offered pairs (shape (n_trials, 2)).

    Draw order from ``default_rng(seed)``, per trial: u1 ~ U(0, 1) chooses the first offered option if
    u1 < P(first); u2 ~ U(0, 1) gives reward 1 if u2 < the chosen option's reward probability; then the
    chosen value is updated as in :func:`log_likelihood`.
    """
    validate_parameters(parameters)
    pairs = np.asarray(offered_pairs)
    probabilities = np.asarray(reward_probabilities, dtype=float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("offered_pairs must be an integer array of shape (n_trials, 2).")
    if np.any(pairs < 0) or np.any(pairs >= len(probabilities)) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("offered_pairs contains invalid or repeated options.")
    rng = np.random.default_rng(seed)
    q = np.full(len(probabilities), float(settings["initial_value"]), dtype=float)
    epsilon = float(settings["probability_epsilon"])
    chosen_list, unchosen_list, rewards = [], [], []
    for first, second in pairs:
        first, second = int(first), int(second)
        choose_first = bool(rng.random() < choice_probability(q[first], q[second], parameters.beta, epsilon))
        chosen, unchosen = (first, second) if choose_first else (second, first)
        reward = float(rng.random() < probabilities[chosen])
        delta = reward - q[chosen]
        alpha = float(parameters.alpha_positive) if delta >= 0.0 else float(parameters.alpha_negative)
        q[chosen] = q[chosen] + alpha * delta
        chosen_list.append(chosen)
        unchosen_list.append(unchosen)
        rewards.append(reward)
    return ChoiceSequence(np.asarray(chosen_list, dtype=int), np.asarray(unchosen_list, dtype=int), np.asarray(rewards, dtype=float), len(probabilities))
