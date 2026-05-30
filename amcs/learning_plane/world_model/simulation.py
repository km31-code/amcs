"""Action-conditioned counterfactual world-model simulation helpers."""

from __future__ import annotations

import numpy as np

from amcs.common.types import ActionProposal, FailureModeLabel, FutureTrajectory
from amcs.types.failure_modes import DEFAULT_FAILURE_MODES, FAILURE_MODE_SEVERITY, canonicalize_mode


def sample_distribution(mean: np.ndarray, std: np.ndarray, n: int = 1, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(mean, std, size=(n, mean.shape[0]))


class CounterfactualWorldModel:
    """Generates plausible action-conditioned future trajectories.

    The model is lightweight and designed for relative risk comparison,
    including structural failure modes and reversibility semantics.
    """

    def __init__(self, tail_drawdown_threshold: float = 0.04, base_seed: int = 42) -> None:
        self.tail_drawdown_threshold = tail_drawdown_threshold
        self.base_seed = base_seed

    def _seed_for(self, z_t: list[float], action: ActionProposal, horizon: int, num_samples: int) -> int:
        z = np.asarray(z_t, dtype=float)
        seed = (
            self.base_seed
            + int(abs(float(z.sum())) * 1_000_000)
            + int((action.target_exposure + 1.0) * 10_000)
            + int(action.urgency * 1_000)
            + int(action.uncertainty * 1_000)
            + horizon * 137
            + num_samples * 19
        )
        return int(seed % (2**32 - 1))

    def _normalized_mode_bias(self, failure_mode_bias: dict[str, float] | None) -> dict[str, float]:
        base = {m: 1.0 for m in DEFAULT_FAILURE_MODES}
        if failure_mode_bias:
            for k, v in failure_mode_bias.items():
                mode = canonicalize_mode(k)
                if mode in base:
                    base[mode] = max(0.0, float(v))
        total = sum(base.values())
        return {k: v / max(total, 1e-12) for k, v in base.items()}

    def _inject_mode_dynamics(
        self,
        mode: str,
        step: int,
        horizon: int,
        rng: np.random.Generator,
        market_return: float,
        vol: float,
        liq: float,
        funding: float,
    ) -> tuple[float, float, float]:
        mid = max(1, horizon // 2)
        if mode in {FailureModeLabel.GRINDDOWN.value, FailureModeLabel.SLOW_BLEED.value}:
            market_return -= abs(rng.normal(0.0009, 0.00045))
            vol *= 1.04
            liq = min(1.0, liq + 0.02)
        elif mode in {FailureModeLabel.LIQUIDITY_CASCADE.value, FailureModeLabel.LIQUIDITY_CLIFF.value}:
            if step >= max(1, mid - 1):
                market_return -= abs(rng.normal(0.0035, 0.0018))
                liq = min(1.0, liq + 0.22)
                vol *= 1.25
        elif mode in {FailureModeLabel.VOL_SHOCK.value, FailureModeLabel.VOL_SPIKE.value}:
            if step in {max(1, mid - 1), mid, min(horizon - 1, mid + 1)}:
                market_return += rng.normal(0.0, vol * 3.8 + 0.003)
                vol *= 1.7
        elif mode == FailureModeLabel.CASCADE.value:
            cascade_factor = (step + 1) / max(1, horizon)
            market_return -= abs(rng.normal(0.003 * cascade_factor, 0.0015))
            liq = min(1.0, liq + 0.2 * cascade_factor)
            vol *= 1.35
        elif mode == FailureModeLabel.FUNDING_SQUEEZE.value:
            market_return -= abs(rng.normal(0.0007, 0.0004)) + 0.4 * funding
            liq = min(1.0, liq + 0.08)
            vol *= 1.12
        elif mode == FailureModeLabel.STRUCTURE_BREAK.value:
            market_return += rng.normal(0.0, vol * 2.5 + 0.0015)
            liq = min(1.0, liq + 0.07)
            vol *= 1.18
        elif mode == FailureModeLabel.WHIPSAW.value:
            sign = -1.0 if (step % 2 == 0) else 1.0
            market_return += sign * abs(rng.normal(0.0012, 0.0007))
            vol *= 1.22
        return market_return, vol, liq

    def _classify_trajectory(
        self,
        returns_path: list[float],
        vol_path: list[float],
        liq_path: list[float],
        drawdown_path: list[float],
    ) -> tuple[str, int | None, float]:
        ret = np.array(returns_path, dtype=float)
        vol = np.array(vol_path, dtype=float)
        liq = np.array(liq_path, dtype=float)
        dd = np.array(drawdown_path, dtype=float)

        failure_idx = np.where((dd >= self.tail_drawdown_threshold) | (liq >= 0.9) | (vol >= 0.2))[0]
        time_to_failure = int(failure_idx[0]) if len(failure_idx) > 0 else None

        vol_jump = float(np.max(vol) / max(np.median(vol), 1e-6)) if len(vol) > 0 else 1.0
        liq_jump = float(np.max(liq) - np.min(liq)) if len(liq) > 0 else 0.0
        down_trend = float(np.mean(ret)) < -0.0008
        deep_dd = float(np.max(dd)) >= max(0.08, self.tail_drawdown_threshold * 2)
        chop = float(np.mean(np.abs(np.diff(np.sign(ret))))) if len(ret) > 2 else 0.0

        if deep_dd and liq_jump > 0.45 and vol_jump > 2.2:
            label = FailureModeLabel.LIQUIDITY_CASCADE.value
        elif liq_jump > 0.5 and down_trend:
            label = FailureModeLabel.LIQUIDITY_CLIFF.value
        elif vol_jump > 2.8 and chop < 0.7:
            label = FailureModeLabel.VOL_SHOCK.value
        elif chop >= 0.8 and vol_jump > 1.6:
            label = FailureModeLabel.WHIPSAW.value
        elif down_trend and np.max(dd) > self.tail_drawdown_threshold:
            label = FailureModeLabel.GRINDDOWN.value
        else:
            label = FailureModeLabel.UNKNOWN.value

        terminal_dd = float(dd[-1]) if len(dd) > 0 else 0.0
        severity = float(FAILURE_MODE_SEVERITY.get(canonicalize_mode(label), 0.2))
        # High score means easier recovery / lower irreversibility.
        reversibility = 1.0 - min(
            1.0,
            0.50 * terminal_dd + 0.22 * liq_jump + 0.15 * max(0.0, vol_jump - 1.0) / 3.0 + 0.13 * severity,
        )
        reversibility = float(np.clip(reversibility, 0.0, 1.0))
        return label, time_to_failure, reversibility

    def _mode_transition_distribution(
        self,
        current_mode: str,
        base_mode_probs: dict[str, float],
        liq: float,
        vol: float,
        trend: float,
        entropy: float,
    ) -> dict[str, float]:
        modes = {k: max(0.0, float(v)) for k, v in base_mode_probs.items()}
        if current_mode not in modes:
            modes[current_mode] = 0.01

        persist = float(np.clip(0.90 - 0.45 * entropy - 0.25 * liq, 0.35, 0.92))

        for k in list(modes.keys()):
            modes[k] = (1.0 - persist) * modes[k]
        modes[current_mode] = modes.get(current_mode, 0.0) + persist

        # Stress-driven destination boosts.
        if liq > 0.65:
            modes[FailureModeLabel.LIQUIDITY_CASCADE.value] = modes.get(FailureModeLabel.LIQUIDITY_CASCADE.value, 0.0) + 0.30
            modes[FailureModeLabel.LIQUIDITY_CLIFF.value] = modes.get(FailureModeLabel.LIQUIDITY_CLIFF.value, 0.0) + 0.20
            modes[FailureModeLabel.CASCADE.value] = modes.get(FailureModeLabel.CASCADE.value, 0.0) + 0.12

        if vol > 0.03:
            modes[FailureModeLabel.VOL_SHOCK.value] = modes.get(FailureModeLabel.VOL_SHOCK.value, 0.0) + 0.22
            modes[FailureModeLabel.WHIPSAW.value] = modes.get(FailureModeLabel.WHIPSAW.value, 0.0) + 0.12

        if trend < -0.0008:
            modes[FailureModeLabel.GRINDDOWN.value] = modes.get(FailureModeLabel.GRINDDOWN.value, 0.0) + 0.14
            modes[FailureModeLabel.SLOW_BLEED.value] = modes.get(FailureModeLabel.SLOW_BLEED.value, 0.0) + 0.08

        total = sum(max(0.0, v) for v in modes.values())
        if total <= 1e-12:
            n = max(1, len(modes))
            return {k: 1.0 / n for k in modes}
        return {k: max(0.0, v) / total for k, v in modes.items()}

    def sample_futures(
        self,
        z_t: list[float],
        action: ActionProposal,
        horizon: int,
        num_samples: int,
        failure_mode_bias: dict[str, float] | None = None,
        regime_transition_entropy: float = 0.0,
    ) -> list[FutureTrajectory]:
        z = np.asarray(z_t, dtype=float)
        if z.size == 0:
            z = np.zeros(8, dtype=float)

        latent_signal = float(z[0]) if z.size > 0 else 0.0
        base_vol = float(np.clip(abs(z[3]) if z.size > 3 else 0.01, 0.001, 0.25))
        base_liq = float(np.clip(abs(z[5]) if z.size > 5 else 0.2, 0.0, 1.0))
        base_funding = float(np.clip(abs(z[7]) if z.size > 7 else 0.0, 0.0, 0.05))

        rng = np.random.default_rng(self._seed_for(z_t, action, horizon, num_samples))
        out: list[FutureTrajectory] = []

        base_mode_probs = self._normalized_mode_bias(failure_mode_bias)
        mode_labels = list(base_mode_probs.keys())
        mode_weights = np.array([base_mode_probs[m] for m in mode_labels], dtype=float)

        for _ in range(max(1, num_samples)):
            sampled_mode = str(rng.choice(mode_labels, p=mode_weights))

            vol = base_vol * (1.0 + 0.3 * regime_transition_entropy)
            liq = min(1.0, base_liq + 0.15 * regime_transition_entropy)
            equity = 1.0
            peak = 1.0
            pnl_sum = 0.0

            returns_path: list[float] = []
            vol_path: list[float] = []
            liq_path: list[float] = []
            drawdown_path: list[float] = []
            irrev_path: list[float] = []
            mode_path: list[str] = []
            mode_change_steps: list[int] = []
            mode_counts: dict[str, float] = {}

            for h in range(max(1, horizon)):
                if h > 0:
                    p_change = float(
                        np.clip(
                            0.03 + 0.25 * regime_transition_entropy + 0.20 * liq + 0.10 * min(1.0, vol / 0.05),
                            0.01,
                            0.60,
                        )
                    )
                    if float(rng.random()) < p_change:
                        trans = self._mode_transition_distribution(
                            current_mode=sampled_mode,
                            base_mode_probs=base_mode_probs,
                            liq=float(liq),
                            vol=float(vol),
                            trend=float(latent_signal),
                            entropy=float(regime_transition_entropy),
                        )
                        t_labels = list(trans.keys())
                        t_probs = np.array([trans[x] for x in t_labels], dtype=float)
                        next_mode = str(rng.choice(t_labels, p=t_probs))
                        if next_mode != sampled_mode:
                            mode_change_steps.append(int(h))
                        sampled_mode = next_mode

                mode_path.append(sampled_mode)
                mode_counts[sampled_mode] = mode_counts.get(sampled_mode, 0.0) + 1.0

                shock = float(rng.normal(0.0, vol * 0.8 + 0.0005))
                drift = 0.15 * latent_signal - 0.1 * liq * action.urgency
                market_return = drift + shock

                market_return, vol, liq = self._inject_mode_dynamics(
                    mode=sampled_mode,
                    step=h,
                    horizon=horizon,
                    rng=rng,
                    market_return=market_return,
                    vol=vol,
                    liq=liq,
                    funding=base_funding,
                )

                slippage_penalty = liq * action.urgency * abs(action.target_exposure) * 0.0015
                pnl_step = action.target_exposure * market_return - slippage_penalty
                pnl_sum += pnl_step
                equity *= max(1e-6, 1.0 + pnl_step)
                peak = max(peak, equity)

                vol = float(np.clip(0.85 * vol + 0.15 * (abs(market_return) + 0.2 * action.urgency), 0.0005, 1.0))
                liq = float(np.clip(0.88 * liq + 0.12 * (liq + abs(shock) * 8 + action.urgency * 0.2), 0.0, 1.0))

                returns_path.append(market_return)
                vol_path.append(vol)
                liq_path.append(liq)
                drawdown_path.append(float((peak - equity) / max(peak, 1e-12)))

                mode_severity = float(FAILURE_MODE_SEVERITY.get(canonicalize_mode(sampled_mode), 0.2))
                irr_step = float(
                    np.clip(
                        0.40 * drawdown_path[-1]
                        + 0.28 * liq
                        + 0.16 * (vol / max(base_vol, 1e-6) - 1.0) / 3.0
                        + 0.16 * mode_severity,
                        0.0,
                        1.0,
                    )
                )
                irrev_path.append(irr_step)

            terminal_dd = float((peak - equity) / max(peak, 1e-12))
            tail_flag = bool(terminal_dd >= self.tail_drawdown_threshold or pnl_sum <= -self.tail_drawdown_threshold)

            classified, ttf, reversibility = self._classify_trajectory(
                returns_path=returns_path,
                vol_path=vol_path,
                liq_path=liq_path,
                drawdown_path=drawdown_path,
            )

            total_mode_steps = max(1.0, sum(mode_counts.values()))
            mode_mix = {k: float(v / total_mode_steps) for k, v in mode_counts.items()}
            dominant_mode = max(mode_mix.items(), key=lambda kv: kv[1])[0]

            classified_mode = canonicalize_mode(classified)
            dominant_canon = canonicalize_mode(dominant_mode)
            if classified_mode == FailureModeLabel.UNKNOWN.value:
                final_mode = dominant_canon
            else:
                cls_sev = FAILURE_MODE_SEVERITY.get(classified_mode, 0.2)
                dom_sev = FAILURE_MODE_SEVERITY.get(dominant_canon, 0.2)
                final_mode = dominant_canon if dom_sev > (cls_sev + 0.15) else classified_mode

            try:
                mode_label = FailureModeLabel(final_mode)
            except ValueError:
                mode_label = FailureModeLabel.UNKNOWN

            out.append(
                FutureTrajectory(
                    returns_path=returns_path,
                    vol_path=vol_path,
                    liquidity_stress_path=liq_path,
                    terminal_drawdown=terminal_dd,
                    tail_loss_indicator=tail_flag,
                    failure_mode_label=mode_label,
                    failure_mode_path=[canonicalize_mode(m) for m in mode_path],
                    failure_mode_mixture={canonicalize_mode(k): float(v) for k, v in mode_mix.items()},
                    mode_change_steps=mode_change_steps,
                    time_to_failure=ttf,
                    reversibility_score=reversibility,
                    irreversibility_path=irrev_path,
                )
            )
        return out
