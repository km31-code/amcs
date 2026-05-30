"""Memory-informed priors (scar tissue) from lineage and online outcomes."""

from __future__ import annotations

from collections import defaultdict
from glob import glob
from pathlib import Path
import json

import numpy as np

from amcs.common.types import ActionName, FailureModeLabel, Observation, Outcome, RegimeState
from amcs.learning_plane.memory.retrieval_index import EpisodeQuery, MemoryRetrievalIndex, RetrievedEpisode
from amcs.learning_plane.memory.scar_profiles import ScarProfile, build_scar_profile, scar_profile_to_dict


class ScarTissueMemory:
    """Tracks regime/action/failure history and uncertainty semantics."""

    def __init__(self, penalty_weight: float = 0.5) -> None:
        self.penalty_weight = penalty_weight
        self.decay_lambda_time: float = 0.04
        self.decay_lambda_heal: float = 0.25
        self.decay_min_weight: float = 0.08
        self.decay_disabled: bool = False
        self.calibration_quality: float = 0.0

        self.regime_action_counts: dict[tuple[str, str], int] = defaultdict(int)
        self.regime_action_tails: dict[tuple[str, str], int] = defaultdict(int)
        self.regime_failure_counts: dict[tuple[str, str], int] = defaultdict(int)
        self.regime_transition_counts: dict[tuple[str, str], int] = defaultdict(int)

        self.uncertainty_hist: list[float] = []
        self.loss_hist: list[float] = []

        self._last_regime_id: str | None = None
        self.retrieval_index = MemoryRetrievalIndex([])

    @staticmethod
    def _encode_pair_counts(raw: dict[tuple[str, str], int]) -> list[list[object]]:
        out: list[list[object]] = []
        for (k0, k1), v in raw.items():
            out.append([str(k0), str(k1), int(v)])
        return out

    @staticmethod
    def _decode_pair_counts(raw: object) -> dict[tuple[str, str], int]:
        out: dict[tuple[str, str], int] = defaultdict(int)
        if not isinstance(raw, list):
            return out
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                continue
            k0, k1, v = row
            out[(str(k0), str(k1))] = int(v)
        return out

    def set_decay_config(
        self,
        lambda_time: float,
        lambda_heal: float,
        min_weight: float,
        disabled: bool = False,
    ) -> None:
        self.decay_lambda_time = float(max(0.0, lambda_time))
        self.decay_lambda_heal = float(max(0.0, lambda_heal))
        self.decay_min_weight = float(np.clip(min_weight, 0.0, 1.0))
        self.decay_disabled = bool(disabled)

    def set_calibration_quality(self, quality: float) -> None:
        self.calibration_quality = float(np.clip(quality, 0.0, 1.0))

    def state_dict(self) -> dict[str, object]:
        return {
            "penalty_weight": float(self.penalty_weight),
            "decay_lambda_time": float(self.decay_lambda_time),
            "decay_lambda_heal": float(self.decay_lambda_heal),
            "decay_min_weight": float(self.decay_min_weight),
            "decay_disabled": bool(self.decay_disabled),
            "calibration_quality": float(self.calibration_quality),
            "regime_action_counts": self._encode_pair_counts(self.regime_action_counts),
            "regime_action_tails": self._encode_pair_counts(self.regime_action_tails),
            "regime_failure_counts": self._encode_pair_counts(self.regime_failure_counts),
            "regime_transition_counts": self._encode_pair_counts(self.regime_transition_counts),
            "uncertainty_hist": [float(x) for x in self.uncertainty_hist],
            "loss_hist": [float(x) for x in self.loss_hist],
            "last_regime_id": self._last_regime_id,
        }

    def load_state_dict(self, payload: dict[str, object] | None) -> None:
        if not payload:
            return
        self.penalty_weight = float(payload.get("penalty_weight", self.penalty_weight))
        self.decay_lambda_time = float(payload.get("decay_lambda_time", self.decay_lambda_time))
        self.decay_lambda_heal = float(payload.get("decay_lambda_heal", self.decay_lambda_heal))
        self.decay_min_weight = float(payload.get("decay_min_weight", self.decay_min_weight))
        self.decay_disabled = bool(payload.get("decay_disabled", self.decay_disabled))
        self.calibration_quality = float(payload.get("calibration_quality", self.calibration_quality))
        self.regime_action_counts = self._decode_pair_counts(payload.get("regime_action_counts"))
        self.regime_action_tails = self._decode_pair_counts(payload.get("regime_action_tails"))
        self.regime_failure_counts = self._decode_pair_counts(payload.get("regime_failure_counts"))
        self.regime_transition_counts = self._decode_pair_counts(
            payload.get("regime_transition_counts")
        )
        self.uncertainty_hist = [float(x) for x in payload.get("uncertainty_hist", [])][-8000:]
        self.loss_hist = [float(x) for x in payload.get("loss_hist", [])][-8000:]
        raw_last_regime = payload.get("last_regime_id")
        self._last_regime_id = None if raw_last_regime is None else str(raw_last_regime)

    def regime_key(self, obs: Observation) -> str:
        vol_bucket = "high" if obs.realized_vol > 0.02 else "mid" if obs.realized_vol > 0.008 else "low"
        trend_bucket = "up" if obs.trend_proxy > 0 else "down" if obs.trend_proxy < 0 else "flat"
        liq_bucket = "tight" if obs.liquidity_proxy < 0.35 else "stressed"
        return f"{vol_bucket}|{trend_bucket}|{liq_bucket}"

    def load_from_lineage_glob(self, glob_pattern: str) -> int:
        loaded = 0
        retrieval_episodes = []
        for matched in sorted(glob(glob_pattern)):
            path = Path(matched)
            if not path.is_file():
                continue
            loaded += self.load_from_lineage(path)
            retrieval_episodes.extend(MemoryRetrievalIndex.from_lineage_path(path).episodes)
        if retrieval_episodes:
            self.retrieval_index = MemoryRetrievalIndex(retrieval_episodes)
        return loaded

    def _infer_action_from_exposure(self, current_exposure: float, target_exposure: float) -> ActionName:
        eps = 1e-8
        if abs(target_exposure) <= eps:
            return ActionName.FLATTEN
        if abs(target_exposure) > abs(current_exposure) + eps:
            return ActionName.INCREASE
        if abs(target_exposure) < abs(current_exposure) - eps:
            return ActionName.REDUCE
        return ActionName.MAINTAIN

    def _regime_from_derived(self, d: dict, regime_state: dict | None) -> str:
        if regime_state and regime_state.get("regime_id"):
            return str(regime_state["regime_id"])
        vol = float(d.get("realized_vol", 0.0))
        trend = float(d.get("trend_proxy", 0.0))
        liq = float(d.get("liquidity_proxy", 0.0))
        vol_bucket = "high" if vol > 0.02 else "mid" if vol > 0.008 else "low"
        trend_bucket = "up" if trend > 0 else "down" if trend < 0 else "flat"
        liq_bucket = "tight" if liq < 0.35 else "stressed"
        return f"{vol_bucket}|{trend_bucket}|{liq_bucket}"

    def _record_transition(self, prev_regime: str | None, next_regime: str) -> None:
        if prev_regime is None:
            return
        self.regime_transition_counts[(prev_regime, next_regime)] += 1

    def _record(
        self,
        regime_id: str,
        action: str,
        uncertainty: float,
        pnl_delta: float,
        drawdown: float,
        failure_mode: str,
    ) -> None:
        key = (regime_id, action)
        self.regime_action_counts[key] += 1
        tail = int(pnl_delta < -0.01 or drawdown > 0.08)
        self.regime_action_tails[key] += tail

        self.regime_failure_counts[(regime_id, failure_mode)] += 1

        self.uncertainty_hist.append(float(uncertainty))
        self.loss_hist.append(float(-min(0.0, pnl_delta)))
        if len(self.uncertainty_hist) > 8000:
            self.uncertainty_hist = self.uncertainty_hist[-8000:]
            self.loss_hist = self.loss_hist[-8000:]

    def load_from_lineage(self, path: str | Path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        count = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                derived = row.get("derived", {})
                risk = row.get("risk_metrics", {})
                out = row.get("outcome", {}) or {}
                regime_state = row.get("regime_state", {})
                regime = self._regime_from_derived(derived, regime_state)

                action = row.get("decision_context", {}).get("chosen_action")
                if action is None:
                    action = self._infer_action_from_exposure(
                        current_exposure=float(risk.get("exposure", 0.0)),
                        target_exposure=float(row.get("constitution_decision", {}).get("final_target_exposure", 0.0)),
                    ).value

                failure_mode = row.get("decision_context", {}).get("predicted_failure_mode", FailureModeLabel.UNKNOWN.value)

                pnl_delta = float(out.get("pnl_delta", 0.0))
                drawdown = float(out.get("drawdown", 0.0))
                uncertainty = float(row.get("uncertainty", 0.0))

                self._record(regime, action, uncertainty, pnl_delta, drawdown, str(failure_mode))
                self._record_transition(self._last_regime_id, regime)
                self._last_regime_id = regime
                count += 1
        return count

    def update(
        self,
        observation: Observation,
        action: ActionName,
        uncertainty: float,
        outcome: Outcome,
        regime_state: RegimeState | None = None,
        chosen_failure_mode: FailureModeLabel | str = FailureModeLabel.UNKNOWN,
    ) -> None:
        regime_id = regime_state.regime_id if regime_state is not None else self.regime_key(observation)
        failure_mode = (
            chosen_failure_mode.value
            if isinstance(chosen_failure_mode, FailureModeLabel)
            else str(chosen_failure_mode)
        )

        self._record(
            regime_id=regime_id,
            action=action.value,
            uncertainty=uncertainty,
            pnl_delta=outcome.pnl_delta,
            drawdown=outcome.drawdown,
            failure_mode=failure_mode,
        )
        self._record_transition(self._last_regime_id, regime_id)
        self._last_regime_id = regime_id

    def prior_tail_frequency(self, regime_id: str, action: ActionName) -> float:
        key = (regime_id, action.value)
        n = self.regime_action_counts[key]
        if n == 0:
            return 0.0
        return float(self.regime_action_tails[key] / n)

    def uncertainty_loss_correlation(self) -> float:
        if len(self.uncertainty_hist) < 10:
            return 0.0
        u = np.array(self.uncertainty_hist, dtype=float)
        l = np.array(self.loss_hist, dtype=float)
        if np.std(u) <= 1e-12 or np.std(l) <= 1e-12:
            return 0.0
        return float(np.clip(np.corrcoef(u, l)[0, 1], -1.0, 1.0))

    def transition_entropy_prior(self, regime_id: str) -> float:
        outgoing = {
            to_r: c
            for (from_r, to_r), c in self.regime_transition_counts.items()
            if from_r == regime_id
        }
        total = float(sum(outgoing.values()))
        if total <= 0:
            return 0.0
        probs = np.array([c / total for c in outgoing.values()], dtype=float)
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, None))))
        max_entropy = np.log(max(2, len(outgoing)))
        return float(np.clip(entropy / max(max_entropy, 1e-12), 0.0, 1.0))

    def failure_mode_prior(self, regime_id: str, mode: FailureModeLabel) -> float:
        total = 0
        for m in FailureModeLabel:
            total += self.regime_failure_counts[(regime_id, m.value)]
        if total == 0:
            return 1.0 / len(FailureModeLabel)
        return float(self.regime_failure_counts[(regime_id, mode.value)] / total)

    def failure_mode_bias(self, regime_id: str) -> dict[str, float]:
        priors = {m.value: self.failure_mode_prior(regime_id, m) for m in FailureModeLabel}
        # Keep a non-zero floor for all modes so imagination remains diverse.
        floor = 0.03
        adjusted = {k: max(floor, v) for k, v in priors.items()}
        s = sum(adjusted.values())
        return {k: v / max(s, 1e-12) for k, v in adjusted.items()}

    def uncertainty_amplifier(self, regime_id: str) -> float:
        cliff = self.failure_mode_prior(regime_id, FailureModeLabel.LIQUIDITY_CLIFF)
        cascade = self.failure_mode_prior(regime_id, FailureModeLabel.CASCADE)
        trans = self.transition_entropy_prior(regime_id)
        return float(1.0 + 0.6 * cliff + 0.6 * cascade + 0.3 * trans)

    def action_penalty(
        self,
        regime_id: str,
        action: ActionName,
        mode_context: dict[str, float] | None = None,
    ) -> float:
        tail_freq = self.prior_tail_frequency(regime_id, action)
        uncorr = max(0.0, self.uncertainty_loss_correlation())
        mode_term = 0.0
        if mode_context:
            mode_bias = self.failure_mode_bias(regime_id)
            for mode, prob in mode_context.items():
                mode_term += float(max(0.0, prob)) * float(mode_bias.get(str(mode), 0.0))
        return self.penalty_weight * (
            0.60 * tail_freq + 0.22 * uncorr + 0.10 * self.transition_entropy_prior(regime_id) + 0.08 * mode_term
        )

    def near_miss_learning_gain(self, regime_id: str, action: ActionName, predicted_tail_prob: float) -> float:
        historical = self.prior_tail_frequency(regime_id, action)
        return float(max(0.0, historical - predicted_tail_prob))

    def memory_prior_adjustments(self, regime_id: str, action: ActionName) -> dict[str, float | dict[str, float]]:
        return {
            "action_penalty": self.action_penalty(regime_id, action),
            "uncertainty_amplifier": self.uncertainty_amplifier(regime_id),
            "transition_entropy_prior": self.transition_entropy_prior(regime_id),
            "failure_mode_bias": self.failure_mode_bias(regime_id),
            "scar_decay": {
                "lambda_time": float(self.decay_lambda_time),
                "lambda_heal": float(self.decay_lambda_heal),
                "min_weight": float(self.decay_min_weight),
                "disabled": bool(self.decay_disabled),
                "calibration_quality": float(self.calibration_quality),
            },
        }

    def retrieval_query(
        self,
        regime_id: str,
        uncertainty: float,
        realized_vol: float,
        liquidity_proxy: float,
        trend_proxy: float,
        regime_confidence: float,
        drawdown: float,
    ) -> EpisodeQuery:
        return EpisodeQuery(
            regime_id=str(regime_id),
            embedding=[
                float(realized_vol),
                float(liquidity_proxy),
                float(trend_proxy),
                float(uncertainty),
                float(regime_confidence),
                float(drawdown),
            ],
            vol_bucket="high" if realized_vol >= 0.02 else ("mid" if realized_vol >= 0.008 else "low"),
            liq_bucket="stressed" if liquidity_proxy >= 0.55 else "tight",
            trend_bucket="up" if trend_proxy > 0.001 else ("down" if trend_proxy < -0.001 else "flat"),
        )

    def retrieve_similar_episodes(
        self,
        regime_id: str,
        uncertainty: float,
        realized_vol: float,
        liquidity_proxy: float,
        trend_proxy: float,
        regime_confidence: float,
        drawdown: float,
        as_of_ts: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedEpisode]:
        if not self.retrieval_index.episodes:
            return []
        query = self.retrieval_query(
            regime_id=regime_id,
            uncertainty=uncertainty,
            realized_vol=realized_vol,
            liquidity_proxy=liquidity_proxy,
            trend_proxy=trend_proxy,
            regime_confidence=regime_confidence,
            drawdown=drawdown,
        )
        return self.retrieval_index.retrieve(query, top_k=top_k, as_of_ts=as_of_ts)

    def scar_profile(
        self,
        regime_id: str,
        uncertainty: float,
        realized_vol: float,
        liquidity_proxy: float,
        trend_proxy: float,
        regime_confidence: float,
        drawdown: float,
        as_of_ts: str | None = None,
        top_k: int = 5,
        similarity_threshold: float = 0.55,
    ) -> ScarProfile | None:
        retrieved = self.retrieve_similar_episodes(
            regime_id=regime_id,
            uncertainty=uncertainty,
            realized_vol=realized_vol,
            liquidity_proxy=liquidity_proxy,
            trend_proxy=trend_proxy,
            regime_confidence=regime_confidence,
            drawdown=drawdown,
            as_of_ts=as_of_ts,
            top_k=top_k,
        )
        return build_scar_profile(
            retrieved,
            similarity_threshold=similarity_threshold,
            decay_lambda_time=self.decay_lambda_time,
            decay_lambda_heal=self.decay_lambda_heal,
            min_weight=self.decay_min_weight,
            calibration_quality=self.calibration_quality,
            disable_decay=self.decay_disabled,
        )

    def scar_profile_dict(
        self,
        regime_id: str,
        uncertainty: float,
        realized_vol: float,
        liquidity_proxy: float,
        trend_proxy: float,
        regime_confidence: float,
        drawdown: float,
        as_of_ts: str | None = None,
        top_k: int = 5,
        similarity_threshold: float = 0.55,
    ) -> dict:
        profile = self.scar_profile(
            regime_id=regime_id,
            uncertainty=uncertainty,
            realized_vol=realized_vol,
            liquidity_proxy=liquidity_proxy,
            trend_proxy=trend_proxy,
            regime_confidence=regime_confidence,
            drawdown=drawdown,
            as_of_ts=as_of_ts,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        return scar_profile_to_dict(profile)
