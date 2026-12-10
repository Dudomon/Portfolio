#!/usr/bin/env python
"""Reward system for Revival v1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class RewardV1Config:
    realized_pnl_scale: float = 0.01
    unrealized_delta_scale: float = 0.0025
    use_equity_delta_reward: bool = False
    shift_execution_cost_to_entry: bool = False
    equity_delta_scale: float = 0.0025
    drawdown_scale: float = 0.0015
    churn_penalty_per_event: float = 0.0025
    auto_target_penalty: float = 0.004
    auto_stop_penalty: float = 0.015
    false_manual_close_penalty: float = 0.02
    invalid_action_penalty: float = 0.05
    semantic_match_bonus: float = 0.01
    semantic_mismatch_penalty: float = 0.01
    reentry_quality_scale: float = 0.03
    positive_quality_bonus_scale: float = 0.008
    negative_quality_penalty_scale: float = 0.0004
    negative_quality_fixed_penalty: float = 0.0
    negative_quality_penalty_clip: float = 0.08
    no_edge_entry_penalty: float = 0.025
    hedge_quality_bonus: float = 0.015
    hedge_quality_penalty: float = 0.01
    valid_entry_bonus: float = 0.0
    missed_entry_opportunity_penalty: float = 0.0
    quick_close_penalty: float = 0.005
    quick_close_min_hold_bars: int = 5
    winner_target_capture_bonus_scale: float = 0.0
    winner_target_capture_bonus_clip: float = 0.03
    low_target_capture_penalty_scale: float = 0.0
    low_target_capture_threshold: float = 0.55
    low_mfe_capture_penalty_scale: float = 0.0
    low_mfe_capture_threshold: float = 0.60
    premature_winner_retrace_penalty_scale: float = 0.0
    premature_winner_min_mfe_points: float = 6.0
    premature_winner_retrace_threshold: float = 0.70
    short_winner_capture_scale: float = 1.0
    high_sl_usage_penalty_scale: float = 0.0
    high_sl_usage_threshold: float = 0.80
    loser_giveback_penalty_scale: float = 0.0
    loser_giveback_min_mfe_to_target: float = 0.30
    loser_giveback_min_sl_usage: float = 0.35
    capture_penalty_clip: float = 0.03
    clip_realized_term: float = 0.50
    clip_unrealized_term: float = 0.08
    clip_equity_delta_term: float = 0.08
    clip_drawdown_term: float = 0.08


@dataclass(frozen=True)
class EntryFeedback:
    slot_id: int
    side: int
    quality_score: float
    semantic_match: bool
    semantic_target_is_no_edge: bool
    is_hedge: bool
    hedge_helpful: bool
    semantic_reward_enabled: bool = True


@dataclass(frozen=True)
class CloseFeedback:
    slot_id: int
    pnl_usd: float
    hold_bars: int
    semantic_match: bool
    semantic_mismatch: bool
    was_auto_exit: bool
    exit_reason: str
    close_signal_expected: bool = True
    pnl_points: float = 0.0
    mfe_points: float = 0.0
    mae_points: float = 0.0
    target_points: float = 16.0
    stop_points: float = 7.0
    side: int = 0
    semantic_reward_enabled: bool = True


@dataclass(frozen=True)
class RewardContext:
    realized_pnl_usd: float
    delta_unrealized_usd: float
    previous_drawdown_usd: float
    current_drawdown_usd: float
    entry_execution_cost_usd: float = 0.0
    realized_execution_cost_usd: float = 0.0
    drawdown_scale_multiplier: float = 1.0
    invalid_action_count: int = 0
    missed_entry_opportunities: int = 0
    entries: tuple[EntryFeedback, ...] = field(default_factory=tuple)
    closes: tuple[CloseFeedback, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RewardBreakdown:
    realized_pnl_term: float
    floating_quality_term: float
    equity_delta_term: float
    teacher_delta_term: float
    close_quality_term: float
    reentry_quality_term: float
    hedge_quality_term: float
    activity_term: float
    drawdown_penalty: float
    churn_penalty: float
    invalid_action_penalty: float
    total: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class RewardV1:
    def __init__(self, config: RewardV1Config | None = None) -> None:
        self.config = config or RewardV1Config()

    def compute(self, context: RewardContext) -> RewardBreakdown:
        cfg = self.config
        if cfg.use_equity_delta_reward:
            realized_term = 0.0
            floating_term = 0.0
            equity_change_usd = context.realized_pnl_usd + context.delta_unrealized_usd
            if cfg.shift_execution_cost_to_entry:
                # Economic PnL still charges the round-trip cost at close. For
                # PPO credit assignment, move that same cost to the entry step
                # and add it back only when the closing trade was pre-charged.
                equity_change_usd -= context.entry_execution_cost_usd
                equity_change_usd += context.realized_execution_cost_usd
            equity_delta_term = self._clip(
                equity_change_usd * cfg.equity_delta_scale,
                cfg.clip_equity_delta_term,
            )
        else:
            realized_term = self._clip(
                context.realized_pnl_usd * cfg.realized_pnl_scale,
                cfg.clip_realized_term,
            )
            floating_term = self._clip(
                context.delta_unrealized_usd * cfg.unrealized_delta_scale,
                cfg.clip_unrealized_term,
            )
            equity_delta_term = 0.0

        close_quality_term = 0.0
        churn_penalty = 0.0
        for close in context.closes:
            if close.semantic_reward_enabled:
                if close.semantic_match:
                    close_quality_term += cfg.semantic_match_bonus
                if close.semantic_mismatch:
                    close_quality_term -= cfg.semantic_mismatch_penalty
            if not close.was_auto_exit and not close.close_signal_expected:
                close_quality_term -= cfg.false_manual_close_penalty
            if close.pnl_points > 0.0 and close.target_points > 0.0:
                winner_capture_scale = cfg.short_winner_capture_scale if close.side < 0 else 1.0
                tp_capture = close.pnl_points / max(close.target_points, 1e-6)
                close_quality_term += self._clip(
                    tp_capture * cfg.winner_target_capture_bonus_scale * winner_capture_scale,
                    cfg.winner_target_capture_bonus_clip,
                )
                if tp_capture < cfg.low_target_capture_threshold:
                    close_quality_term -= self._clip(
                        (cfg.low_target_capture_threshold - tp_capture)
                        * cfg.low_target_capture_penalty_scale
                        * winner_capture_scale,
                        cfg.capture_penalty_clip,
                    )
                if close.mfe_points >= 0.50 * close.target_points:
                    mfe_capture = close.pnl_points / max(close.mfe_points, 1e-6)
                    if mfe_capture < cfg.low_mfe_capture_threshold:
                        close_quality_term -= self._clip(
                            (cfg.low_mfe_capture_threshold - mfe_capture)
                            * cfg.low_mfe_capture_penalty_scale
                            * winner_capture_scale,
                            cfg.capture_penalty_clip,
                        )
                if close.mfe_points >= cfg.premature_winner_min_mfe_points:
                    retained_mfe_ratio = close.pnl_points / max(close.mfe_points, 1e-6)
                    if retained_mfe_ratio < cfg.premature_winner_retrace_threshold:
                        close_quality_term -= self._clip(
                            (cfg.premature_winner_retrace_threshold - retained_mfe_ratio)
                            * cfg.premature_winner_retrace_penalty_scale
                            * winner_capture_scale,
                            cfg.capture_penalty_clip,
                        )
            elif close.pnl_points < 0.0 and close.stop_points > 0.0:
                sl_usage = abs(close.pnl_points) / max(close.stop_points, 1e-6)
                if sl_usage > cfg.high_sl_usage_threshold:
                    close_quality_term -= self._clip(
                        (sl_usage - cfg.high_sl_usage_threshold) * cfg.high_sl_usage_penalty_scale,
                        cfg.capture_penalty_clip,
                    )
                if (
                    close.target_points > 0.0
                    and close.mfe_points >= cfg.loser_giveback_min_mfe_to_target * close.target_points
                    and sl_usage >= cfg.loser_giveback_min_sl_usage
                ):
                    mfe_to_target = close.mfe_points / max(close.target_points, 1e-6)
                    giveback_severity = min(max(mfe_to_target, 0.0), 1.0) * min(max(sl_usage, 0.0), 1.5)
                    close_quality_term -= self._clip(
                        giveback_severity * cfg.loser_giveback_penalty_scale,
                        cfg.capture_penalty_clip,
                    )
            if close.hold_bars < int(cfg.quick_close_min_hold_bars):
                churn_penalty -= cfg.quick_close_penalty
            if close.was_auto_exit:
                churn_penalty -= cfg.churn_penalty_per_event * 0.5
                if close.exit_reason == "auto_target":
                    close_quality_term -= cfg.auto_target_penalty
                elif close.exit_reason == "auto_stop":
                    close_quality_term -= cfg.auto_stop_penalty
            else:
                churn_penalty -= cfg.churn_penalty_per_event

        reentry_quality_term = 0.0
        hedge_quality_term = 0.0
        for entry in context.entries:
            if entry.quality_score >= 0.0:
                reentry_quality_term += self._clip(
                    entry.quality_score * cfg.positive_quality_bonus_scale,
                    cfg.reentry_quality_scale,
                )
            else:
                reentry_quality_term -= cfg.negative_quality_fixed_penalty
                reentry_quality_term -= self._clip(
                    abs(entry.quality_score) * cfg.negative_quality_penalty_scale,
                    cfg.negative_quality_penalty_clip,
                )
            if entry.semantic_reward_enabled:
                if entry.semantic_match:
                    reentry_quality_term += cfg.semantic_match_bonus
                else:
                    reentry_quality_term -= cfg.semantic_mismatch_penalty * 0.5
                if entry.semantic_target_is_no_edge:
                    reentry_quality_term -= cfg.no_edge_entry_penalty

            if entry.is_hedge:
                if entry.hedge_helpful:
                    hedge_quality_term += cfg.hedge_quality_bonus
                else:
                    hedge_quality_term -= cfg.hedge_quality_penalty

            churn_penalty -= cfg.churn_penalty_per_event

        activity_term = (
            float(len(context.entries)) * float(cfg.valid_entry_bonus)
            - float(max(int(context.missed_entry_opportunities), 0))
            * float(cfg.missed_entry_opportunity_penalty)
        )

        drawdown_increase = max(context.current_drawdown_usd - context.previous_drawdown_usd, 0.0)
        drawdown_scale_multiplier = max(float(context.drawdown_scale_multiplier), 0.0)
        drawdown_penalty = -self._clip(
            drawdown_increase * cfg.drawdown_scale * drawdown_scale_multiplier,
            cfg.clip_drawdown_term,
        )
        invalid_action_penalty = -float(context.invalid_action_count) * cfg.invalid_action_penalty

        total = (
            realized_term
            + floating_term
            + equity_delta_term
            + close_quality_term
            + reentry_quality_term
            + hedge_quality_term
            + activity_term
            + drawdown_penalty
            + churn_penalty
            + invalid_action_penalty
        )
        return RewardBreakdown(
            realized_pnl_term=realized_term,
            floating_quality_term=floating_term,
            equity_delta_term=equity_delta_term,
            teacher_delta_term=0.0,
            close_quality_term=close_quality_term,
            reentry_quality_term=reentry_quality_term,
            hedge_quality_term=hedge_quality_term,
            activity_term=activity_term,
            drawdown_penalty=drawdown_penalty,
            churn_penalty=churn_penalty,
            invalid_action_penalty=invalid_action_penalty,
            total=total,
        )

    @staticmethod
    def _clip(value: float, limit: float) -> float:
        if value > limit:
            return limit
        if value < -limit:
            return -limit
        return value
