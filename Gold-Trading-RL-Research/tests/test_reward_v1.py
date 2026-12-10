import pytest
from gold_rl.reward_v1 import RewardV1, RewardV1Config, RewardContext, EntryFeedback, CloseFeedback

reward = RewardV1()


def test_semantic_reward_can_be_neutralized_without_creating_a_fake_match_bonus():
    config = RewardV1Config(
        realized_pnl_scale=0.0,
        unrealized_delta_scale=0.0,
        drawdown_scale=0.0,
        churn_penalty_per_event=0.0,
        semantic_match_bonus=0.01,
        semantic_mismatch_penalty=0.01,
        positive_quality_bonus_scale=0.0,
        no_edge_entry_penalty=0.0,
    )
    entry = EntryFeedback(
        slot_id=1,
        side=1,
        quality_score=0.0,
        semantic_match=True,
        semantic_target_is_no_edge=False,
        is_hedge=False,
        hedge_helpful=False,
        semantic_reward_enabled=False,
    )
    result = RewardV1(config).compute(_ctx(entries=(entry,)))
    assert result.reentry_quality_term == pytest.approx(0.0)
    assert result.total == pytest.approx(0.0)


def _ctx(realized_pnl_usd=0.0, delta_unrealized_usd=0.0, previous_drawdown_usd=0.0,
         current_drawdown_usd=0.0, invalid_action_count=0, entries=(), closes=(),
         entry_execution_cost_usd=0.0, realized_execution_cost_usd=0.0):
    return RewardContext(realized_pnl_usd=realized_pnl_usd, delta_unrealized_usd=delta_unrealized_usd,
                         previous_drawdown_usd=previous_drawdown_usd, current_drawdown_usd=current_drawdown_usd,
                         invalid_action_count=invalid_action_count, entries=entries, closes=closes,
                         entry_execution_cost_usd=entry_execution_cost_usd,
                         realized_execution_cost_usd=realized_execution_cost_usd)


def _close(slot_id=1, pnl_usd=0.0, hold_bars=50, semantic_match=False, semantic_mismatch=False,
           was_auto_exit=False, exit_reason="manual_close", side=0):
    return CloseFeedback(slot_id=slot_id, pnl_usd=pnl_usd, hold_bars=hold_bars,
                         semantic_match=semantic_match, semantic_mismatch=semantic_mismatch,
                         was_auto_exit=was_auto_exit, exit_reason=exit_reason, side=side)


def _entry(slot_id=1, side=1, quality_score=0.0, semantic_match=True,
           semantic_target_is_no_edge=False, is_hedge=False, hedge_helpful=False):
    return EntryFeedback(slot_id=slot_id, side=side, quality_score=quality_score,
                         semantic_match=semantic_match, semantic_target_is_no_edge=semantic_target_is_no_edge,
                         is_hedge=is_hedge, hedge_helpful=hedge_helpful)


def test_drawdown_scale_multiplier_normalizes_wide_risk():
    ctx = _ctx(
        previous_drawdown_usd=0.0,
        current_drawdown_usd=11.0,
    )
    base = RewardV1().compute(ctx)
    scaled = RewardV1().compute(
        RewardContext(
            realized_pnl_usd=0.0,
            delta_unrealized_usd=0.0,
            previous_drawdown_usd=0.0,
            current_drawdown_usd=11.0,
            drawdown_scale_multiplier=7.0 / 11.0,
        )
    )
    assert base.drawdown_penalty == pytest.approx(-0.0165)
    assert scaled.drawdown_penalty == pytest.approx(-0.0105)


def test_activity_budget_makes_tiny_quick_winner_negative():
    budgeted_reward = RewardV1(
        RewardV1Config(
            churn_penalty_per_event=0.015,
            quick_close_penalty=0.050,
            quick_close_min_hold_bars=12,
            winner_target_capture_bonus_scale=0.0,
            winner_target_capture_bonus_clip=0.0,
        )
    )
    result = budgeted_reward.compute(
        _ctx(
            realized_pnl_usd=1.0,
            closes=(
                CloseFeedback(
                    slot_id=1,
                    pnl_usd=1.0,
                    hold_bars=4,
                    semantic_match=False,
                    semantic_mismatch=False,
                    was_auto_exit=False,
                    exit_reason="manual_close",
                    close_signal_expected=True,
                    pnl_points=1.0,
                    target_points=42.0,
                    stop_points=16.0,
                ),
            ),
        )
    )
    assert result.total == pytest.approx(-0.055)
    assert result.churn_penalty == pytest.approx(-0.065)


def test_entry_activity_shaping_penalizes_missed_opportunity_and_rewards_valid_entry():
    shaped_reward = RewardV1(
        RewardV1Config(
            valid_entry_bonus=0.006,
            missed_entry_opportunity_penalty=0.0005,
            positive_quality_bonus_scale=0.0,
            semantic_match_bonus=0.0,
            churn_penalty_per_event=0.0,
        )
    )
    missed = shaped_reward.compute(
        RewardContext(
            realized_pnl_usd=0.0,
            delta_unrealized_usd=0.0,
            previous_drawdown_usd=0.0,
            current_drawdown_usd=0.0,
            missed_entry_opportunities=1,
        )
    )
    entered = shaped_reward.compute(
        _ctx(
            entries=(
                _entry(slot_id=1, side=1),
            )
        )
    )
    assert missed.activity_term == pytest.approx(-0.0005)
    assert missed.total == pytest.approx(-0.0005)
    assert entered.activity_term == pytest.approx(0.006)
    assert entered.total == pytest.approx(0.006)


def test_equity_delta_reward_does_not_pay_for_realization_event():
    equity_reward = RewardV1(
        RewardV1Config(
            use_equity_delta_reward=True,
            equity_delta_scale=0.01,
            clip_equity_delta_term=1.0,
        )
    )
    result = equity_reward.compute(_ctx(realized_pnl_usd=10.0, delta_unrealized_usd=-10.0))
    assert result.realized_pnl_term == pytest.approx(0.0)
    assert result.floating_quality_term == pytest.approx(0.0)
    assert result.equity_delta_term == pytest.approx(0.0)
    assert result.total == pytest.approx(0.0)


def test_equity_delta_reward_pays_only_net_equity_change():
    equity_reward = RewardV1(
        RewardV1Config(
            use_equity_delta_reward=True,
            equity_delta_scale=0.01,
            clip_equity_delta_term=1.0,
        )
    )
    result = equity_reward.compute(_ctx(realized_pnl_usd=10.0, delta_unrealized_usd=-6.0))
    assert result.realized_pnl_term == pytest.approx(0.0)
    assert result.floating_quality_term == pytest.approx(0.0)
    assert result.equity_delta_term == pytest.approx(0.04)
    assert result.total == pytest.approx(0.04)


def test_equity_delta_can_move_the_same_execution_cost_to_the_entry_step():
    equity_reward = RewardV1(
        RewardV1Config(
            use_equity_delta_reward=True,
            shift_execution_cost_to_entry=True,
            equity_delta_scale=0.01,
            clip_equity_delta_term=1.0,
        )
    )

    entry = equity_reward.compute(_ctx(entry_execution_cost_usd=0.8))
    close = equity_reward.compute(
        _ctx(
            realized_pnl_usd=9.2,
            delta_unrealized_usd=-10.0,
            realized_execution_cost_usd=0.8,
        )
    )

    assert entry.equity_delta_term == pytest.approx(-0.008)
    assert close.equity_delta_term == pytest.approx(0.0)
    assert entry.total + close.total == pytest.approx(-0.008)


def test_equity_delta_keeps_legacy_close_time_cost_when_shift_is_disabled():
    equity_reward = RewardV1(
        RewardV1Config(
            use_equity_delta_reward=True,
            shift_execution_cost_to_entry=False,
            equity_delta_scale=0.01,
            clip_equity_delta_term=1.0,
        )
    )

    entry = equity_reward.compute(_ctx(entry_execution_cost_usd=0.8))
    close = equity_reward.compute(
        _ctx(
            realized_pnl_usd=9.2,
            delta_unrealized_usd=-10.0,
            realized_execution_cost_usd=0.8,
        )
    )

    assert entry.equity_delta_term == pytest.approx(0.0)
    assert close.equity_delta_term == pytest.approx(-0.008)


ALL_SCENARIOS = [
    # ---- Section 1 ----
    # ===================================================================
    # REALIZED PNL TERM  (scenarios S001 - S080)
    # ===================================================================

    # --- Zero PnL ---
    # S001: zero realized, zero floating => both terms 0
    ("S001", _ctx(realized_pnl_usd=0.0), {"realized_pnl_term": 0.0, "floating_quality_term": 0.0}),
    # S002: zero realized, zero everything explicit
    ("S002", _ctx(realized_pnl_usd=0.0, delta_unrealized_usd=0.0), {"realized_pnl_term": 0.0}),
    # S003: zero realized with a close that has 0 pnl
    ("S003", _ctx(realized_pnl_usd=0.0, closes=(_close(pnl_usd=0.0),)), {"realized_pnl_term": 0.0}),
    # S004: zero realized with two closes summing to zero
    ("S004", _ctx(realized_pnl_usd=0.0, closes=(_close(slot_id=1, pnl_usd=5.0), _close(slot_id=2, pnl_usd=-5.0))), {"realized_pnl_term": 0.0}),

    # --- Small positive PnL ---
    # S005: $0.01 => 0.01 * 0.01 = 0.0001
    ("S005", _ctx(realized_pnl_usd=0.01), {"realized_pnl_term": 0.0001}),
    # S006: $0.10 => 0.10 * 0.01 = 0.001
    ("S006", _ctx(realized_pnl_usd=0.10), {"realized_pnl_term": 0.001}),
    # S007: $1.00 => 1.00 * 0.01 = 0.01
    ("S007", _ctx(realized_pnl_usd=1.00), {"realized_pnl_term": 0.01}),
    # S008: $2.50 => 2.50 * 0.01 = 0.025
    ("S008", _ctx(realized_pnl_usd=2.50), {"realized_pnl_term": 0.025}),
    # S009: $5.00 => 5.00 * 0.01 = 0.05
    ("S009", _ctx(realized_pnl_usd=5.00), {"realized_pnl_term": 0.05}),
    # S010: $10.00 => 10.00 * 0.01 = 0.10
    ("S010", _ctx(realized_pnl_usd=10.00), {"realized_pnl_term": 0.10}),
    # S011: $20.00 => 20.00 * 0.01 = 0.20
    ("S011", _ctx(realized_pnl_usd=20.00), {"realized_pnl_term": 0.20}),
    # S012: $25.00 => 25.00 * 0.01 = 0.25
    ("S012", _ctx(realized_pnl_usd=25.00), {"realized_pnl_term": 0.25}),
    # S013: $0.50 => 0.50 * 0.01 = 0.005
    ("S013", _ctx(realized_pnl_usd=0.50), {"realized_pnl_term": 0.005}),
    # S014: $0.001 => 0.001 * 0.01 = 0.00001
    ("S014", _ctx(realized_pnl_usd=0.001), {"realized_pnl_term": 0.00001}),

    # --- Approaching positive clip boundary ---
    # S015: $40.00 => 40.00 * 0.01 = 0.40 (below clip 0.50)
    ("S015", _ctx(realized_pnl_usd=40.00), {"realized_pnl_term": 0.40}),
    # S016: $45.00 => 45.00 * 0.01 = 0.45
    ("S016", _ctx(realized_pnl_usd=45.00), {"realized_pnl_term": 0.45}),
    # S017: $49.00 => 49.00 * 0.01 = 0.49
    ("S017", _ctx(realized_pnl_usd=49.00), {"realized_pnl_term": 0.49}),
    # S018: $49.99 => 49.99 * 0.01 = 0.4999 (just below clip)
    ("S018", _ctx(realized_pnl_usd=49.99), {"realized_pnl_term": 0.4999}),
    # S019: $49.999 => 49.999 * 0.01 = 0.49999
    ("S019", _ctx(realized_pnl_usd=49.999), {"realized_pnl_term": 0.49999}),

    # --- Exactly at positive clip boundary ---
    # S020: $50.00 => 50.00 * 0.01 = 0.50 = clip => 0.50
    ("S020", _ctx(realized_pnl_usd=50.00), {"realized_pnl_term": 0.50}),

    # --- Above positive clip boundary ---
    # S021: $50.01 => 50.01 * 0.01 = 0.5001 > 0.50 => clipped to 0.50
    ("S021", _ctx(realized_pnl_usd=50.01), {"realized_pnl_term": 0.50}),
    # S022: $51.00 => clipped to 0.50
    ("S022", _ctx(realized_pnl_usd=51.00), {"realized_pnl_term": 0.50}),
    # S023: $75.00 => clipped to 0.50
    ("S023", _ctx(realized_pnl_usd=75.00), {"realized_pnl_term": 0.50}),
    # S024: $100.00 => clipped to 0.50
    ("S024", _ctx(realized_pnl_usd=100.00), {"realized_pnl_term": 0.50}),
    # S025: $500.00 => clipped to 0.50
    ("S025", _ctx(realized_pnl_usd=500.00), {"realized_pnl_term": 0.50}),
    # S026: $1000.00 => clipped to 0.50
    ("S026", _ctx(realized_pnl_usd=1000.00), {"realized_pnl_term": 0.50}),

    # --- Small negative PnL ---
    # S027: -$0.01 => -0.01 * 0.01 = -0.0001
    ("S027", _ctx(realized_pnl_usd=-0.01), {"realized_pnl_term": -0.0001}),
    # S028: -$0.10 => -0.10 * 0.01 = -0.001
    ("S028", _ctx(realized_pnl_usd=-0.10), {"realized_pnl_term": -0.001}),
    # S029: -$1.00 => -1.00 * 0.01 = -0.01
    ("S029", _ctx(realized_pnl_usd=-1.00), {"realized_pnl_term": -0.01}),
    # S030: -$2.50 => -2.50 * 0.01 = -0.025
    ("S030", _ctx(realized_pnl_usd=-2.50), {"realized_pnl_term": -0.025}),
    # S031: -$5.00 => -5.00 * 0.01 = -0.05
    ("S031", _ctx(realized_pnl_usd=-5.00), {"realized_pnl_term": -0.05}),
    # S032: -$10.00 => -10.00 * 0.01 = -0.10
    ("S032", _ctx(realized_pnl_usd=-10.00), {"realized_pnl_term": -0.10}),
    # S033: -$20.00 => -20.00 * 0.01 = -0.20
    ("S033", _ctx(realized_pnl_usd=-20.00), {"realized_pnl_term": -0.20}),
    # S034: -$0.001 => -0.001 * 0.01 = -0.00001
    ("S034", _ctx(realized_pnl_usd=-0.001), {"realized_pnl_term": -0.00001}),

    # --- Approaching negative clip boundary ---
    # S035: -$40.00 => -40.00 * 0.01 = -0.40
    ("S035", _ctx(realized_pnl_usd=-40.00), {"realized_pnl_term": -0.40}),
    # S036: -$45.00 => -0.45
    ("S036", _ctx(realized_pnl_usd=-45.00), {"realized_pnl_term": -0.45}),
    # S037: -$49.00 => -0.49
    ("S037", _ctx(realized_pnl_usd=-49.00), {"realized_pnl_term": -0.49}),
    # S038: -$49.99 => -0.4999 (just above negative clip)
    ("S038", _ctx(realized_pnl_usd=-49.99), {"realized_pnl_term": -0.4999}),
    # S039: -$49.999 => -0.49999
    ("S039", _ctx(realized_pnl_usd=-49.999), {"realized_pnl_term": -0.49999}),

    # --- Exactly at negative clip boundary ---
    # S040: -$50.00 => -50.00 * 0.01 = -0.50 = -clip => -0.50
    ("S040", _ctx(realized_pnl_usd=-50.00), {"realized_pnl_term": -0.50}),

    # --- Below negative clip boundary ---
    # S041: -$50.01 => clipped to -0.50
    ("S041", _ctx(realized_pnl_usd=-50.01), {"realized_pnl_term": -0.50}),
    # S042: -$51.00 => clipped to -0.50
    ("S042", _ctx(realized_pnl_usd=-51.00), {"realized_pnl_term": -0.50}),
    # S043: -$75.00 => clipped to -0.50
    ("S043", _ctx(realized_pnl_usd=-75.00), {"realized_pnl_term": -0.50}),
    # S044: -$100.00 => clipped to -0.50
    ("S044", _ctx(realized_pnl_usd=-100.00), {"realized_pnl_term": -0.50}),
    # S045: -$500.00 => clipped to -0.50
    ("S045", _ctx(realized_pnl_usd=-500.00), {"realized_pnl_term": -0.50}),
    # S046: -$1000.00 => clipped to -0.50
    ("S046", _ctx(realized_pnl_usd=-1000.00), {"realized_pnl_term": -0.50}),

    # --- Multiple closes with varying PnL (realized_pnl_usd is the aggregated value) ---
    # S047: Two closes summing to $10 => realized_pnl_usd=10 => 0.10
    ("S047", _ctx(realized_pnl_usd=10.0, closes=(_close(slot_id=1, pnl_usd=6.0), _close(slot_id=2, pnl_usd=4.0))), {"realized_pnl_term": 0.10}),
    # S048: Three closes summing to $30 => 0.30
    ("S048", _ctx(realized_pnl_usd=30.0, closes=(_close(slot_id=1, pnl_usd=10.0), _close(slot_id=2, pnl_usd=10.0), _close(slot_id=3, pnl_usd=10.0))), {"realized_pnl_term": 0.30}),
    # S049: Two closes with mixed signs summing to $3 => 0.03
    ("S049", _ctx(realized_pnl_usd=3.0, closes=(_close(slot_id=1, pnl_usd=8.0), _close(slot_id=2, pnl_usd=-5.0))), {"realized_pnl_term": 0.03}),
    # S050: Two closes summing to -$7 => -0.07
    ("S050", _ctx(realized_pnl_usd=-7.0, closes=(_close(slot_id=1, pnl_usd=-3.0), _close(slot_id=2, pnl_usd=-4.0))), {"realized_pnl_term": -0.07}),

    # --- Single close vs two closes summing to same value ---
    # S051: Single close $15 => 0.15
    ("S051", _ctx(realized_pnl_usd=15.0, closes=(_close(pnl_usd=15.0),)), {"realized_pnl_term": 0.15}),
    # S052: Two closes summing to $15 => also 0.15
    ("S052", _ctx(realized_pnl_usd=15.0, closes=(_close(slot_id=1, pnl_usd=10.0), _close(slot_id=2, pnl_usd=5.0))), {"realized_pnl_term": 0.15}),
    # S053: Single close -$15 => -0.15
    ("S053", _ctx(realized_pnl_usd=-15.0, closes=(_close(pnl_usd=-15.0),)), {"realized_pnl_term": -0.15}),
    # S054: Two closes summing to -$15 => also -0.15
    ("S054", _ctx(realized_pnl_usd=-15.0, closes=(_close(slot_id=1, pnl_usd=-10.0), _close(slot_id=2, pnl_usd=-5.0))), {"realized_pnl_term": -0.15}),

    # --- Extreme values ---
    # S055: $0.001 => 0.001 * 0.01 = 0.00001
    ("S055", _ctx(realized_pnl_usd=0.001), {"realized_pnl_term": 0.00001}),
    # S056: -$0.001 => -0.00001
    ("S056", _ctx(realized_pnl_usd=-0.001), {"realized_pnl_term": -0.00001}),
    # S057: $10000 => clipped to 0.50
    ("S057", _ctx(realized_pnl_usd=10000.0), {"realized_pnl_term": 0.50}),
    # S058: -$10000 => clipped to -0.50
    ("S058", _ctx(realized_pnl_usd=-10000.0), {"realized_pnl_term": -0.50}),
    # S059: $0.0001 => 0.000001
    ("S059", _ctx(realized_pnl_usd=0.0001), {"realized_pnl_term": 0.000001}),
    # S060: -$0.0001 => -0.000001
    ("S060", _ctx(realized_pnl_usd=-0.0001), {"realized_pnl_term": -0.000001}),

    # --- PnL with different exit reasons ---
    # S061: manual close $8 => 0.08
    ("S061", _ctx(realized_pnl_usd=8.0, closes=(_close(pnl_usd=8.0, exit_reason="manual_close"),)), {"realized_pnl_term": 0.08}),
    # S062: auto_target close $8 => 0.08 (realized term same regardless of exit reason)
    ("S062", _ctx(realized_pnl_usd=8.0, closes=(_close(pnl_usd=8.0, exit_reason="auto_target", was_auto_exit=True),)), {"realized_pnl_term": 0.08}),
    # S063: auto_stop close -$8 => -0.08
    ("S063", _ctx(realized_pnl_usd=-8.0, closes=(_close(pnl_usd=-8.0, exit_reason="auto_stop", was_auto_exit=True),)), {"realized_pnl_term": -0.08}),
    # S064: manual close -$3 => -0.03
    ("S064", _ctx(realized_pnl_usd=-3.0, closes=(_close(pnl_usd=-3.0, exit_reason="manual_close"),)), {"realized_pnl_term": -0.03}),
    # S065: auto_target close $50 (at clip) => 0.50
    ("S065", _ctx(realized_pnl_usd=50.0, closes=(_close(pnl_usd=50.0, exit_reason="auto_target", was_auto_exit=True),)), {"realized_pnl_term": 0.50}),
    # S066: auto_stop close -$50 (at clip) => -0.50
    ("S066", _ctx(realized_pnl_usd=-50.0, closes=(_close(pnl_usd=-50.0, exit_reason="auto_stop", was_auto_exit=True),)), {"realized_pnl_term": -0.50}),

    # --- PnL combined with entries (net realized only from closes) ---
    # S067: realized $5 with an entry present => realized_pnl_term = 0.05
    ("S067", _ctx(realized_pnl_usd=5.0, entries=(_entry(slot_id=1, quality_score=0.5),)), {"realized_pnl_term": 0.05}),
    # S068: realized -$5 with an entry present => -0.05
    ("S068", _ctx(realized_pnl_usd=-5.0, entries=(_entry(slot_id=1, quality_score=-0.3),)), {"realized_pnl_term": -0.05}),
    # S069: realized $0 with entry only (no close) => 0.0
    ("S069", _ctx(realized_pnl_usd=0.0, entries=(_entry(slot_id=1, quality_score=0.8),)), {"realized_pnl_term": 0.0}),
    # S070: realized $12 with entry and close => 0.12
    ("S070", _ctx(realized_pnl_usd=12.0, entries=(_entry(slot_id=2, quality_score=0.6),), closes=(_close(slot_id=1, pnl_usd=12.0),)), {"realized_pnl_term": 0.12}),

    # --- Additional realized PnL scenarios ---
    # S071: $3.33 => 3.33 * 0.01 = 0.0333
    ("S071", _ctx(realized_pnl_usd=3.33), {"realized_pnl_term": 0.0333}),
    # S072: $7.77 => 7.77 * 0.01 = 0.0777
    ("S072", _ctx(realized_pnl_usd=7.77), {"realized_pnl_term": 0.0777}),
    # S073: -$3.33 => -0.0333
    ("S073", _ctx(realized_pnl_usd=-3.33), {"realized_pnl_term": -0.0333}),
    # S074: $15.55 => 0.1555
    ("S074", _ctx(realized_pnl_usd=15.55), {"realized_pnl_term": 0.1555}),
    # S075: -$15.55 => -0.1555
    ("S075", _ctx(realized_pnl_usd=-15.55), {"realized_pnl_term": -0.1555}),
    # S076: $30.00 => 0.30
    ("S076", _ctx(realized_pnl_usd=30.0), {"realized_pnl_term": 0.30}),
    # S077: -$30.00 => -0.30
    ("S077", _ctx(realized_pnl_usd=-30.0), {"realized_pnl_term": -0.30}),
    # S078: $0.05 => 0.0005
    ("S078", _ctx(realized_pnl_usd=0.05), {"realized_pnl_term": 0.0005}),
    # S079: -$0.05 => -0.0005
    ("S079", _ctx(realized_pnl_usd=-0.05), {"realized_pnl_term": -0.0005}),
    # S080: $48.00 => 0.48 (close to clip but below)
    ("S080", _ctx(realized_pnl_usd=48.0), {"realized_pnl_term": 0.48}),

    # ===================================================================
    # FLOATING / UNREALIZED QUALITY TERM  (scenarios S081 - S160)
    # floating_quality_term = clip(delta_unrealized_usd * 0.0025, 0.08)
    # clip boundary: 0.08 / 0.0025 = 32.0
    # ===================================================================

    # --- Zero delta unrealized ---
    # S081: zero delta => 0.0
    ("S081", _ctx(delta_unrealized_usd=0.0), {"floating_quality_term": 0.0}),
    # S082: zero delta with zero realized too
    ("S082", _ctx(realized_pnl_usd=0.0, delta_unrealized_usd=0.0), {"floating_quality_term": 0.0, "realized_pnl_term": 0.0}),
    # S083: zero delta with a close present
    ("S083", _ctx(delta_unrealized_usd=0.0, closes=(_close(pnl_usd=2.0),)), {"floating_quality_term": 0.0}),

    # --- Small positive delta ---
    # S084: $0.01 => 0.01 * 0.0025 = 0.000025
    ("S084", _ctx(delta_unrealized_usd=0.01), {"floating_quality_term": 0.000025}),
    # S085: $0.10 => 0.10 * 0.0025 = 0.00025
    ("S085", _ctx(delta_unrealized_usd=0.10), {"floating_quality_term": 0.00025}),
    # S086: $1.00 => 1.00 * 0.0025 = 0.0025
    ("S086", _ctx(delta_unrealized_usd=1.00), {"floating_quality_term": 0.0025}),
    # S087: $2.00 => 2.00 * 0.0025 = 0.005
    ("S087", _ctx(delta_unrealized_usd=2.00), {"floating_quality_term": 0.005}),
    # S088: $4.00 => 4.00 * 0.0025 = 0.01
    ("S088", _ctx(delta_unrealized_usd=4.00), {"floating_quality_term": 0.01}),
    # S089: $8.00 => 8.00 * 0.0025 = 0.02
    ("S089", _ctx(delta_unrealized_usd=8.00), {"floating_quality_term": 0.02}),
    # S090: $10.00 => 10.00 * 0.0025 = 0.025
    ("S090", _ctx(delta_unrealized_usd=10.00), {"floating_quality_term": 0.025}),
    # S091: $16.00 => 16.00 * 0.0025 = 0.04
    ("S091", _ctx(delta_unrealized_usd=16.00), {"floating_quality_term": 0.04}),
    # S092: $20.00 => 20.00 * 0.0025 = 0.05
    ("S092", _ctx(delta_unrealized_usd=20.00), {"floating_quality_term": 0.05}),
    # S093: $0.50 => 0.50 * 0.0025 = 0.00125
    ("S093", _ctx(delta_unrealized_usd=0.50), {"floating_quality_term": 0.00125}),
    # S094: $0.001 => 0.001 * 0.0025 = 0.0000025
    ("S094", _ctx(delta_unrealized_usd=0.001), {"floating_quality_term": 0.0000025}),

    # --- Approaching positive clip boundary ---
    # S095: $24.00 => 24.00 * 0.0025 = 0.06
    ("S095", _ctx(delta_unrealized_usd=24.00), {"floating_quality_term": 0.06}),
    # S096: $28.00 => 28.00 * 0.0025 = 0.07
    ("S096", _ctx(delta_unrealized_usd=28.00), {"floating_quality_term": 0.07}),
    # S097: $30.00 => 30.00 * 0.0025 = 0.075
    ("S097", _ctx(delta_unrealized_usd=30.00), {"floating_quality_term": 0.075}),
    # S098: $31.00 => 31.00 * 0.0025 = 0.0775
    ("S098", _ctx(delta_unrealized_usd=31.00), {"floating_quality_term": 0.0775}),
    # S099: $31.99 => 31.99 * 0.0025 = 0.079975 (just below clip)
    ("S099", _ctx(delta_unrealized_usd=31.99), {"floating_quality_term": 0.079975}),
    # S100: $31.999 => 31.999 * 0.0025 = 0.0799975
    ("S100", _ctx(delta_unrealized_usd=31.999), {"floating_quality_term": 0.0799975}),

    # --- Exactly at positive clip boundary ---
    # S101: $32.00 => 32.00 * 0.0025 = 0.08 = clip => 0.08
    ("S101", _ctx(delta_unrealized_usd=32.00), {"floating_quality_term": 0.08}),

    # --- Above positive clip boundary ---
    # S102: $32.01 => 32.01 * 0.0025 = 0.080025 > 0.08 => clipped to 0.08
    ("S102", _ctx(delta_unrealized_usd=32.01), {"floating_quality_term": 0.08}),
    # S103: $33.00 => clipped to 0.08
    ("S103", _ctx(delta_unrealized_usd=33.00), {"floating_quality_term": 0.08}),
    # S104: $40.00 => clipped to 0.08
    ("S104", _ctx(delta_unrealized_usd=40.00), {"floating_quality_term": 0.08}),
    # S105: $50.00 => clipped to 0.08
    ("S105", _ctx(delta_unrealized_usd=50.00), {"floating_quality_term": 0.08}),
    # S106: $100.00 => clipped to 0.08
    ("S106", _ctx(delta_unrealized_usd=100.00), {"floating_quality_term": 0.08}),
    # S107: $500.00 => clipped to 0.08
    ("S107", _ctx(delta_unrealized_usd=500.00), {"floating_quality_term": 0.08}),
    # S108: $1000.00 => clipped to 0.08
    ("S108", _ctx(delta_unrealized_usd=1000.00), {"floating_quality_term": 0.08}),

    # --- Small negative delta ---
    # S109: -$0.01 => -0.01 * 0.0025 = -0.000025
    ("S109", _ctx(delta_unrealized_usd=-0.01), {"floating_quality_term": -0.000025}),
    # S110: -$0.10 => -0.10 * 0.0025 = -0.00025
    ("S110", _ctx(delta_unrealized_usd=-0.10), {"floating_quality_term": -0.00025}),
    # S111: -$1.00 => -1.00 * 0.0025 = -0.0025
    ("S111", _ctx(delta_unrealized_usd=-1.00), {"floating_quality_term": -0.0025}),
    # S112: -$2.00 => -0.005
    ("S112", _ctx(delta_unrealized_usd=-2.00), {"floating_quality_term": -0.005}),
    # S113: -$4.00 => -0.01
    ("S113", _ctx(delta_unrealized_usd=-4.00), {"floating_quality_term": -0.01}),
    # S114: -$8.00 => -0.02
    ("S114", _ctx(delta_unrealized_usd=-8.00), {"floating_quality_term": -0.02}),
    # S115: -$10.00 => -0.025
    ("S115", _ctx(delta_unrealized_usd=-10.00), {"floating_quality_term": -0.025}),
    # S116: -$16.00 => -0.04
    ("S116", _ctx(delta_unrealized_usd=-16.00), {"floating_quality_term": -0.04}),
    # S117: -$20.00 => -0.05
    ("S117", _ctx(delta_unrealized_usd=-20.00), {"floating_quality_term": -0.05}),
    # S118: -$0.001 => -0.001 * 0.0025 = -0.0000025
    ("S118", _ctx(delta_unrealized_usd=-0.001), {"floating_quality_term": -0.0000025}),

    # --- Approaching negative clip boundary ---
    # S119: -$24.00 => -0.06
    ("S119", _ctx(delta_unrealized_usd=-24.00), {"floating_quality_term": -0.06}),
    # S120: -$28.00 => -0.07
    ("S120", _ctx(delta_unrealized_usd=-28.00), {"floating_quality_term": -0.07}),
    # S121: -$30.00 => -0.075
    ("S121", _ctx(delta_unrealized_usd=-30.00), {"floating_quality_term": -0.075}),
    # S122: -$31.00 => -0.0775
    ("S122", _ctx(delta_unrealized_usd=-31.00), {"floating_quality_term": -0.0775}),
    # S123: -$31.99 => -31.99 * 0.0025 = -0.079975 (just above negative clip)
    ("S123", _ctx(delta_unrealized_usd=-31.99), {"floating_quality_term": -0.079975}),
    # S124: -$31.999 => -0.0799975
    ("S124", _ctx(delta_unrealized_usd=-31.999), {"floating_quality_term": -0.0799975}),

    # --- Exactly at negative clip boundary ---
    # S125: -$32.00 => -32.00 * 0.0025 = -0.08 = -clip => -0.08
    ("S125", _ctx(delta_unrealized_usd=-32.00), {"floating_quality_term": -0.08}),

    # --- Below negative clip boundary ---
    # S126: -$32.01 => clipped to -0.08
    ("S126", _ctx(delta_unrealized_usd=-32.01), {"floating_quality_term": -0.08}),
    # S127: -$33.00 => clipped to -0.08
    ("S127", _ctx(delta_unrealized_usd=-33.00), {"floating_quality_term": -0.08}),
    # S128: -$40.00 => clipped to -0.08
    ("S128", _ctx(delta_unrealized_usd=-40.00), {"floating_quality_term": -0.08}),
    # S129: -$50.00 => clipped to -0.08
    ("S129", _ctx(delta_unrealized_usd=-50.00), {"floating_quality_term": -0.08}),
    # S130: -$100.00 => clipped to -0.08
    ("S130", _ctx(delta_unrealized_usd=-100.00), {"floating_quality_term": -0.08}),
    # S131: -$500.00 => clipped to -0.08
    ("S131", _ctx(delta_unrealized_usd=-500.00), {"floating_quality_term": -0.08}),
    # S132: -$1000.00 => clipped to -0.08
    ("S132", _ctx(delta_unrealized_usd=-1000.00), {"floating_quality_term": -0.08}),

    # --- Delta with open entries (unrealized changes) ---
    # S133: delta $5 with an entry => floating = 0.0125
    ("S133", _ctx(delta_unrealized_usd=5.0, entries=(_entry(slot_id=1, quality_score=0.5),)), {"floating_quality_term": 0.0125}),
    # S134: delta $12 with two entries => floating = 0.03
    ("S134", _ctx(delta_unrealized_usd=12.0, entries=(_entry(slot_id=1, quality_score=0.3), _entry(slot_id=2, quality_score=0.7))), {"floating_quality_term": 0.03}),
    # S135: delta -$5 with an entry => -0.0125
    ("S135", _ctx(delta_unrealized_usd=-5.0, entries=(_entry(slot_id=1, quality_score=-0.2),)), {"floating_quality_term": -0.0125}),

    # --- Delta with closes (unrealized drops to zero scenario) ---
    # S136: delta $0 (closed position) with a close => 0.0
    ("S136", _ctx(delta_unrealized_usd=0.0, closes=(_close(pnl_usd=5.0),)), {"floating_quality_term": 0.0}),
    # S137: delta -$3 after partial close => -0.0075
    ("S137", _ctx(delta_unrealized_usd=-3.0, closes=(_close(pnl_usd=2.0),)), {"floating_quality_term": -0.0075}),
    # S138: delta $7 remaining after close => 0.0175
    ("S138", _ctx(delta_unrealized_usd=7.0, closes=(_close(pnl_usd=3.0),)), {"floating_quality_term": 0.0175}),

    # --- Combined realized + unrealized (focus on floating term) ---
    # S139: realized $10, delta $5 => floating = 0.0125
    ("S139", _ctx(realized_pnl_usd=10.0, delta_unrealized_usd=5.0), {"floating_quality_term": 0.0125}),
    # S140: realized -$10, delta $5 => floating still = 0.0125
    ("S140", _ctx(realized_pnl_usd=-10.0, delta_unrealized_usd=5.0), {"floating_quality_term": 0.0125}),
    # S141: realized $10, delta -$5 => floating = -0.0125
    ("S141", _ctx(realized_pnl_usd=10.0, delta_unrealized_usd=-5.0), {"floating_quality_term": -0.0125}),

    # --- Extreme floating values ---
    # S142: $0.0001 => 0.0001 * 0.0025 = 0.00000025
    ("S142", _ctx(delta_unrealized_usd=0.0001), {"floating_quality_term": 0.00000025}),
    # S143: -$0.0001 => -0.00000025
    ("S143", _ctx(delta_unrealized_usd=-0.0001), {"floating_quality_term": -0.00000025}),
    # S144: $10000 => clipped to 0.08
    ("S144", _ctx(delta_unrealized_usd=10000.0), {"floating_quality_term": 0.08}),
    # S145: -$10000 => clipped to -0.08
    ("S145", _ctx(delta_unrealized_usd=-10000.0), {"floating_quality_term": -0.08}),
    # S146: $0.004 => 0.004 * 0.0025 = 0.00001
    ("S146", _ctx(delta_unrealized_usd=0.004), {"floating_quality_term": 0.00001}),
    # S147: -$0.004 => -0.00001
    ("S147", _ctx(delta_unrealized_usd=-0.004), {"floating_quality_term": -0.00001}),

    # --- Additional floating scenarios ---
    # S148: $3.20 => 3.20 * 0.0025 = 0.008
    ("S148", _ctx(delta_unrealized_usd=3.20), {"floating_quality_term": 0.008}),
    # S149: -$3.20 => -0.008
    ("S149", _ctx(delta_unrealized_usd=-3.20), {"floating_quality_term": -0.008}),
    # S150: $6.40 => 6.40 * 0.0025 = 0.016
    ("S150", _ctx(delta_unrealized_usd=6.40), {"floating_quality_term": 0.016}),
    # S151: -$6.40 => -0.016
    ("S151", _ctx(delta_unrealized_usd=-6.40), {"floating_quality_term": -0.016}),
    # S152: $12.80 => 12.80 * 0.0025 = 0.032
    ("S152", _ctx(delta_unrealized_usd=12.80), {"floating_quality_term": 0.032}),
    # S153: -$12.80 => -0.032
    ("S153", _ctx(delta_unrealized_usd=-12.80), {"floating_quality_term": -0.032}),
    # S154: $25.60 => 25.60 * 0.0025 = 0.064
    ("S154", _ctx(delta_unrealized_usd=25.60), {"floating_quality_term": 0.064}),
    # S155: -$25.60 => -0.064
    ("S155", _ctx(delta_unrealized_usd=-25.60), {"floating_quality_term": -0.064}),
    # S156: $0.40 => 0.40 * 0.0025 = 0.001
    ("S156", _ctx(delta_unrealized_usd=0.40), {"floating_quality_term": 0.001}),
    # S157: -$0.40 => -0.001
    ("S157", _ctx(delta_unrealized_usd=-0.40), {"floating_quality_term": -0.001}),
    # S158: $14.00 => 14.00 * 0.0025 = 0.035
    ("S158", _ctx(delta_unrealized_usd=14.00), {"floating_quality_term": 0.035}),
    # S159: -$14.00 => -0.035
    ("S159", _ctx(delta_unrealized_usd=-14.00), {"floating_quality_term": -0.035}),
    # S160: $31.50 => 31.50 * 0.0025 = 0.07875 (close to clip but below)
    ("S160", _ctx(delta_unrealized_usd=31.50), {"floating_quality_term": 0.07875}),

    # ===================================================================
    # INTERACTION SCENARIOS  (scenarios S161 - S200)
    # Both realized_pnl_term and floating_quality_term checked together
    # ===================================================================

    # --- Realized positive + floating positive (double reward) ---
    # S161: realized $10 (0.10), delta $8 (0.02) => both positive
    ("S161", _ctx(realized_pnl_usd=10.0, delta_unrealized_usd=8.0),
     {"realized_pnl_term": 0.10, "floating_quality_term": 0.02}),
    # S162: realized $25 (0.25), delta $16 (0.04)
    ("S162", _ctx(realized_pnl_usd=25.0, delta_unrealized_usd=16.0),
     {"realized_pnl_term": 0.25, "floating_quality_term": 0.04}),
    # S163: realized $1 (0.01), delta $1 (0.0025)
    ("S163", _ctx(realized_pnl_usd=1.0, delta_unrealized_usd=1.0),
     {"realized_pnl_term": 0.01, "floating_quality_term": 0.0025}),

    # --- Realized positive + floating negative (partial cancel) ---
    # S164: realized $20 (0.20), delta -$10 (-0.025)
    ("S164", _ctx(realized_pnl_usd=20.0, delta_unrealized_usd=-10.0),
     {"realized_pnl_term": 0.20, "floating_quality_term": -0.025}),
    # S165: realized $5 (0.05), delta -$20 (-0.05)
    ("S165", _ctx(realized_pnl_usd=5.0, delta_unrealized_usd=-20.0),
     {"realized_pnl_term": 0.05, "floating_quality_term": -0.05}),
    # S166: realized $10 (0.10), delta -$4 (-0.01)
    ("S166", _ctx(realized_pnl_usd=10.0, delta_unrealized_usd=-4.0),
     {"realized_pnl_term": 0.10, "floating_quality_term": -0.01}),

    # --- Realized negative + floating positive ---
    # S167: realized -$10 (-0.10), delta $20 (0.05)
    ("S167", _ctx(realized_pnl_usd=-10.0, delta_unrealized_usd=20.0),
     {"realized_pnl_term": -0.10, "floating_quality_term": 0.05}),
    # S168: realized -$5 (-0.05), delta $4 (0.01)
    ("S168", _ctx(realized_pnl_usd=-5.0, delta_unrealized_usd=4.0),
     {"realized_pnl_term": -0.05, "floating_quality_term": 0.01}),
    # S169: realized -$20 (-0.20), delta $10 (0.025)
    ("S169", _ctx(realized_pnl_usd=-20.0, delta_unrealized_usd=10.0),
     {"realized_pnl_term": -0.20, "floating_quality_term": 0.025}),

    # --- Both at clips simultaneously ---
    # S170: realized $100 (clipped 0.50), delta $100 (clipped 0.08)
    ("S170", _ctx(realized_pnl_usd=100.0, delta_unrealized_usd=100.0),
     {"realized_pnl_term": 0.50, "floating_quality_term": 0.08}),
    # S171: realized -$100 (clipped -0.50), delta -$100 (clipped -0.08)
    ("S171", _ctx(realized_pnl_usd=-100.0, delta_unrealized_usd=-100.0),
     {"realized_pnl_term": -0.50, "floating_quality_term": -0.08}),
    # S172: realized $100 (clipped 0.50), delta -$100 (clipped -0.08)
    ("S172", _ctx(realized_pnl_usd=100.0, delta_unrealized_usd=-100.0),
     {"realized_pnl_term": 0.50, "floating_quality_term": -0.08}),
    # S173: realized -$100 (clipped -0.50), delta $100 (clipped 0.08)
    ("S173", _ctx(realized_pnl_usd=-100.0, delta_unrealized_usd=100.0),
     {"realized_pnl_term": -0.50, "floating_quality_term": 0.08}),
    # S174: realized $1000 (clipped 0.50), delta $1000 (clipped 0.08)
    ("S174", _ctx(realized_pnl_usd=1000.0, delta_unrealized_usd=1000.0),
     {"realized_pnl_term": 0.50, "floating_quality_term": 0.08}),
    # S175: realized -$1000 (clipped -0.50), delta -$1000 (clipped -0.08)
    ("S175", _ctx(realized_pnl_usd=-1000.0, delta_unrealized_usd=-1000.0),
     {"realized_pnl_term": -0.50, "floating_quality_term": -0.08}),

    # --- Both zero ---
    # S176: both zero, nothing happening
    ("S176", _ctx(realized_pnl_usd=0.0, delta_unrealized_usd=0.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0}),
    # S177: both zero with entries and closes present
    ("S177", _ctx(realized_pnl_usd=0.0, delta_unrealized_usd=0.0,
                  entries=(_entry(slot_id=1, quality_score=0.5),),
                  closes=(_close(slot_id=2, pnl_usd=0.0),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0}),

    # --- Tiny realized + large floating ---
    # S178: realized $0.01 (0.0001), delta $30 (0.075)
    ("S178", _ctx(realized_pnl_usd=0.01, delta_unrealized_usd=30.0),
     {"realized_pnl_term": 0.0001, "floating_quality_term": 0.075}),
    # S179: realized $0.01 (0.0001), delta $50 (clipped 0.08)
    ("S179", _ctx(realized_pnl_usd=0.01, delta_unrealized_usd=50.0),
     {"realized_pnl_term": 0.0001, "floating_quality_term": 0.08}),
    # S180: realized -$0.01 (-0.0001), delta -$30 (-0.075)
    ("S180", _ctx(realized_pnl_usd=-0.01, delta_unrealized_usd=-30.0),
     {"realized_pnl_term": -0.0001, "floating_quality_term": -0.075}),

    # --- Large realized + tiny floating ---
    # S181: realized $40 (0.40), delta $0.01 (0.000025)
    ("S181", _ctx(realized_pnl_usd=40.0, delta_unrealized_usd=0.01),
     {"realized_pnl_term": 0.40, "floating_quality_term": 0.000025}),
    # S182: realized $60 (clipped 0.50), delta $0.01 (0.000025)
    ("S182", _ctx(realized_pnl_usd=60.0, delta_unrealized_usd=0.01),
     {"realized_pnl_term": 0.50, "floating_quality_term": 0.000025}),
    # S183: realized -$40 (-0.40), delta -$0.01 (-0.000025)
    ("S183", _ctx(realized_pnl_usd=-40.0, delta_unrealized_usd=-0.01),
     {"realized_pnl_term": -0.40, "floating_quality_term": -0.000025}),

    # --- Near-zero but non-zero combinations ---
    # S184: realized $0.001 (0.00001), delta $0.001 (0.0000025)
    ("S184", _ctx(realized_pnl_usd=0.001, delta_unrealized_usd=0.001),
     {"realized_pnl_term": 0.00001, "floating_quality_term": 0.0000025}),
    # S185: realized -$0.001 (-0.00001), delta $0.001 (0.0000025)
    ("S185", _ctx(realized_pnl_usd=-0.001, delta_unrealized_usd=0.001),
     {"realized_pnl_term": -0.00001, "floating_quality_term": 0.0000025}),
    # S186: realized $0.001 (0.00001), delta -$0.001 (-0.0000025)
    ("S186", _ctx(realized_pnl_usd=0.001, delta_unrealized_usd=-0.001),
     {"realized_pnl_term": 0.00001, "floating_quality_term": -0.0000025}),
    # S187: realized -$0.001 (-0.00001), delta -$0.001 (-0.0000025)
    ("S187", _ctx(realized_pnl_usd=-0.001, delta_unrealized_usd=-0.001),
     {"realized_pnl_term": -0.00001, "floating_quality_term": -0.0000025}),
    # S188: realized $0.10 (0.001), delta $0.10 (0.00025)
    ("S188", _ctx(realized_pnl_usd=0.10, delta_unrealized_usd=0.10),
     {"realized_pnl_term": 0.001, "floating_quality_term": 0.00025}),

    # --- Multiple closes with different PnL signs ---
    # S189: two closes: +$15 and -$5, net realized $10 => 0.10, delta $2 => 0.005
    ("S189", _ctx(realized_pnl_usd=10.0, delta_unrealized_usd=2.0,
                  closes=(_close(slot_id=1, pnl_usd=15.0), _close(slot_id=2, pnl_usd=-5.0))),
     {"realized_pnl_term": 0.10, "floating_quality_term": 0.005}),
    # S190: three closes: +$20, -$8, +$3, net $15 => 0.15, delta -$6 => -0.015
    ("S190", _ctx(realized_pnl_usd=15.0, delta_unrealized_usd=-6.0,
                  closes=(_close(slot_id=1, pnl_usd=20.0), _close(slot_id=2, pnl_usd=-8.0), _close(slot_id=3, pnl_usd=3.0))),
     {"realized_pnl_term": 0.15, "floating_quality_term": -0.015}),
    # S191: two closes: -$10 and -$5, net -$15 => -0.15, delta $10 => 0.025
    ("S191", _ctx(realized_pnl_usd=-15.0, delta_unrealized_usd=10.0,
                  closes=(_close(slot_id=1, pnl_usd=-10.0), _close(slot_id=2, pnl_usd=-5.0))),
     {"realized_pnl_term": -0.15, "floating_quality_term": 0.025}),
    # S192: four closes: +$5, +$5, -$3, -$2, net $5 => 0.05, delta $0 => 0.0
    ("S192", _ctx(realized_pnl_usd=5.0, delta_unrealized_usd=0.0,
                  closes=(_close(slot_id=1, pnl_usd=5.0), _close(slot_id=2, pnl_usd=5.0),
                          _close(slot_id=3, pnl_usd=-3.0), _close(slot_id=4, pnl_usd=-2.0))),
     {"realized_pnl_term": 0.05, "floating_quality_term": 0.0}),

    # --- Stress test: 10 closes in one step ---
    # S193: 10 closes each +$1, net $10 => 0.10, delta $0 => 0.0
    ("S193", _ctx(realized_pnl_usd=10.0, delta_unrealized_usd=0.0,
                  closes=tuple(_close(slot_id=i, pnl_usd=1.0) for i in range(1, 11))),
     {"realized_pnl_term": 0.10, "floating_quality_term": 0.0}),
    # S194: 10 closes each -$1, net -$10 => -0.10, delta $5 => 0.0125
    ("S194", _ctx(realized_pnl_usd=-10.0, delta_unrealized_usd=5.0,
                  closes=tuple(_close(slot_id=i, pnl_usd=-1.0) for i in range(1, 11))),
     {"realized_pnl_term": -0.10, "floating_quality_term": 0.0125}),
    # S195: 10 closes alternating +$3/-$2, net = 5*3 + 5*(-2) = 15-10 = $5 => 0.05, delta $8 => 0.02
    ("S195", _ctx(realized_pnl_usd=5.0, delta_unrealized_usd=8.0,
                  closes=tuple(_close(slot_id=i, pnl_usd=3.0 if i % 2 == 1 else -2.0) for i in range(1, 11))),
     {"realized_pnl_term": 0.05, "floating_quality_term": 0.02}),
    # S196: 10 closes each +$10, net $100 => clipped 0.50, delta $50 => clipped 0.08
    ("S196", _ctx(realized_pnl_usd=100.0, delta_unrealized_usd=50.0,
                  closes=tuple(_close(slot_id=i, pnl_usd=10.0) for i in range(1, 11))),
     {"realized_pnl_term": 0.50, "floating_quality_term": 0.08}),

    # --- Additional interaction edge cases ---
    # S197: realized at exact positive clip, floating at exact positive clip
    #       realized $50 => 0.50, delta $32 => 0.08
    ("S197", _ctx(realized_pnl_usd=50.0, delta_unrealized_usd=32.0),
     {"realized_pnl_term": 0.50, "floating_quality_term": 0.08}),
    # S198: realized at exact negative clip, floating at exact negative clip
    #       realized -$50 => -0.50, delta -$32 => -0.08
    ("S198", _ctx(realized_pnl_usd=-50.0, delta_unrealized_usd=-32.0),
     {"realized_pnl_term": -0.50, "floating_quality_term": -0.08}),
    # S199: realized just below positive clip, floating just below positive clip
    #       realized $49.99 => 0.4999, delta $31.99 => 0.079975
    ("S199", _ctx(realized_pnl_usd=49.99, delta_unrealized_usd=31.99),
     {"realized_pnl_term": 0.4999, "floating_quality_term": 0.079975}),
    # S200: realized just above positive clip, floating just above positive clip
    #       realized $50.01 => clipped 0.50, delta $32.01 => clipped 0.08
    ("S200", _ctx(realized_pnl_usd=50.01, delta_unrealized_usd=32.01),
     {"realized_pnl_term": 0.50, "floating_quality_term": 0.08}),
    # ---- Section 2 ----
    # ======================================================================
    # CLOSE QUALITY - SEMANTIC MATCHING (S201 - S240)
    # ======================================================================

    # S201: single close, semantic_match=True, mismatch=False -> quality +0.01
    (
        "S201",
        _ctx(closes=(_close(semantic_match=True, semantic_mismatch=False),)),
        {"close_quality_term": 0.01, "churn_penalty": -0.0025},
    ),
    # S202: single close, semantic_match=False, mismatch=True -> quality -0.01
    (
        "S202",
        _ctx(closes=(_close(semantic_match=False, semantic_mismatch=True),)),
        {"close_quality_term": -0.01, "churn_penalty": -0.0025},
    ),
    # S203: both True simultaneously -> +0.01 - 0.01 = 0.0
    (
        "S203",
        _ctx(closes=(_close(semantic_match=True, semantic_mismatch=True),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S204: both False -> neutral quality = 0.0
    (
        "S204",
        _ctx(closes=(_close(semantic_match=False, semantic_mismatch=False),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S205: 2 closes all matching -> +0.02
    (
        "S205",
        _ctx(closes=(
            _close(semantic_match=True, semantic_mismatch=False),
            _close(slot_id=2, semantic_match=True, semantic_mismatch=False),
        )),
        {"close_quality_term": 0.02, "churn_penalty": -0.005},
    ),
    # S206: 3 closes all matching -> +0.03
    (
        "S206",
        _ctx(closes=(
            _close(semantic_match=True),
            _close(slot_id=2, semantic_match=True),
            _close(slot_id=3, semantic_match=True),
        )),
        {"close_quality_term": 0.03, "churn_penalty": -0.0075},
    ),
    # S207: 4 closes all matching -> +0.04
    (
        "S207",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 5)
        )),
        {"close_quality_term": 0.04, "churn_penalty": -0.01},
    ),
    # S208: 5 closes all matching -> +0.05
    (
        "S208",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 6)
        )),
        {"close_quality_term": 0.05, "churn_penalty": -0.0125},
    ),
    # S209: 2 closes all mismatching -> -0.02
    (
        "S209",
        _ctx(closes=(
            _close(semantic_mismatch=True),
            _close(slot_id=2, semantic_mismatch=True),
        )),
        {"close_quality_term": -0.02, "churn_penalty": -0.005},
    ),
    # S210: 3 closes all mismatching -> -0.03
    (
        "S210",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 4)
        )),
        {"close_quality_term": -0.03, "churn_penalty": -0.0075},
    ),
    # S211: 5 closes all mismatching -> -0.05
    (
        "S211",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 6)
        )),
        {"close_quality_term": -0.05, "churn_penalty": -0.0125},
    ),
    # S212: 10 closes all mismatching -> -0.10
    (
        "S212",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 11)
        )),
        {"close_quality_term": -0.10, "churn_penalty": -0.025},
    ),
    # S213: mix 1 match + 1 mismatch -> 0.01 - 0.01 = 0.0
    (
        "S213",
        _ctx(closes=(
            _close(semantic_match=True),
            _close(slot_id=2, semantic_mismatch=True),
        )),
        {"close_quality_term": 0.0, "churn_penalty": -0.005},
    ),
    # S214: mix 2 match + 1 mismatch -> +0.01
    (
        "S214",
        _ctx(closes=(
            _close(semantic_match=True),
            _close(slot_id=2, semantic_match=True),
            _close(slot_id=3, semantic_mismatch=True),
        )),
        {"close_quality_term": 0.01, "churn_penalty": -0.0075},
    ),
    # S215: mix 1 match + 2 mismatch -> -0.01
    (
        "S215",
        _ctx(closes=(
            _close(semantic_match=True),
            _close(slot_id=2, semantic_mismatch=True),
            _close(slot_id=3, semantic_mismatch=True),
        )),
        {"close_quality_term": -0.01, "churn_penalty": -0.0075},
    ),
    # S216: single close neutral, hold_bars=50 -> quality 0.0
    (
        "S216",
        _ctx(closes=(_close(),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S217: 10 closes all matching -> +0.10
    (
        "S217",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 11)
        )),
        {"close_quality_term": 0.10, "churn_penalty": -0.025},
    ),
    # S218: 3 match + 3 mismatch -> 0.0
    (
        "S218",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 4)
        ) + tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(4, 7)
        )),
        {"close_quality_term": 0.0, "churn_penalty": -0.015},
    ),
    # S219: single close both True (edge case) with slot_id=5
    (
        "S219",
        _ctx(closes=(_close(slot_id=5, semantic_match=True, semantic_mismatch=True),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S220: 2 closes both True each -> 2*(+0.01 - 0.01) = 0.0
    (
        "S220",
        _ctx(closes=(
            _close(semantic_match=True, semantic_mismatch=True),
            _close(slot_id=2, semantic_match=True, semantic_mismatch=True),
        )),
        {"close_quality_term": 0.0, "churn_penalty": -0.005},
    ),
    # S221: 4 mismatching closes -> -0.04
    (
        "S221",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 5)
        )),
        {"close_quality_term": -0.04, "churn_penalty": -0.01},
    ),
    # S222: 7 matching closes -> +0.07
    (
        "S222",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 8)
        )),
        {"close_quality_term": 0.07, "churn_penalty": -0.0175},
    ),
    # S223: 5 match + 5 mismatch -> 0.0
    (
        "S223",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 6)
        ) + tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(6, 11)
        )),
        {"close_quality_term": 0.0, "churn_penalty": -0.025},
    ),
    # S224: single close match with pnl_usd=100 (pnl doesn't affect quality)
    (
        "S224",
        _ctx(closes=(_close(pnl_usd=100.0, semantic_match=True),)),
        {"close_quality_term": 0.01, "churn_penalty": -0.0025},
    ),
    # S225: single close mismatch with pnl_usd=-50 (pnl doesn't affect quality)
    (
        "S225",
        _ctx(closes=(_close(pnl_usd=-50.0, semantic_mismatch=True),)),
        {"close_quality_term": -0.01, "churn_penalty": -0.0025},
    ),
    # S226: single close match with hold_bars=100
    (
        "S226",
        _ctx(closes=(_close(hold_bars=100, semantic_match=True),)),
        {"close_quality_term": 0.01, "churn_penalty": -0.0025},
    ),
    # S227: 6 matching closes -> +0.06
    (
        "S227",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 7)
        )),
        {"close_quality_term": 0.06, "churn_penalty": -0.015},
    ),
    # S228: 8 mismatching closes -> -0.08
    (
        "S228",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 9)
        )),
        {"close_quality_term": -0.08, "churn_penalty": -0.02},
    ),
    # S229: 9 mismatching closes -> -0.09
    (
        "S229",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 10)
        )),
        {"close_quality_term": -0.09, "churn_penalty": -0.0225},
    ),
    # S230: 4 match + 2 mismatch -> +0.02
    (
        "S230",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 5)
        ) + tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(5, 7)
        )),
        {"close_quality_term": 0.02, "churn_penalty": -0.015},
    ),
    # S231: 2 match + 4 mismatch -> -0.02
    (
        "S231",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 3)
        ) + tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(3, 7)
        )),
        {"close_quality_term": -0.02, "churn_penalty": -0.015},
    ),
    # S232: 8 matching closes -> +0.08
    (
        "S232",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 9)
        )),
        {"close_quality_term": 0.08, "churn_penalty": -0.02},
    ),
    # S233: 9 matching closes -> +0.09
    (
        "S233",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True) for i in range(1, 10)
        )),
        {"close_quality_term": 0.09, "churn_penalty": -0.0225},
    ),
    # S234: 6 mismatching closes -> -0.06
    (
        "S234",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 7)
        )),
        {"close_quality_term": -0.06, "churn_penalty": -0.015},
    ),
    # S235: 7 mismatching closes -> -0.07
    (
        "S235",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_mismatch=True) for i in range(1, 8)
        )),
        {"close_quality_term": -0.07, "churn_penalty": -0.0175},
    ),
    # S236: single close both False, different slot_id
    (
        "S236",
        _ctx(closes=(_close(slot_id=99),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S237: 3 both-True closes -> each 0.0 quality -> total 0.0
    (
        "S237",
        _ctx(closes=tuple(
            _close(slot_id=i, semantic_match=True, semantic_mismatch=True)
            for i in range(1, 4)
        )),
        {"close_quality_term": 0.0, "churn_penalty": -0.0075},
    ),
    # S238: 1 match + 1 both-True + 1 mismatch -> +0.01 + 0.0 - 0.01 = 0.0
    (
        "S238",
        _ctx(closes=(
            _close(semantic_match=True),
            _close(slot_id=2, semantic_match=True, semantic_mismatch=True),
            _close(slot_id=3, semantic_mismatch=True),
        )),
        {"close_quality_term": 0.0, "churn_penalty": -0.0075},
    ),
    # S239: 1 match + 1 neutral -> +0.01
    (
        "S239",
        _ctx(closes=(
            _close(semantic_match=True),
            _close(slot_id=2),
        )),
        {"close_quality_term": 0.01, "churn_penalty": -0.005},
    ),
    # S240: 1 mismatch + 1 neutral -> -0.01
    (
        "S240",
        _ctx(closes=(
            _close(semantic_mismatch=True),
            _close(slot_id=2),
        )),
        {"close_quality_term": -0.01, "churn_penalty": -0.005},
    ),

    # ======================================================================
    # CLOSE QUALITY - AUTO EXIT PENALTIES (S241 - S300)
    # ======================================================================

    # S241: auto target exit -> quality -0.004, churn -0.00125
    (
        "S241",
        _ctx(closes=(_close(was_auto_exit=True, exit_reason="auto_target"),)),
        {"close_quality_term": -0.004, "churn_penalty": -0.00125},
    ),
    # S242: auto stop exit -> quality -0.015, churn -0.00125
    (
        "S242",
        _ctx(closes=(_close(was_auto_exit=True, exit_reason="auto_stop"),)),
        {"close_quality_term": -0.015, "churn_penalty": -0.00125},
    ),
    # S243: auto exit unknown reason -> quality 0.0, churn -0.00125
    (
        "S243",
        _ctx(closes=(_close(was_auto_exit=True, exit_reason="auto_unknown"),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.00125},
    ),
    # S244: manual close -> quality 0.0, churn -0.0025
    (
        "S244",
        _ctx(closes=(_close(was_auto_exit=False, exit_reason="manual_close"),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S245: auto target + semantic match -> -0.004 + 0.01 = +0.006
    (
        "S245",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target", semantic_match=True,
        ),)),
        {"close_quality_term": 0.006, "churn_penalty": -0.00125},
    ),
    # S246: auto stop + semantic match -> -0.015 + 0.01 = -0.005
    (
        "S246",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop", semantic_match=True,
        ),)),
        {"close_quality_term": -0.005, "churn_penalty": -0.00125},
    ),
    # S247: auto target + semantic mismatch -> -0.004 - 0.01 = -0.014
    (
        "S247",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target", semantic_mismatch=True,
        ),)),
        {"close_quality_term": -0.014, "churn_penalty": -0.00125},
    ),
    # S248: auto stop + semantic mismatch -> -0.015 - 0.01 = -0.025
    (
        "S248",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop", semantic_mismatch=True,
        ),)),
        {"close_quality_term": -0.025, "churn_penalty": -0.00125},
    ),
    # S249: 2 auto targets -> quality -0.008, churn -0.0025
    (
        "S249",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_target"),
        )),
        {"close_quality_term": -0.008, "churn_penalty": -0.0025},
    ),
    # S250: 2 auto stops -> quality -0.030, churn -0.0025
    (
        "S250",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_stop"),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"close_quality_term": -0.030, "churn_penalty": -0.0025},
    ),
    # S251: 1 auto target + 1 auto stop -> -0.004 - 0.015 = -0.019
    (
        "S251",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"close_quality_term": -0.019, "churn_penalty": -0.0025},
    ),
    # S252: 5 auto stops -> quality -0.075, churn 5*-0.00125 = -0.00625
    (
        "S252",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 6)
        )),
        {"close_quality_term": -0.075, "churn_penalty": -0.00625},
    ),
    # S253: 5 auto targets -> quality -0.020, churn -0.00625
    (
        "S253",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 6)
        )),
        {"close_quality_term": -0.020, "churn_penalty": -0.00625},
    ),
    # S254: 3 auto targets -> quality -0.012, churn -0.00375
    (
        "S254",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 4)
        )),
        {"close_quality_term": -0.012, "churn_penalty": -0.00375},
    ),
    # S255: 3 auto stops -> quality -0.045, churn -0.00375
    (
        "S255",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 4)
        )),
        {"close_quality_term": -0.045, "churn_penalty": -0.00375},
    ),
    # S256: auto target + both semantic True -> -0.004 + 0.01 - 0.01 = -0.004
    (
        "S256",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target",
            semantic_match=True, semantic_mismatch=True,
        ),)),
        {"close_quality_term": -0.004, "churn_penalty": -0.00125},
    ),
    # S257: auto stop + both semantic True -> -0.015 + 0.01 - 0.01 = -0.015
    (
        "S257",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop",
            semantic_match=True, semantic_mismatch=True,
        ),)),
        {"close_quality_term": -0.015, "churn_penalty": -0.00125},
    ),
    # S258: manual close + semantic match -> +0.01 quality
    (
        "S258",
        _ctx(closes=(_close(semantic_match=True),)),
        {"close_quality_term": 0.01, "churn_penalty": -0.0025},
    ),
    # S259: manual close + semantic mismatch -> -0.01 quality
    (
        "S259",
        _ctx(closes=(_close(semantic_mismatch=True),)),
        {"close_quality_term": -0.01, "churn_penalty": -0.0025},
    ),
    # S260: auto exit with empty exit_reason -> quality 0.0
    (
        "S260",
        _ctx(closes=(_close(was_auto_exit=True, exit_reason=""),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.00125},
    ),
    # S261: 4 auto targets -> quality -0.016
    (
        "S261",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 5)
        )),
        {"close_quality_term": -0.016, "churn_penalty": -0.005},
    ),
    # S262: 4 auto stops -> quality -0.060
    (
        "S262",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 5)
        )),
        {"close_quality_term": -0.060, "churn_penalty": -0.005},
    ),
    # S263: 2 auto targets + semantic match each -> 2*(-0.004+0.01) = +0.012
    (
        "S263",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target", semantic_match=True),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_target", semantic_match=True),
        )),
        {"close_quality_term": 0.012, "churn_penalty": -0.0025},
    ),
    # S264: 2 auto stops + semantic match each -> 2*(-0.015+0.01) = -0.010
    (
        "S264",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_stop", semantic_match=True),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop", semantic_match=True),
        )),
        {"close_quality_term": -0.010, "churn_penalty": -0.0025},
    ),
    # S265: 2 auto targets + semantic mismatch each -> 2*(-0.004-0.01) = -0.028
    (
        "S265",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target", semantic_mismatch=True),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_target", semantic_mismatch=True),
        )),
        {"close_quality_term": -0.028, "churn_penalty": -0.0025},
    ),
    # S266: 2 auto stops + semantic mismatch each -> 2*(-0.015-0.01) = -0.050
    (
        "S266",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_stop", semantic_mismatch=True),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop", semantic_mismatch=True),
        )),
        {"close_quality_term": -0.050, "churn_penalty": -0.0025},
    ),
    # S267: 1 auto target + 1 manual, both with semantic match
    #   target: -0.004 + 0.01 = +0.006
    #   manual: +0.01
    #   total quality = +0.016
    (
        "S267",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target", semantic_match=True),
            _close(slot_id=2, semantic_match=True),
        )),
        {"close_quality_term": 0.016, "churn_penalty": -0.00375},
    ),
    # S268: 1 auto stop + 1 manual, both with semantic mismatch
    #   stop: -0.015 - 0.01 = -0.025
    #   manual: -0.01
    #   total quality = -0.035
    (
        "S268",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_stop", semantic_mismatch=True),
            _close(slot_id=2, semantic_mismatch=True),
        )),
        {"close_quality_term": -0.035, "churn_penalty": -0.00375},
    ),
    # S269: auto target + semantic match + pnl positive -> quality +0.006
    (
        "S269",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target",
            semantic_match=True, pnl_usd=50.0,
        ),)),
        {"close_quality_term": 0.006, "churn_penalty": -0.00125},
    ),
    # S270: auto stop + semantic mismatch + pnl negative -> quality -0.025
    (
        "S270",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop",
            semantic_mismatch=True, pnl_usd=-100.0,
        ),)),
        {"close_quality_term": -0.025, "churn_penalty": -0.00125},
    ),
    # S271: 3 auto targets + semantic match each -> 3*(+0.006) = +0.018
    (
        "S271",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target", semantic_match=True)
            for i in range(1, 4)
        )),
        {"close_quality_term": 0.018, "churn_penalty": -0.00375},
    ),
    # S272: 3 auto stops + semantic mismatch each -> 3*(-0.025) = -0.075
    (
        "S272",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop", semantic_mismatch=True)
            for i in range(1, 4)
        )),
        {"close_quality_term": -0.075, "churn_penalty": -0.00375},
    ),
    # S273: 1 auto target + 1 auto stop + 1 auto unknown
    #   target: -0.004, stop: -0.015, unknown: 0.0 -> -0.019
    (
        "S273",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop"),
            _close(slot_id=3, was_auto_exit=True, exit_reason="auto_unknown"),
        )),
        {"close_quality_term": -0.019, "churn_penalty": -0.00375},
    ),
    # S274: auto unknown + semantic match -> quality +0.01
    (
        "S274",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_unknown", semantic_match=True,
        ),)),
        {"close_quality_term": 0.01, "churn_penalty": -0.00125},
    ),
    # S275: auto unknown + semantic mismatch -> quality -0.01
    (
        "S275",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_unknown", semantic_mismatch=True,
        ),)),
        {"close_quality_term": -0.01, "churn_penalty": -0.00125},
    ),
    # S276: 10 auto stops -> quality -0.150
    (
        "S276",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 11)
        )),
        {"close_quality_term": -0.150, "churn_penalty": -0.0125},
    ),
    # S277: 10 auto targets -> quality -0.040
    (
        "S277",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 11)
        )),
        {"close_quality_term": -0.040, "churn_penalty": -0.0125},
    ),
    # S278: 5 auto targets + semantic match each -> 5*(+0.006) = +0.030
    (
        "S278",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target", semantic_match=True)
            for i in range(1, 6)
        )),
        {"close_quality_term": 0.030, "churn_penalty": -0.00625},
    ),
    # S279: 5 auto stops + semantic match each -> 5*(-0.005) = -0.025
    (
        "S279",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop", semantic_match=True)
            for i in range(1, 6)
        )),
        {"close_quality_term": -0.025, "churn_penalty": -0.00625},
    ),
    # S280: 5 auto targets + semantic mismatch each -> 5*(-0.014) = -0.070
    (
        "S280",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target", semantic_mismatch=True)
            for i in range(1, 6)
        )),
        {"close_quality_term": -0.070, "churn_penalty": -0.00625},
    ),
    # S281: 5 auto stops + semantic mismatch each -> 5*(-0.025) = -0.125
    (
        "S281",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop", semantic_mismatch=True)
            for i in range(1, 6)
        )),
        {"close_quality_term": -0.125, "churn_penalty": -0.00625},
    ),
    # S282: 2 auto targets + 3 auto stops
    #   quality: 2*(-0.004) + 3*(-0.015) = -0.008 - 0.045 = -0.053
    (
        "S282",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 3)
        ) + tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(3, 6)
        )),
        {"close_quality_term": -0.053, "churn_penalty": -0.00625},
    ),
    # S283: 3 auto targets + 2 auto stops
    #   quality: 3*(-0.004) + 2*(-0.015) = -0.012 - 0.030 = -0.042
    (
        "S283",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 4)
        ) + tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(4, 6)
        )),
        {"close_quality_term": -0.042, "churn_penalty": -0.00625},
    ),
    # S284: auto target + both semantic -> -0.004 + 0.01 - 0.01 = -0.004
    (
        "S284",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target",
            semantic_match=True, semantic_mismatch=True,
        ),)),
        {"close_quality_term": -0.004, "churn_penalty": -0.00125},
    ),
    # S285: auto stop + both semantic -> -0.015 + 0.01 - 0.01 = -0.015
    (
        "S285",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop",
            semantic_match=True, semantic_mismatch=True,
        ),)),
        {"close_quality_term": -0.015, "churn_penalty": -0.00125},
    ),
    # S286: manual close + auto target
    #   manual: quality 0.0, churn -0.0025
    #   target: quality -0.004, churn -0.00125
    (
        "S286",
        _ctx(closes=(
            _close(),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_target"),
        )),
        {"close_quality_term": -0.004, "churn_penalty": -0.00375},
    ),
    # S287: manual close + auto stop
    #   manual: quality 0.0, churn -0.0025
    #   stop: quality -0.015, churn -0.00125
    (
        "S287",
        _ctx(closes=(
            _close(),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"close_quality_term": -0.015, "churn_penalty": -0.00375},
    ),
    # S288: 2 manual + 1 auto target -> quality -0.004
    #   churn: 2*(-0.0025) + 1*(-0.00125) = -0.00625
    (
        "S288",
        _ctx(closes=(
            _close(),
            _close(slot_id=2),
            _close(slot_id=3, was_auto_exit=True, exit_reason="auto_target"),
        )),
        {"close_quality_term": -0.004, "churn_penalty": -0.00625},
    ),
    # S289: 2 manual + 1 auto stop -> quality -0.015
    (
        "S289",
        _ctx(closes=(
            _close(),
            _close(slot_id=2),
            _close(slot_id=3, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"close_quality_term": -0.015, "churn_penalty": -0.00625},
    ),
    # S290: auto target with hold_bars=50 (no quick close) + semantic match
    #   quality: -0.004 + 0.01 = +0.006
    (
        "S290",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target",
            hold_bars=50, semantic_match=True,
        ),)),
        {"close_quality_term": 0.006, "churn_penalty": -0.00125},
    ),
    # S291: 6 auto targets -> quality -0.024
    (
        "S291",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 7)
        )),
        {"close_quality_term": -0.024, "churn_penalty": -0.0075},
    ),
    # S292: 7 auto targets -> quality -0.028
    (
        "S292",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 8)
        )),
        {"close_quality_term": -0.028, "churn_penalty": -0.00875},
    ),
    # S293: 6 auto stops -> quality -0.090
    (
        "S293",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 7)
        )),
        {"close_quality_term": -0.090, "churn_penalty": -0.0075},
    ),
    # S294: 7 auto stops -> quality -0.105
    (
        "S294",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 8)
        )),
        {"close_quality_term": -0.105, "churn_penalty": -0.00875},
    ),
    # S295: 1 auto target (match) + 1 auto stop (mismatch)
    #   target: -0.004+0.01 = +0.006
    #   stop: -0.015-0.01 = -0.025
    #   total quality = -0.019
    (
        "S295",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target", semantic_match=True),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop", semantic_mismatch=True),
        )),
        {"close_quality_term": -0.019, "churn_penalty": -0.0025},
    ),
    # S296: 1 auto target (mismatch) + 1 auto stop (match)
    #   target: -0.004-0.01 = -0.014
    #   stop: -0.015+0.01 = -0.005
    #   total quality = -0.019
    (
        "S296",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_target", semantic_mismatch=True),
            _close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop", semantic_match=True),
        )),
        {"close_quality_term": -0.019, "churn_penalty": -0.0025},
    ),
    # S297: 8 auto targets -> quality -0.032
    (
        "S297",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 9)
        )),
        {"close_quality_term": -0.032, "churn_penalty": -0.01},
    ),
    # S298: 8 auto stops -> quality -0.120
    (
        "S298",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 9)
        )),
        {"close_quality_term": -0.120, "churn_penalty": -0.01},
    ),
    # S299: 9 auto targets -> quality -0.036
    (
        "S299",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 10)
        )),
        {"close_quality_term": -0.036, "churn_penalty": -0.01125},
    ),
    # S300: 9 auto stops -> quality -0.135
    (
        "S300",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 10)
        )),
        {"close_quality_term": -0.135, "churn_penalty": -0.01125},
    ),

    # ======================================================================
    # CHURN PENALTY - CLOSE EVENTS (S301 - S350)
    # ======================================================================

    # S301: single manual close -> churn -0.0025
    (
        "S301",
        _ctx(closes=(_close(),)),
        {"churn_penalty": -0.0025},
    ),
    # S302: single auto exit -> churn -0.00125
    (
        "S302",
        _ctx(closes=(_close(was_auto_exit=True, exit_reason="auto_target"),)),
        {"churn_penalty": -0.00125},
    ),
    # S303: manual close hold_bars < 5 (hold_bars=3) -> -0.0025 - 0.005 = -0.0075
    (
        "S303",
        _ctx(closes=(_close(hold_bars=3),)),
        {"churn_penalty": -0.0075},
    ),
    # S304: auto exit hold_bars < 5 (hold_bars=3) -> -0.00125 - 0.005 = -0.00625
    (
        "S304",
        _ctx(closes=(_close(hold_bars=3, was_auto_exit=True, exit_reason="auto_target"),)),
        {"churn_penalty": -0.00625},
    ),
    # S305: hold_bars=0 manual -> -0.0025 - 0.005 = -0.0075
    (
        "S305",
        _ctx(closes=(_close(hold_bars=0),)),
        {"churn_penalty": -0.0075},
    ),
    # S306: hold_bars=1 manual -> -0.0025 - 0.005 = -0.0075
    (
        "S306",
        _ctx(closes=(_close(hold_bars=1),)),
        {"churn_penalty": -0.0075},
    ),
    # S307: hold_bars=2 manual -> -0.0025 - 0.005 = -0.0075
    (
        "S307",
        _ctx(closes=(_close(hold_bars=2),)),
        {"churn_penalty": -0.0075},
    ),
    # S308: hold_bars=3 manual -> -0.0025 - 0.005 = -0.0075
    (
        "S308",
        _ctx(closes=(_close(hold_bars=3),)),
        {"churn_penalty": -0.0075},
    ),
    # S309: hold_bars=4 manual -> -0.0025 - 0.005 = -0.0075
    (
        "S309",
        _ctx(closes=(_close(hold_bars=4),)),
        {"churn_penalty": -0.0075},
    ),
    # S310: hold_bars=5 manual -> -0.0025 (NO quick close)
    (
        "S310",
        _ctx(closes=(_close(hold_bars=5),)),
        {"churn_penalty": -0.0025},
    ),
    # S311: hold_bars=4 vs 5 boundary - hold_bars=4 -> quick close triggers
    (
        "S311",
        _ctx(closes=(_close(hold_bars=4),)),
        {"churn_penalty": -0.0075},
    ),
    # S312: hold_bars=5 boundary - no quick close
    (
        "S312",
        _ctx(closes=(_close(hold_bars=5),)),
        {"churn_penalty": -0.0025},
    ),
    # S313: hold_bars=6 manual -> -0.0025 (no quick close)
    (
        "S313",
        _ctx(closes=(_close(hold_bars=6),)),
        {"churn_penalty": -0.0025},
    ),
    # S314: hold_bars=0 auto exit -> -0.00125 - 0.005 = -0.00625
    (
        "S314",
        _ctx(closes=(_close(hold_bars=0, was_auto_exit=True, exit_reason="auto_stop"),)),
        {"churn_penalty": -0.00625},
    ),
    # S315: hold_bars=1 auto exit -> -0.00125 - 0.005 = -0.00625
    (
        "S315",
        _ctx(closes=(_close(hold_bars=1, was_auto_exit=True, exit_reason="auto_target"),)),
        {"churn_penalty": -0.00625},
    ),
    # S316: hold_bars=2 auto exit -> -0.00125 - 0.005 = -0.00625
    (
        "S316",
        _ctx(closes=(_close(hold_bars=2, was_auto_exit=True, exit_reason="auto_target"),)),
        {"churn_penalty": -0.00625},
    ),
    # S317: hold_bars=3 auto exit -> -0.00125 - 0.005 = -0.00625
    (
        "S317",
        _ctx(closes=(_close(hold_bars=3, was_auto_exit=True, exit_reason="auto_stop"),)),
        {"churn_penalty": -0.00625},
    ),
    # S318: hold_bars=4 auto exit -> -0.00125 - 0.005 = -0.00625
    (
        "S318",
        _ctx(closes=(_close(hold_bars=4, was_auto_exit=True, exit_reason="auto_target"),)),
        {"churn_penalty": -0.00625},
    ),
    # S319: hold_bars=5 auto exit -> -0.00125 (no quick close)
    (
        "S319",
        _ctx(closes=(_close(hold_bars=5, was_auto_exit=True, exit_reason="auto_stop"),)),
        {"churn_penalty": -0.00125},
    ),
    # S320: 5 manual closes -> churn 5*(-0.0025) = -0.0125
    (
        "S320",
        _ctx(closes=tuple(
            _close(slot_id=i) for i in range(1, 6)
        )),
        {"churn_penalty": -0.0125},
    ),
    # S321: 10 manual closes -> churn -0.025
    (
        "S321",
        _ctx(closes=tuple(
            _close(slot_id=i) for i in range(1, 11)
        )),
        {"churn_penalty": -0.025},
    ),
    # S322: 5 auto exits -> churn 5*(-0.00125) = -0.00625
    (
        "S322",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 6)
        )),
        {"churn_penalty": -0.00625},
    ),
    # S323: 10 auto exits -> churn 10*(-0.00125) = -0.0125
    (
        "S323",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 11)
        )),
        {"churn_penalty": -0.0125},
    ),
    # S324: 10 manual quick closes (hold_bars=1) -> 10*(-0.0025 - 0.005) = -0.075
    (
        "S324",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=1) for i in range(1, 11)
        )),
        {"churn_penalty": -0.075},
    ),
    # S325: 5 manual quick closes (hold_bars=1) -> 5*(-0.0075) = -0.0375
    (
        "S325",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=1) for i in range(1, 6)
        )),
        {"churn_penalty": -0.0375},
    ),
    # S326: 2 manual + 2 auto -> churn: 2*(-0.0025) + 2*(-0.00125) = -0.0075
    (
        "S326",
        _ctx(closes=(
            _close(slot_id=1),
            _close(slot_id=2),
            _close(slot_id=3, was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=4, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"churn_penalty": -0.0075},
    ),
    # S327: 3 manual + 2 auto -> churn: 3*(-0.0025) + 2*(-0.00125) = -0.01
    (
        "S327",
        _ctx(closes=(
            _close(slot_id=1),
            _close(slot_id=2),
            _close(slot_id=3),
            _close(slot_id=4, was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=5, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"churn_penalty": -0.01},
    ),
    # S328: hold_bars=10 manual -> -0.0025 (no quick)
    (
        "S328",
        _ctx(closes=(_close(hold_bars=10),)),
        {"churn_penalty": -0.0025},
    ),
    # S329: hold_bars=100 manual -> -0.0025 (no quick)
    (
        "S329",
        _ctx(closes=(_close(hold_bars=100),)),
        {"churn_penalty": -0.0025},
    ),
    # S330: hold_bars=1000 auto -> -0.00125 (no quick)
    (
        "S330",
        _ctx(closes=(_close(hold_bars=1000, was_auto_exit=True, exit_reason="auto_target"),)),
        {"churn_penalty": -0.00125},
    ),
    # S331: 3 quick manual (hold_bars=0,1,2) -> 3*(-0.0075) = -0.0225
    (
        "S331",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=0),
            _close(slot_id=2, hold_bars=1),
            _close(slot_id=3, hold_bars=2),
        )),
        {"churn_penalty": -0.0225},
    ),
    # S332: 2 quick auto (hold_bars=0,4) -> 2*(-0.00625) = -0.0125
    (
        "S332",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=0, was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=2, hold_bars=4, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"churn_penalty": -0.0125},
    ),
    # S333: 1 quick manual + 1 non-quick manual
    #   quick: -0.0025 - 0.005 = -0.0075
    #   non-quick: -0.0025
    #   total: -0.01
    (
        "S333",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=2),
            _close(slot_id=2, hold_bars=10),
        )),
        {"churn_penalty": -0.01},
    ),
    # S334: 1 quick auto + 1 non-quick auto
    #   quick: -0.00125 - 0.005 = -0.00625
    #   non-quick: -0.00125
    #   total: -0.0075
    (
        "S334",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=3, was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=2, hold_bars=50, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"churn_penalty": -0.0075},
    ),
    # S335: 1 quick manual + 1 quick auto
    #   manual: -0.0025 - 0.005 = -0.0075
    #   auto: -0.00125 - 0.005 = -0.00625
    #   total: -0.01375
    (
        "S335",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=1),
            _close(slot_id=2, hold_bars=1, was_auto_exit=True, exit_reason="auto_target"),
        )),
        {"churn_penalty": -0.01375},
    ),
    # S336: 5 quick auto exits (hold_bars=0) -> 5*(-0.00625) = -0.03125
    (
        "S336",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=0, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 6)
        )),
        {"churn_penalty": -0.03125},
    ),
    # S337: 10 quick auto exits (hold_bars=1) -> 10*(-0.00625) = -0.0625
    (
        "S337",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=1, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 11)
        )),
        {"churn_penalty": -0.0625},
    ),
    # S338: 2 manual closes hold_bars=50 -> 2*(-0.0025) = -0.005
    (
        "S338",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=50),
            _close(slot_id=2, hold_bars=50),
        )),
        {"churn_penalty": -0.005},
    ),
    # S339: 3 auto exits hold_bars=50 -> 3*(-0.00125) = -0.00375
    (
        "S339",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=50, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 4)
        )),
        {"churn_penalty": -0.00375},
    ),
    # S340: 4 manual quick (hold_bars=4) -> 4*(-0.0075) = -0.03
    (
        "S340",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=4) for i in range(1, 5)
        )),
        {"churn_penalty": -0.03},
    ),
    # S341: 4 auto quick (hold_bars=4) -> 4*(-0.00625) = -0.025
    (
        "S341",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=4, was_auto_exit=True, exit_reason="auto_stop")
            for i in range(1, 5)
        )),
        {"churn_penalty": -0.025},
    ),
    # S342: hold_bars=0 immediate close auto -> -0.00625
    (
        "S342",
        _ctx(closes=(_close(hold_bars=0, was_auto_exit=True, exit_reason="auto_stop"),)),
        {"churn_penalty": -0.00625},
    ),
    # S343: 3 manual non-quick -> 3*(-0.0025) = -0.0075
    (
        "S343",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=20) for i in range(1, 4)
        )),
        {"churn_penalty": -0.0075},
    ),
    # S344: 2 quick manual + 3 non-quick auto
    #   quick manual: 2*(-0.0075) = -0.015
    #   non-quick auto: 3*(-0.00125) = -0.00375
    #   total: -0.01875
    (
        "S344",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=2),
            _close(slot_id=2, hold_bars=3),
            _close(slot_id=3, hold_bars=50, was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=4, hold_bars=50, was_auto_exit=True, exit_reason="auto_stop"),
            _close(slot_id=5, hold_bars=50, was_auto_exit=True, exit_reason="auto_target"),
        )),
        {"churn_penalty": -0.01875},
    ),
    # S345: 7 manual closes -> 7*(-0.0025) = -0.0175
    (
        "S345",
        _ctx(closes=tuple(
            _close(slot_id=i) for i in range(1, 8)
        )),
        {"churn_penalty": -0.0175},
    ),
    # S346: 7 auto exits -> 7*(-0.00125) = -0.00875
    (
        "S346",
        _ctx(closes=tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(1, 8)
        )),
        {"churn_penalty": -0.00875},
    ),
    # S347: 1 quick manual (hold_bars=0) + 1 non-quick manual (hold_bars=5)
    #   quick: -0.0025 - 0.005 = -0.0075
    #   non-quick: -0.0025
    #   total: -0.01
    (
        "S347",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=0),
            _close(slot_id=2, hold_bars=5),
        )),
        {"churn_penalty": -0.01},
    ),
    # S348: 1 quick auto (hold_bars=4) + 1 non-quick auto (hold_bars=5)
    #   quick auto: -0.00125 - 0.005 = -0.00625
    #   non-quick auto: -0.00125
    #   total: -0.0075
    (
        "S348",
        _ctx(closes=(
            _close(slot_id=1, hold_bars=4, was_auto_exit=True, exit_reason="auto_target"),
            _close(slot_id=2, hold_bars=5, was_auto_exit=True, exit_reason="auto_stop"),
        )),
        {"churn_penalty": -0.0075},
    ),
    # S349: 6 quick manual closes (hold_bars=0) -> 6*(-0.0075) = -0.045
    (
        "S349",
        _ctx(closes=tuple(
            _close(slot_id=i, hold_bars=0) for i in range(1, 7)
        )),
        {"churn_penalty": -0.045},
    ),
    # S350: 8 manual + 2 auto -> 8*(-0.0025) + 2*(-0.00125) = -0.0225
    (
        "S350",
        _ctx(closes=tuple(
            _close(slot_id=i) for i in range(1, 9)
        ) + tuple(
            _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target")
            for i in range(9, 11)
        )),
        {"churn_penalty": -0.0225},
    ),

    # ======================================================================
    # CHURN PENALTY - ENTRY EVENTS (S351 - S380)
    # ======================================================================
    # Note: entries also affect reentry_quality_term.
    # For entries with semantic_match=True, quality_score=0.0:
    #   reentry_quality_term += 0.01 (semantic match bonus)
    # For entries with semantic_match=False, quality_score=0.0:
    #   reentry_quality_term -= 0.005 (half mismatch penalty)

    # S351: single entry -> churn -0.0025
    (
        "S351",
        _ctx(entries=(_entry(),)),
        {"churn_penalty": -0.0025, "reentry_quality_term": 0.01},
    ),
    # S352: 2 entries -> churn -0.005
    (
        "S352",
        _ctx(entries=(_entry(), _entry(slot_id=2))),
        {"churn_penalty": -0.005, "reentry_quality_term": 0.02},
    ),
    # S353: 3 entries -> churn -0.0075
    (
        "S353",
        _ctx(entries=tuple(_entry(slot_id=i) for i in range(1, 4))),
        {"churn_penalty": -0.0075, "reentry_quality_term": 0.03},
    ),
    # S354: 5 entries -> churn -0.0125
    (
        "S354",
        _ctx(entries=tuple(_entry(slot_id=i) for i in range(1, 6))),
        {"churn_penalty": -0.0125, "reentry_quality_term": 0.05},
    ),
    # S355: 10 entries -> churn -0.025
    (
        "S355",
        _ctx(entries=tuple(_entry(slot_id=i) for i in range(1, 11))),
        {"churn_penalty": -0.025, "reentry_quality_term": 0.10},
    ),
    # S356: entry + manual close
    #   entry churn: -0.0025
    #   close churn: -0.0025
    #   total churn: -0.005
    (
        "S356",
        _ctx(
            entries=(_entry(),),
            closes=(_close(),),
        ),
        {"churn_penalty": -0.005, "reentry_quality_term": 0.01},
    ),
    # S357: entry + auto exit close
    #   entry churn: -0.0025
    #   close churn: -0.00125
    #   total churn: -0.00375
    (
        "S357",
        _ctx(
            entries=(_entry(),),
            closes=(_close(was_auto_exit=True, exit_reason="auto_target"),),
        ),
        {"churn_penalty": -0.00375, "reentry_quality_term": 0.01},
    ),
    # S358: 2 entries + 1 manual close
    #   entry churn: 2*(-0.0025) = -0.005
    #   close churn: -0.0025
    #   total: -0.0075
    (
        "S358",
        _ctx(
            entries=(_entry(), _entry(slot_id=2)),
            closes=(_close(),),
        ),
        {"churn_penalty": -0.0075, "reentry_quality_term": 0.02},
    ),
    # S359: entry with quality_score=5.0 (churn same -0.0025)
    (
        "S359",
        _ctx(entries=(_entry(quality_score=5.0),)),
        {"churn_penalty": -0.0025},
    ),
    # S360: entry with quality_score=-5.0 (churn same -0.0025)
    (
        "S360",
        _ctx(entries=(_entry(quality_score=-5.0),)),
        {"churn_penalty": -0.0025},
    ),
    # S361: entry with quality_score=0.0 (churn same -0.0025)
    (
        "S361",
        _ctx(entries=(_entry(quality_score=0.0),)),
        {"churn_penalty": -0.0025},
    ),
    # S362: entry with quality_score=100.0 (churn same -0.0025)
    (
        "S362",
        _ctx(entries=(_entry(quality_score=100.0),)),
        {"churn_penalty": -0.0025},
    ),
    # S363: entry + manual close in same step
    #   churn: -0.0025 (entry) + -0.0025 (close) = -0.005
    (
        "S363",
        _ctx(
            entries=(_entry(slot_id=1),),
            closes=(_close(slot_id=2),),
        ),
        {"churn_penalty": -0.005},
    ),
    # S364: entry + auto exit in same step
    #   churn: -0.0025 (entry) + -0.00125 (close) = -0.00375
    (
        "S364",
        _ctx(
            entries=(_entry(slot_id=1),),
            closes=(_close(slot_id=2, was_auto_exit=True, exit_reason="auto_stop"),),
        ),
        {"churn_penalty": -0.00375},
    ),
    # S365: 4 entries -> churn 4*(-0.0025) = -0.01
    (
        "S365",
        _ctx(entries=tuple(_entry(slot_id=i) for i in range(1, 5))),
        {"churn_penalty": -0.01, "reentry_quality_term": 0.04},
    ),
    # S366: entry with semantic_match=False (churn still -0.0025)
    (
        "S366",
        _ctx(entries=(_entry(semantic_match=False),)),
        {"churn_penalty": -0.0025, "reentry_quality_term": -0.005},
    ),
    # S367: 2 entries + 2 manual closes
    #   churn: 2*(-0.0025) + 2*(-0.0025) = -0.01
    (
        "S367",
        _ctx(
            entries=(_entry(), _entry(slot_id=2)),
            closes=(_close(slot_id=3), _close(slot_id=4)),
        ),
        {"churn_penalty": -0.01},
    ),
    # S368: 2 entries + 2 auto exits
    #   churn: 2*(-0.0025) + 2*(-0.00125) = -0.0075
    (
        "S368",
        _ctx(
            entries=(_entry(), _entry(slot_id=2)),
            closes=(
                _close(slot_id=3, was_auto_exit=True, exit_reason="auto_target"),
                _close(slot_id=4, was_auto_exit=True, exit_reason="auto_stop"),
            ),
        ),
        {"churn_penalty": -0.0075},
    ),
    # S369: 3 entries + 1 auto exit
    #   churn: 3*(-0.0025) + 1*(-0.00125) = -0.00875
    (
        "S369",
        _ctx(
            entries=tuple(_entry(slot_id=i) for i in range(1, 4)),
            closes=(_close(slot_id=4, was_auto_exit=True, exit_reason="auto_target"),),
        ),
        {"churn_penalty": -0.00875},
    ),
    # S370: 1 entry + 3 manual closes
    #   churn: -0.0025 + 3*(-0.0025) = -0.01
    (
        "S370",
        _ctx(
            entries=(_entry(),),
            closes=tuple(_close(slot_id=i) for i in range(2, 5)),
        ),
        {"churn_penalty": -0.01},
    ),
    # S371: entry with is_hedge=True, hedge_helpful=True (churn same -0.0025)
    (
        "S371",
        _ctx(entries=(_entry(is_hedge=True, hedge_helpful=True),)),
        {"churn_penalty": -0.0025},
    ),
    # S372: entry with is_hedge=True, hedge_helpful=False (churn same -0.0025)
    (
        "S372",
        _ctx(entries=(_entry(is_hedge=True, hedge_helpful=False),)),
        {"churn_penalty": -0.0025},
    ),
    # S373: entry with semantic_target_is_no_edge=True (churn same -0.0025)
    (
        "S373",
        _ctx(entries=(_entry(semantic_target_is_no_edge=True),)),
        {"churn_penalty": -0.0025},
    ),
    # S374: 6 entries -> churn -0.015
    (
        "S374",
        _ctx(entries=tuple(_entry(slot_id=i) for i in range(1, 7))),
        {"churn_penalty": -0.015},
    ),
    # S375: 7 entries -> churn -0.0175
    (
        "S375",
        _ctx(entries=tuple(_entry(slot_id=i) for i in range(1, 8))),
        {"churn_penalty": -0.0175},
    ),
    # S376: 8 entries -> churn -0.02
    (
        "S376",
        _ctx(entries=tuple(_entry(slot_id=i) for i in range(1, 9))),
        {"churn_penalty": -0.02},
    ),
    # S377: 1 entry + 1 quick manual close (hold_bars=2)
    #   churn: -0.0025 (entry) + -0.0025 - 0.005 (close) = -0.01
    (
        "S377",
        _ctx(
            entries=(_entry(),),
            closes=(_close(hold_bars=2),),
        ),
        {"churn_penalty": -0.01},
    ),
    # S378: 1 entry + 1 quick auto close (hold_bars=3)
    #   churn: -0.0025 (entry) + -0.00125 - 0.005 (close) = -0.00875
    (
        "S378",
        _ctx(
            entries=(_entry(),),
            closes=(_close(hold_bars=3, was_auto_exit=True, exit_reason="auto_target"),),
        ),
        {"churn_penalty": -0.00875},
    ),
    # S379: 2 entries + 1 quick manual close + 1 non-quick auto close
    #   entries: 2*(-0.0025) = -0.005
    #   quick manual: -0.0025 - 0.005 = -0.0075
    #   non-quick auto: -0.00125
    #   total: -0.01375
    (
        "S379",
        _ctx(
            entries=(_entry(), _entry(slot_id=2)),
            closes=(
                _close(slot_id=3, hold_bars=1),
                _close(slot_id=4, hold_bars=50, was_auto_exit=True, exit_reason="auto_target"),
            ),
        ),
        {"churn_penalty": -0.01375},
    ),
    # S380: 3 entries + 3 manual closes -> churn 3*(-0.0025) + 3*(-0.0025) = -0.015
    (
        "S380",
        _ctx(
            entries=tuple(_entry(slot_id=i) for i in range(1, 4)),
            closes=tuple(_close(slot_id=i) for i in range(4, 7)),
        ),
        {"churn_penalty": -0.015},
    ),

    # ======================================================================
    # COMBINED CLOSE QUALITY + CHURN (S381 - S400)
    # ======================================================================

    # S381: manual close, semantic match, quick close
    #   quality: +0.01
    #   churn: -0.0025 - 0.005 = -0.0075
    (
        "S381",
        _ctx(closes=(_close(semantic_match=True, hold_bars=2),)),
        {"close_quality_term": 0.01, "churn_penalty": -0.0075},
    ),
    # S382: auto stop, semantic mismatch, quick close
    #   quality: -0.015 - 0.01 = -0.025
    #   churn: -0.00125 - 0.005 = -0.00625
    (
        "S382",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop",
            semantic_mismatch=True, hold_bars=2,
        ),)),
        {"close_quality_term": -0.025, "churn_penalty": -0.00625},
    ),
    # S383: auto target, semantic match, quick close
    #   quality: -0.004 + 0.01 = +0.006
    #   churn: -0.00125 - 0.005 = -0.00625
    (
        "S383",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target",
            semantic_match=True, hold_bars=1,
        ),)),
        {"close_quality_term": 0.006, "churn_penalty": -0.00625},
    ),
    # S384: auto stop, semantic match, quick close
    #   quality: -0.015 + 0.01 = -0.005
    #   churn: -0.00125 - 0.005 = -0.00625
    (
        "S384",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop",
            semantic_match=True, hold_bars=0,
        ),)),
        {"close_quality_term": -0.005, "churn_penalty": -0.00625},
    ),
    # S385: auto target, semantic mismatch, quick close
    #   quality: -0.004 - 0.01 = -0.014
    #   churn: -0.00125 - 0.005 = -0.00625
    (
        "S385",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_target",
            semantic_mismatch=True, hold_bars=3,
        ),)),
        {"close_quality_term": -0.014, "churn_penalty": -0.00625},
    ),
    # S386: zero-event step (no closes, no entries) -> both 0.0
    (
        "S386",
        _ctx(),
        {"close_quality_term": 0.0, "churn_penalty": 0.0},
    ),
    # S387: close with hold_bars=0 immediate manual close
    #   quality: 0.0
    #   churn: -0.0025 - 0.005 = -0.0075
    (
        "S387",
        _ctx(closes=(_close(hold_bars=0),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0075},
    ),
    # S388: maximum penalty scenario: 2 auto stops, both mismatched, both quick + 2 entries
    #   close quality: 2*(-0.015 - 0.01) = 2*(-0.025) = -0.050
    #   close churn: 2*(-0.00125 - 0.005) = 2*(-0.00625) = -0.0125
    #   entry churn: 2*(-0.0025) = -0.005
    #   total churn: -0.0175
    (
        "S388",
        _ctx(
            entries=(_entry(), _entry(slot_id=2)),
            closes=(
                _close(slot_id=3, was_auto_exit=True, exit_reason="auto_stop",
                       semantic_mismatch=True, hold_bars=1),
                _close(slot_id=4, was_auto_exit=True, exit_reason="auto_stop",
                       semantic_mismatch=True, hold_bars=2),
            ),
        ),
        {"close_quality_term": -0.050, "churn_penalty": -0.0175},
    ),
    # S389: 5 closes + 2 entries, mixed types
    #   close 1: manual, match, non-quick (hb=10): quality +0.01, churn -0.0025
    #   close 2: auto target, mismatch, quick (hb=1): quality -0.004-0.01=-0.014, churn -0.00125-0.005=-0.00625
    #   close 3: auto stop, match, non-quick (hb=20): quality -0.015+0.01=-0.005, churn -0.00125
    #   close 4: manual, neutral, quick (hb=3): quality 0.0, churn -0.0025-0.005=-0.0075
    #   close 5: auto target, match, non-quick (hb=50): quality -0.004+0.01=+0.006, churn -0.00125
    #   total close quality: 0.01 - 0.014 - 0.005 + 0.0 + 0.006 = -0.003
    #   total close churn: -0.0025 - 0.00625 - 0.00125 - 0.0075 - 0.00125 = -0.01875
    #   entry churn: 2*(-0.0025) = -0.005
    #   total churn: -0.02375
    (
        "S389",
        _ctx(
            entries=(_entry(slot_id=10), _entry(slot_id=11)),
            closes=(
                _close(slot_id=1, semantic_match=True, hold_bars=10),
                _close(slot_id=2, was_auto_exit=True, exit_reason="auto_target",
                       semantic_mismatch=True, hold_bars=1),
                _close(slot_id=3, was_auto_exit=True, exit_reason="auto_stop",
                       semantic_match=True, hold_bars=20),
                _close(slot_id=4, hold_bars=3),
                _close(slot_id=5, was_auto_exit=True, exit_reason="auto_target",
                       semantic_match=True, hold_bars=50),
            ),
        ),
        {"close_quality_term": -0.003, "churn_penalty": -0.02375},
    ),
    # S390: manual close + semantic match + non-quick + entry
    #   quality: +0.01
    #   churn: -0.0025 (close) + -0.0025 (entry) = -0.005
    (
        "S390",
        _ctx(
            entries=(_entry(),),
            closes=(_close(semantic_match=True, hold_bars=10),),
        ),
        {"close_quality_term": 0.01, "churn_penalty": -0.005},
    ),
    # S391: auto stop + mismatch + quick + 3 entries
    #   quality: -0.015 - 0.01 = -0.025
    #   churn: (-0.00125 - 0.005) + 3*(-0.0025) = -0.00625 - 0.0075 = -0.01375
    (
        "S391",
        _ctx(
            entries=tuple(_entry(slot_id=i) for i in range(1, 4)),
            closes=(_close(slot_id=4, was_auto_exit=True, exit_reason="auto_stop",
                           semantic_mismatch=True, hold_bars=0),),
        ),
        {"close_quality_term": -0.025, "churn_penalty": -0.01375},
    ),
    # S392: 2 manual match closes + 1 entry
    #   quality: 2*(+0.01) = +0.02
    #   churn: 2*(-0.0025) + 1*(-0.0025) = -0.0075
    (
        "S392",
        _ctx(
            entries=(_entry(),),
            closes=(
                _close(semantic_match=True),
                _close(slot_id=2, semantic_match=True),
            ),
        ),
        {"close_quality_term": 0.02, "churn_penalty": -0.0075},
    ),
    # S393: 3 auto target + quick + match + 1 entry
    #   close quality each: -0.004 + 0.01 = +0.006, total 3*(+0.006) = +0.018
    #   close churn each: -0.00125 - 0.005 = -0.00625, total 3*(-0.00625) = -0.01875
    #   entry churn: -0.0025
    #   total churn: -0.02125
    (
        "S393",
        _ctx(
            entries=(_entry(),),
            closes=tuple(
                _close(slot_id=i, was_auto_exit=True, exit_reason="auto_target",
                       semantic_match=True, hold_bars=2)
                for i in range(2, 5)
            ),
        ),
        {"close_quality_term": 0.018, "churn_penalty": -0.02125},
    ),
    # S394: 1 auto stop mismatch non-quick + 1 manual match non-quick
    #   stop quality: -0.015 - 0.01 = -0.025
    #   manual quality: +0.01
    #   total quality: -0.015
    #   churn: -0.00125 + -0.0025 = -0.00375
    (
        "S394",
        _ctx(closes=(
            _close(was_auto_exit=True, exit_reason="auto_stop",
                   semantic_mismatch=True, hold_bars=50),
            _close(slot_id=2, semantic_match=True, hold_bars=50),
        )),
        {"close_quality_term": -0.015, "churn_penalty": -0.00375},
    ),
    # S395: no closes, 1 entry -> close_quality=0.0, churn=-0.0025
    (
        "S395",
        _ctx(entries=(_entry(),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S396: 1 close no entry, neutral -> close_quality=0.0, churn=-0.0025
    (
        "S396",
        _ctx(closes=(_close(),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # S397: all penalty flags on one close: auto stop + mismatch + both semantic + quick
    #   quality: -0.015 + 0.01 - 0.01 = -0.015
    #   churn: -0.00125 - 0.005 = -0.00625
    (
        "S397",
        _ctx(closes=(_close(
            was_auto_exit=True, exit_reason="auto_stop",
            semantic_match=True, semantic_mismatch=True, hold_bars=0,
        ),)),
        {"close_quality_term": -0.015, "churn_penalty": -0.00625},
    ),
    # S398: 4 closes (2 auto stop mismatch quick + 2 manual match non-quick) + 3 entries
    #   auto stop each: quality -0.015-0.01=-0.025, churn -0.00125-0.005=-0.00625
    #   manual each: quality +0.01, churn -0.0025
    #   close quality: 2*(-0.025) + 2*(+0.01) = -0.05 + 0.02 = -0.03
    #   close churn: 2*(-0.00625) + 2*(-0.0025) = -0.0125 + -0.005 = -0.0175
    #   entry churn: 3*(-0.0025) = -0.0075
    #   total churn: -0.025
    (
        "S398",
        _ctx(
            entries=tuple(_entry(slot_id=i) for i in range(1, 4)),
            closes=(
                _close(slot_id=4, was_auto_exit=True, exit_reason="auto_stop",
                       semantic_mismatch=True, hold_bars=1),
                _close(slot_id=5, was_auto_exit=True, exit_reason="auto_stop",
                       semantic_mismatch=True, hold_bars=2),
                _close(slot_id=6, semantic_match=True, hold_bars=10),
                _close(slot_id=7, semantic_match=True, hold_bars=20),
            ),
        ),
        {"close_quality_term": -0.03, "churn_penalty": -0.025},
    ),
    # S399: stress: 5 closes + 2 entries mixed types
    #   close 1: manual, match, quick (hb=0): quality +0.01, churn -0.0025-0.005=-0.0075
    #   close 2: manual, mismatch, non-quick (hb=50): quality -0.01, churn -0.0025
    #   close 3: auto target, neutral, quick (hb=4): quality -0.004, churn -0.00125-0.005=-0.00625
    #   close 4: auto stop, match, non-quick (hb=5): quality -0.015+0.01=-0.005, churn -0.00125
    #   close 5: auto unknown, mismatch, quick (hb=1): quality -0.01, churn -0.00125-0.005=-0.00625
    #   close quality: 0.01 - 0.01 - 0.004 - 0.005 - 0.01 = -0.019
    #   close churn: -0.0075 - 0.0025 - 0.00625 - 0.00125 - 0.00625 = -0.02375
    #   entry churn: 2*(-0.0025) = -0.005
    #   total churn: -0.02875
    (
        "S399",
        _ctx(
            entries=(_entry(slot_id=10), _entry(slot_id=11)),
            closes=(
                _close(slot_id=1, semantic_match=True, hold_bars=0),
                _close(slot_id=2, semantic_mismatch=True, hold_bars=50),
                _close(slot_id=3, was_auto_exit=True, exit_reason="auto_target", hold_bars=4),
                _close(slot_id=4, was_auto_exit=True, exit_reason="auto_stop",
                       semantic_match=True, hold_bars=5),
                _close(slot_id=5, was_auto_exit=True, exit_reason="auto_unknown",
                       semantic_mismatch=True, hold_bars=1),
            ),
        ),
        {"close_quality_term": -0.019, "churn_penalty": -0.02875},
    ),
    # S400: fully neutral: 1 close (neutral, non-quick, manual) + 0 entries
    #   quality: 0.0
    #   churn: -0.0025
    (
        "S400",
        _ctx(closes=(_close(hold_bars=50),)),
        {"close_quality_term": 0.0, "churn_penalty": -0.0025},
    ),
    # ---- Section 3 ----
    # ========================================================================
    # S401-S440: Reentry quality - positive quality_score
    # ========================================================================

    # --- S401: quality_score=0.0 (takes >= 0 branch), semantic_match=True ---
    # quality: clip(0.0 * 0.008, 0.03) = 0.0
    # semantic: +0.01
    # reentry = 0.01, churn = -0.0025
    # total = 0.01 - 0.0025 = 0.0075
    ("S401", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True),)),
     {"reentry_quality_term": 0.01, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0075}),

    # --- S402: quality_score=0.0, semantic_match=False ---
    # quality: 0.0, semantic: -0.005
    # reentry = -0.005, total = -0.005 - 0.0025 = -0.0075
    ("S402", _ctx(entries=(_entry(quality_score=0.0, semantic_match=False),)),
     {"reentry_quality_term": -0.005, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0075}),

    # --- S403: quality_score=0.001 (tiny positive) ---
    # quality: clip(0.001 * 0.008, 0.03) = 0.000008
    # reentry = 0.000008 + 0.01 = 0.010008
    # total = 0.010008 - 0.0025 = 0.007508
    ("S403", _ctx(entries=(_entry(quality_score=0.001, semantic_match=True),)),
     {"reentry_quality_term": 0.010008, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.007508}),

    # --- S404: quality_score=0.0001 (very tiny) ---
    # quality: clip(0.0001 * 0.008, 0.03) = 0.0000008
    # reentry = 0.0000008 + 0.01 = 0.0100008
    # total = 0.0100008 - 0.0025 = 0.0075008
    ("S404", _ctx(entries=(_entry(quality_score=0.0001, semantic_match=True),)),
     {"reentry_quality_term": 0.0100008, "churn_penalty": -0.0025, "total": 0.0075008}),

    # --- S405: quality_score=0.1 ---
    # quality: clip(0.1 * 0.008, 0.03) = 0.0008
    # reentry = 0.0008 + 0.01 = 0.0108
    # total = 0.0108 - 0.0025 = 0.0083
    ("S405", _ctx(entries=(_entry(quality_score=0.1, semantic_match=True),)),
     {"reentry_quality_term": 0.0108, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0083}),

    # --- S406: quality_score=0.25 ---
    # quality: clip(0.25 * 0.008, 0.03) = 0.002
    # reentry = 0.002 + 0.01 = 0.012
    # total = 0.012 - 0.0025 = 0.0095
    ("S406", _ctx(entries=(_entry(quality_score=0.25, semantic_match=True),)),
     {"reentry_quality_term": 0.012, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0095}),

    # --- S407: quality_score=0.5 ---
    # quality: clip(0.5 * 0.008, 0.03) = 0.004
    # reentry = 0.004 + 0.01 = 0.014
    # total = 0.014 - 0.0025 = 0.0115
    ("S407", _ctx(entries=(_entry(quality_score=0.5, semantic_match=True),)),
     {"reentry_quality_term": 0.014, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0115}),

    # --- S408: quality_score=0.5, semantic=False ---
    # quality: 0.004, semantic: -0.005
    # reentry = -0.001, total = -0.001 - 0.0025 = -0.0035
    ("S408", _ctx(entries=(_entry(quality_score=0.5, semantic_match=False),)),
     {"reentry_quality_term": -0.001, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0035}),

    # --- S409: quality_score=0.625 ---
    # quality: clip(0.625 * 0.008, 0.03) = 0.005
    # reentry = 0.005 + 0.01 = 0.015
    # total = 0.015 - 0.0025 = 0.0125
    ("S409", _ctx(entries=(_entry(quality_score=0.625, semantic_match=True),)),
     {"reentry_quality_term": 0.015, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0125}),

    # --- S410: quality_score=0.75 ---
    # quality: clip(0.75 * 0.008, 0.03) = 0.006
    # reentry = 0.006 + 0.01 = 0.016
    # total = 0.016 - 0.0025 = 0.0135
    ("S410", _ctx(entries=(_entry(quality_score=0.75, semantic_match=True),)),
     {"reentry_quality_term": 0.016, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0135}),

    # --- S411: quality_score=1.0 ---
    # quality: clip(1.0 * 0.008, 0.03) = 0.008
    # reentry = 0.008 + 0.01 = 0.018
    # total = 0.018 - 0.0025 = 0.0155
    ("S411", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True),)),
     {"reentry_quality_term": 0.018, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0155}),

    # --- S412: quality_score=1.0, semantic=False ---
    # quality: 0.008, semantic: -0.005
    # reentry = 0.003, total = 0.003 - 0.0025 = 0.0005
    ("S412", _ctx(entries=(_entry(quality_score=1.0, semantic_match=False),)),
     {"reentry_quality_term": 0.003, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0005}),

    # --- S413: quality_score=1.25 ---
    # quality: clip(1.25 * 0.008, 0.03) = 0.01
    # reentry = 0.01 + 0.01 = 0.02
    # total = 0.02 - 0.0025 = 0.0175
    ("S413", _ctx(entries=(_entry(quality_score=1.25, semantic_match=True),)),
     {"reentry_quality_term": 0.02, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0175}),

    # --- S414: quality_score=1.5 ---
    # quality: clip(1.5 * 0.008, 0.03) = 0.012
    # reentry = 0.012 + 0.01 = 0.022
    # total = 0.022 - 0.0025 = 0.0195
    ("S414", _ctx(entries=(_entry(quality_score=1.5, semantic_match=True),)),
     {"reentry_quality_term": 0.022, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0195}),

    # --- S415: quality_score=2.0 ---
    # quality: clip(2.0 * 0.008, 0.03) = 0.016
    # reentry = 0.016 + 0.01 = 0.026
    # total = 0.026 - 0.0025 = 0.0235
    ("S415", _ctx(entries=(_entry(quality_score=2.0, semantic_match=True),)),
     {"reentry_quality_term": 0.026, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0235}),

    # --- S416: quality_score=2.5 ---
    # quality: clip(2.5 * 0.008, 0.03) = 0.020
    # reentry = 0.020 + 0.01 = 0.030
    # total = 0.030 - 0.0025 = 0.0275
    ("S416", _ctx(entries=(_entry(quality_score=2.5, semantic_match=True),)),
     {"reentry_quality_term": 0.030, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0275}),

    # --- S417: quality_score=3.0 ---
    # quality: clip(3.0 * 0.008, 0.03) = 0.024
    # reentry = 0.024 + 0.01 = 0.034
    # total = 0.034 - 0.0025 = 0.0315
    ("S417", _ctx(entries=(_entry(quality_score=3.0, semantic_match=True),)),
     {"reentry_quality_term": 0.034, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0315}),

    # --- S418: quality_score=3.5 ---
    # quality: clip(3.5 * 0.008, 0.03) = clip(0.028, 0.03) = 0.028
    # reentry = 0.028 + 0.01 = 0.038
    # total = 0.038 - 0.0025 = 0.0355
    ("S418", _ctx(entries=(_entry(quality_score=3.5, semantic_match=True),)),
     {"reentry_quality_term": 0.038, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0355}),

    # --- S419: quality_score=3.74 (just below clip: 3.74*0.008=0.02992) ---
    # quality: clip(0.02992, 0.03) = 0.02992
    # reentry = 0.02992 + 0.01 = 0.03992
    # total = 0.03992 - 0.0025 = 0.03742
    ("S419", _ctx(entries=(_entry(quality_score=3.74, semantic_match=True),)),
     {"reentry_quality_term": 0.03992, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.03742}),

    # --- S420: quality_score=3.75 (exactly at clip: 3.75*0.008=0.030) ---
    # quality: clip(0.030, 0.03) = 0.030
    # reentry = 0.030 + 0.01 = 0.040
    # total = 0.040 - 0.0025 = 0.0375
    ("S420", _ctx(entries=(_entry(quality_score=3.75, semantic_match=True),)),
     {"reentry_quality_term": 0.040, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0375}),

    # --- S421: quality_score=3.76 (just above clip: 3.76*0.008=0.03008 > 0.03) ---
    # quality: clip(0.03008, 0.03) = 0.03
    # reentry = 0.03 + 0.01 = 0.04
    # total = 0.04 - 0.0025 = 0.0375
    ("S421", _ctx(entries=(_entry(quality_score=3.76, semantic_match=True),)),
     {"reentry_quality_term": 0.04, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0375}),

    # --- S422: quality_score=4.0 (above clip: 4.0*0.008=0.032 > 0.03) ---
    # quality: clip(0.032, 0.03) = 0.03
    # reentry = 0.03 + 0.01 = 0.04
    # total = 0.04 - 0.0025 = 0.0375
    ("S422", _ctx(entries=(_entry(quality_score=4.0, semantic_match=True),)),
     {"reentry_quality_term": 0.04, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0375}),

    # --- S423: quality_score=4.0, semantic=False ---
    # quality: 0.03, semantic: -0.005
    # reentry = 0.025, total = 0.025 - 0.0025 = 0.0225
    ("S423", _ctx(entries=(_entry(quality_score=4.0, semantic_match=False),)),
     {"reentry_quality_term": 0.025, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0225}),

    # --- S424: quality_score=10.0 (far above clip) ---
    # quality: clip(0.08, 0.03) = 0.03
    # reentry = 0.03 + 0.01 = 0.04
    # total = 0.04 - 0.0025 = 0.0375
    ("S424", _ctx(entries=(_entry(quality_score=10.0, semantic_match=True),)),
     {"reentry_quality_term": 0.04, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0375}),

    # --- S425: quality_score=100.0 (extreme above clip) ---
    # quality: clip(0.8, 0.03) = 0.03
    # reentry = 0.04, total = 0.0375
    ("S425", _ctx(entries=(_entry(quality_score=100.0, semantic_match=True),)),
     {"reentry_quality_term": 0.04, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0375}),

    # --- S426: quality_score=1000.0 (extreme) ---
    # quality: clip(8.0, 0.03) = 0.03
    # reentry = 0.04, total = 0.0375
    ("S426", _ctx(entries=(_entry(quality_score=1000.0, semantic_match=True),)),
     {"reentry_quality_term": 0.04, "churn_penalty": -0.0025, "total": 0.0375}),

    # --- S427: Two entries, each quality=2.0, semantic=True (cumulative) ---
    # Each: 0.016 + 0.01 = 0.026
    # reentry = 0.052, churn = -0.005
    # total = 0.052 - 0.005 = 0.047
    ("S427", _ctx(entries=(
        _entry(quality_score=2.0, semantic_match=True),
        _entry(quality_score=2.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.052, "hedge_quality_term": 0.0, "churn_penalty": -0.005,
      "total": 0.047}),

    # --- S428: Two entries, each quality=4.0 (both clipped), semantic=True ---
    # Each: 0.03 + 0.01 = 0.04
    # reentry = 0.08, churn = -0.005
    # total = 0.08 - 0.005 = 0.075
    ("S428", _ctx(entries=(
        _entry(quality_score=4.0, semantic_match=True),
        _entry(quality_score=4.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.08, "hedge_quality_term": 0.0, "churn_penalty": -0.005,
      "total": 0.075}),

    # --- S429: Three entries, quality=1.0 each, semantic=True ---
    # Each: 0.008 + 0.01 = 0.018
    # reentry = 0.054, churn = -0.0075
    # total = 0.054 - 0.0075 = 0.0465
    ("S429", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=1.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.054, "hedge_quality_term": 0.0, "churn_penalty": -0.0075,
      "total": 0.0465}),

    # --- S430: Five entries quality=0.5, semantic=True ---
    # Each: 0.004 + 0.01 = 0.014
    # reentry = 0.07, churn = -0.0125
    # total = 0.07 - 0.0125 = 0.0575
    ("S430", _ctx(entries=tuple(
        _entry(quality_score=0.5, semantic_match=True) for _ in range(5)
    )),
     {"reentry_quality_term": 0.07, "hedge_quality_term": 0.0, "churn_penalty": -0.0125,
      "total": 0.0575}),

    # --- S431: Two entries quality=2.0, semantic=False ---
    # Each: 0.016 - 0.005 = 0.011
    # reentry = 0.022, churn = -0.005
    # total = 0.022 - 0.005 = 0.017
    ("S431", _ctx(entries=(
        _entry(quality_score=2.0, semantic_match=False),
        _entry(quality_score=2.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.022, "hedge_quality_term": 0.0, "churn_penalty": -0.005,
      "total": 0.017}),

    # --- S432: Two entries with different qualities: 1.0 and 3.0 ---
    # E1: 0.008 + 0.01 = 0.018; E2: 0.024 + 0.01 = 0.034
    # reentry = 0.052, churn = -0.005
    # total = 0.052 - 0.005 = 0.047
    ("S432", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=3.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.052, "churn_penalty": -0.005, "total": 0.047}),

    # --- S433: quality_score=0.625, semantic=False (quality exactly cancels semantic penalty) ---
    # quality: 0.005, semantic: -0.005
    # reentry = 0.0, total = 0.0 - 0.0025 = -0.0025
    ("S433", _ctx(entries=(_entry(quality_score=0.625, semantic_match=False),)),
     {"reentry_quality_term": 0.0, "churn_penalty": -0.0025, "total": -0.0025}),

    # --- S434: quality_score=0.75, semantic=False (quality just above semantic penalty) ---
    # quality: 0.006, semantic: -0.005
    # reentry = 0.001, total = 0.001 - 0.0025 = -0.0015
    ("S434", _ctx(entries=(_entry(quality_score=0.75, semantic_match=False),)),
     {"reentry_quality_term": 0.001, "churn_penalty": -0.0025, "total": -0.0015}),

    # --- S435: quality_score=1.875 ---
    # quality: clip(1.875 * 0.008, 0.03) = 0.015
    # reentry = 0.015 + 0.01 = 0.025
    # total = 0.025 - 0.0025 = 0.0225
    ("S435", _ctx(entries=(_entry(quality_score=1.875, semantic_match=True),)),
     {"reentry_quality_term": 0.025, "churn_penalty": -0.0025, "total": 0.0225}),

    # --- S436: quality_score=2.75 ---
    # quality: clip(2.75 * 0.008, 0.03) = 0.022
    # reentry = 0.022 + 0.01 = 0.032
    # total = 0.032 - 0.0025 = 0.0295
    ("S436", _ctx(entries=(_entry(quality_score=2.75, semantic_match=True),)),
     {"reentry_quality_term": 0.032, "churn_penalty": -0.0025, "total": 0.0295}),

    # --- S437: quality_score=3.125 ---
    # quality: clip(3.125 * 0.008, 0.03) = 0.025
    # reentry = 0.025 + 0.01 = 0.035
    # total = 0.035 - 0.0025 = 0.0325
    ("S437", _ctx(entries=(_entry(quality_score=3.125, semantic_match=True),)),
     {"reentry_quality_term": 0.035, "churn_penalty": -0.0025, "total": 0.0325}),

    # --- S438: Three entries quality=4.0 (all clipped), semantic=True ---
    # Each: 0.03 + 0.01 = 0.04
    # reentry = 0.12, churn = -0.0075
    # total = 0.12 - 0.0075 = 0.1125
    ("S438", _ctx(entries=(
        _entry(quality_score=4.0, semantic_match=True),
        _entry(quality_score=4.0, semantic_match=True),
        _entry(quality_score=4.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.12, "hedge_quality_term": 0.0, "churn_penalty": -0.0075,
      "total": 0.1125}),

    # --- S439: Three entries quality=0.5: one sem=True, two sem=False ---
    # E1: 0.004 + 0.01 = 0.014; E2: 0.004 - 0.005 = -0.001; E3: same as E2
    # reentry = 0.014 + (-0.001) + (-0.001) = 0.012
    # churn = -0.0075, total = 0.012 - 0.0075 = 0.0045
    ("S439", _ctx(entries=(
        _entry(quality_score=0.5, semantic_match=True),
        _entry(quality_score=0.5, semantic_match=False),
        _entry(quality_score=0.5, semantic_match=False),
    )),
     {"reentry_quality_term": 0.012, "churn_penalty": -0.0075, "total": 0.0045}),

    # --- S440: quality_score=50.0 (extreme clipping) ---
    # quality: clip(0.4, 0.03) = 0.03
    # reentry = 0.04, total = 0.0375
    ("S440", _ctx(entries=(_entry(quality_score=50.0, semantic_match=True),)),
     {"reentry_quality_term": 0.04, "churn_penalty": -0.0025, "total": 0.0375}),

    # ========================================================================
    # S441-S480: Reentry quality - negative quality_score
    # ========================================================================

    # --- S441: quality_score=-0.001 (tiny negative) ---
    # quality: -(clip(0.001 * 0.0004, 0.08)) = -0.0000004
    # reentry = -0.0000004 + 0.01 = 0.0099996
    # total = 0.0099996 - 0.0025 = 0.0074996
    ("S441", _ctx(entries=(_entry(quality_score=-0.001, semantic_match=True),)),
     {"reentry_quality_term": 0.0099996, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0074996}),

    # --- S442: quality_score=-0.01 ---
    # quality: -(clip(0.01 * 0.0004, 0.08)) = -0.000004
    # reentry = -0.000004 + 0.01 = 0.009996
    # total = 0.009996 - 0.0025 = 0.007496
    ("S442", _ctx(entries=(_entry(quality_score=-0.01, semantic_match=True),)),
     {"reentry_quality_term": 0.009996, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.007496}),

    # --- S443: quality_score=-0.1 ---
    # quality: -(clip(0.1 * 0.0004, 0.08)) = -0.00004
    # reentry = -0.00004 + 0.01 = 0.00996
    # total = 0.00996 - 0.0025 = 0.00746
    ("S443", _ctx(entries=(_entry(quality_score=-0.1, semantic_match=True),)),
     {"reentry_quality_term": 0.00996, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.00746}),

    # --- S444: quality_score=-0.5 ---
    # quality: -(clip(0.5 * 0.0004, 0.08)) = -0.0002
    # reentry = -0.0002 + 0.01 = 0.0098
    # total = 0.0098 - 0.0025 = 0.0073
    ("S444", _ctx(entries=(_entry(quality_score=-0.5, semantic_match=True),)),
     {"reentry_quality_term": 0.0098, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0073}),

    # --- S445: quality_score=-0.5, semantic=False ---
    # quality: -0.0002, semantic: -0.005
    # reentry = -0.0052, total = -0.0052 - 0.0025 = -0.0077
    ("S445", _ctx(entries=(_entry(quality_score=-0.5, semantic_match=False),)),
     {"reentry_quality_term": -0.0052, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0077}),

    # --- S446: quality_score=-1.0 ---
    # quality: -(clip(1.0 * 0.0004, 0.08)) = -0.0004
    # reentry = -0.0004 + 0.01 = 0.0096
    # total = 0.0096 - 0.0025 = 0.0071
    ("S446", _ctx(entries=(_entry(quality_score=-1.0, semantic_match=True),)),
     {"reentry_quality_term": 0.0096, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0071}),

    # --- S447: quality_score=-1.0, semantic=False ---
    # quality: -0.0004, semantic: -0.005
    # reentry = -0.0054, total = -0.0054 - 0.0025 = -0.0079
    ("S447", _ctx(entries=(_entry(quality_score=-1.0, semantic_match=False),)),
     {"reentry_quality_term": -0.0054, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0079}),

    # --- S448: quality_score=-5.0 ---
    # quality: -(clip(5.0 * 0.0004, 0.08)) = -0.002
    # reentry = -0.002 + 0.01 = 0.008
    # total = 0.008 - 0.0025 = 0.0055
    ("S448", _ctx(entries=(_entry(quality_score=-5.0, semantic_match=True),)),
     {"reentry_quality_term": 0.008, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0055}),

    # --- S449: quality_score=-10.0 ---
    # quality: -(clip(10.0 * 0.0004, 0.08)) = -0.004
    # reentry = -0.004 + 0.01 = 0.006
    # total = 0.006 - 0.0025 = 0.0035
    ("S449", _ctx(entries=(_entry(quality_score=-10.0, semantic_match=True),)),
     {"reentry_quality_term": 0.006, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0035}),

    # --- S450: quality_score=-10.0, semantic=False ---
    # quality: -0.004, semantic: -0.005
    # reentry = -0.009, total = -0.009 - 0.0025 = -0.0115
    ("S450", _ctx(entries=(_entry(quality_score=-10.0, semantic_match=False),)),
     {"reentry_quality_term": -0.009, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0115}),

    # --- S451: quality_score=-25.0 (penalty equals semantic bonus) ---
    # quality: -(clip(25.0 * 0.0004, 0.08)) = -0.01
    # reentry = -0.01 + 0.01 = 0.0
    # total = 0.0 - 0.0025 = -0.0025
    ("S451", _ctx(entries=(_entry(quality_score=-25.0, semantic_match=True),)),
     {"reentry_quality_term": 0.0, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0025}),

    # --- S452: quality_score=-50.0 ---
    # quality: -(clip(50.0 * 0.0004, 0.08)) = -0.02
    # reentry = -0.02 + 0.01 = -0.01
    # total = -0.01 - 0.0025 = -0.0125
    ("S452", _ctx(entries=(_entry(quality_score=-50.0, semantic_match=True),)),
     {"reentry_quality_term": -0.01, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0125}),

    # --- S453: quality_score=-100.0 ---
    # quality: -(clip(100.0 * 0.0004, 0.08)) = -0.04
    # reentry = -0.04 + 0.01 = -0.03
    # total = -0.03 - 0.0025 = -0.0325
    ("S453", _ctx(entries=(_entry(quality_score=-100.0, semantic_match=True),)),
     {"reentry_quality_term": -0.03, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0325}),

    # --- S454: quality_score=-100.0, semantic=False ---
    # quality: -0.04, semantic: -0.005
    # reentry = -0.045, total = -0.045 - 0.0025 = -0.0475
    ("S454", _ctx(entries=(_entry(quality_score=-100.0, semantic_match=False),)),
     {"reentry_quality_term": -0.045, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0475}),

    # --- S455: quality_score=-150.0 ---
    # quality: -(clip(150.0 * 0.0004, 0.08)) = -(clip(0.06, 0.08)) = -0.06
    # reentry = -0.06 + 0.01 = -0.05
    # total = -0.05 - 0.0025 = -0.0525
    ("S455", _ctx(entries=(_entry(quality_score=-150.0, semantic_match=True),)),
     {"reentry_quality_term": -0.05, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0525}),

    # --- S456: quality_score=-199.0 (just below clip boundary: 199*0.0004=0.0796) ---
    # quality: -(clip(0.0796, 0.08)) = -0.0796
    # reentry = -0.0796 + 0.01 = -0.0696
    # total = -0.0696 - 0.0025 = -0.0721
    ("S456", _ctx(entries=(_entry(quality_score=-199.0, semantic_match=True),)),
     {"reentry_quality_term": -0.0696, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0721}),

    # --- S457: quality_score=-200.0 (exactly at clip: 200*0.0004=0.08) ---
    # quality: -(clip(0.08, 0.08)) = -0.08
    # reentry = -0.08 + 0.01 = -0.07
    # total = -0.07 - 0.0025 = -0.0725
    ("S457", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=True),)),
     {"reentry_quality_term": -0.07, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0725}),

    # --- S458: quality_score=-200.0, semantic=False ---
    # quality: -0.08, semantic: -0.005
    # reentry = -0.085, total = -0.085 - 0.0025 = -0.0875
    ("S458", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=False),)),
     {"reentry_quality_term": -0.085, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0875}),

    # --- S459: quality_score=-201.0 (just above clip) ---
    # quality: -(clip(201.0 * 0.0004, 0.08)) = -(clip(0.0804, 0.08)) = -0.08
    # reentry = -0.08 + 0.01 = -0.07
    # total = -0.07 - 0.0025 = -0.0725
    ("S459", _ctx(entries=(_entry(quality_score=-201.0, semantic_match=True),)),
     {"reentry_quality_term": -0.07, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0725}),

    # --- S460: quality_score=-500.0 (well above clip) ---
    # quality: -(clip(0.2, 0.08)) = -0.08
    # reentry = -0.07, total = -0.0725
    ("S460", _ctx(entries=(_entry(quality_score=-500.0, semantic_match=True),)),
     {"reentry_quality_term": -0.07, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0725}),

    # --- S461: quality_score=-1000.0 (extreme above clip) ---
    # quality: -(clip(0.4, 0.08)) = -0.08
    # reentry = -0.07, total = -0.0725
    ("S461", _ctx(entries=(_entry(quality_score=-1000.0, semantic_match=True),)),
     {"reentry_quality_term": -0.07, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0725}),

    # --- S462: quality_score=-1000.0, semantic=False ---
    # quality: -0.08, semantic: -0.005
    # reentry = -0.085, total = -0.085 - 0.0025 = -0.0875
    ("S462", _ctx(entries=(_entry(quality_score=-1000.0, semantic_match=False),)),
     {"reentry_quality_term": -0.085, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0875}),

    # --- S463: Asymmetry: +1.0 and -1.0 entries together ---
    # E1 q=+1.0 sem=T: 0.008 + 0.01 = 0.018
    # E2 q=-1.0 sem=T: -0.0004 + 0.01 = 0.0096
    # reentry = 0.0276, churn = -0.005
    # total = 0.0276 - 0.005 = 0.0226
    ("S463", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=-1.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.0276, "churn_penalty": -0.005, "total": 0.0226}),

    # --- S464: Two negative entries, quality=-10.0 each ---
    # Each: -0.004 + 0.01 = 0.006
    # reentry = 0.012, churn = -0.005
    # total = 0.012 - 0.005 = 0.007
    ("S464", _ctx(entries=(
        _entry(quality_score=-10.0, semantic_match=True),
        _entry(quality_score=-10.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.012, "churn_penalty": -0.005, "total": 0.007}),

    # --- S465: Two negative entries, quality=-100.0 each ---
    # Each: -0.04 + 0.01 = -0.03
    # reentry = -0.06, churn = -0.005
    # total = -0.06 - 0.005 = -0.065
    ("S465", _ctx(entries=(
        _entry(quality_score=-100.0, semantic_match=True),
        _entry(quality_score=-100.0, semantic_match=True),
    )),
     {"reentry_quality_term": -0.06, "churn_penalty": -0.005, "total": -0.065}),

    # --- S466: Three negative entries, quality=-200.0 each (all clipped) ---
    # Each: -0.08 + 0.01 = -0.07
    # reentry = -0.21, churn = -0.0075
    # total = -0.21 - 0.0075 = -0.2175
    ("S466", _ctx(entries=(
        _entry(quality_score=-200.0, semantic_match=True),
        _entry(quality_score=-200.0, semantic_match=True),
        _entry(quality_score=-200.0, semantic_match=True),
    )),
     {"reentry_quality_term": -0.21, "churn_penalty": -0.0075, "total": -0.2175}),

    # --- S467: Mix pos and neg: E1=+4.0, E2=-200.0, both sem=True ---
    # E1: 0.03 + 0.01 = 0.04; E2: -0.08 + 0.01 = -0.07
    # reentry = -0.03, churn = -0.005
    # total = -0.03 - 0.005 = -0.035
    ("S467", _ctx(entries=(
        _entry(quality_score=4.0, semantic_match=True),
        _entry(quality_score=-200.0, semantic_match=True),
    )),
     {"reentry_quality_term": -0.03, "churn_penalty": -0.005, "total": -0.035}),

    # --- S468: Mix: E1=+1.0 sem=F, E2=-10.0 sem=F ---
    # E1: 0.008 - 0.005 = 0.003; E2: -0.004 - 0.005 = -0.009
    # reentry = -0.006, churn = -0.005
    # total = -0.006 - 0.005 = -0.011
    ("S468", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=False),
        _entry(quality_score=-10.0, semantic_match=False),
    )),
     {"reentry_quality_term": -0.006, "churn_penalty": -0.005, "total": -0.011}),

    # --- S469: quality_score=-30.0 ---
    # quality: -(clip(30.0 * 0.0004, 0.08)) = -0.012
    # reentry = -0.012 + 0.01 = -0.002
    # total = -0.002 - 0.0025 = -0.0045
    ("S469", _ctx(entries=(_entry(quality_score=-30.0, semantic_match=True),)),
     {"reentry_quality_term": -0.002, "churn_penalty": -0.0025, "total": -0.0045}),

    # --- S470: quality_score=-75.0 ---
    # quality: -(clip(75.0 * 0.0004, 0.08)) = -0.03
    # reentry = -0.03 + 0.01 = -0.02
    # total = -0.02 - 0.0025 = -0.0225
    ("S470", _ctx(entries=(_entry(quality_score=-75.0, semantic_match=True),)),
     {"reentry_quality_term": -0.02, "churn_penalty": -0.0025, "total": -0.0225}),

    # --- S471: Mix: E1=+3.0, E2=-100.0, E3=+0.5, all sem=True ---
    # E1: 0.024 + 0.01 = 0.034; E2: -0.04 + 0.01 = -0.03; E3: 0.004 + 0.01 = 0.014
    # reentry = 0.034 - 0.03 + 0.014 = 0.018, churn = -0.0075
    # total = 0.018 - 0.0075 = 0.0105
    ("S471", _ctx(entries=(
        _entry(quality_score=3.0, semantic_match=True),
        _entry(quality_score=-100.0, semantic_match=True),
        _entry(quality_score=0.5, semantic_match=True),
    )),
     {"reentry_quality_term": 0.018, "churn_penalty": -0.0075, "total": 0.0105}),

    # --- S472: Mix pos and neg, mix semantic ---
    # E1: q=+2.0, sem=T -> 0.016 + 0.01 = 0.026
    # E2: q=-50.0, sem=F -> -0.02 - 0.005 = -0.025
    # reentry = 0.001, churn = -0.005
    # total = 0.001 - 0.005 = -0.004
    ("S472", _ctx(entries=(
        _entry(quality_score=2.0, semantic_match=True),
        _entry(quality_score=-50.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.001, "churn_penalty": -0.005, "total": -0.004}),

    # --- S473: Five negative entries quality=-50.0 each, semantic=True ---
    # Each: -0.02 + 0.01 = -0.01
    # reentry = -0.05, churn = -0.0125
    # total = -0.05 - 0.0125 = -0.0625
    ("S473", _ctx(entries=tuple(
        _entry(quality_score=-50.0, semantic_match=True) for _ in range(5)
    )),
     {"reentry_quality_term": -0.05, "churn_penalty": -0.0125, "total": -0.0625}),

    # --- S474: Two negative entries, quality=-200.0, sem=False ---
    # Each: -0.08 - 0.005 = -0.085
    # reentry = -0.17, churn = -0.005
    # total = -0.17 - 0.005 = -0.175
    ("S474", _ctx(entries=(
        _entry(quality_score=-200.0, semantic_match=False),
        _entry(quality_score=-200.0, semantic_match=False),
    )),
     {"reentry_quality_term": -0.17, "churn_penalty": -0.005, "total": -0.175}),

    # --- S475: quality_score=-12.5 ---
    # quality: -(clip(12.5 * 0.0004, 0.08)) = -0.005
    # reentry = -0.005 + 0.01 = 0.005
    # total = 0.005 - 0.0025 = 0.0025
    ("S475", _ctx(entries=(_entry(quality_score=-12.5, semantic_match=True),)),
     {"reentry_quality_term": 0.005, "churn_penalty": -0.0025, "total": 0.0025}),

    # --- S476: quality_score=-62.5 ---
    # quality: -(clip(62.5 * 0.0004, 0.08)) = -0.025
    # reentry = -0.025 + 0.01 = -0.015
    # total = -0.015 - 0.0025 = -0.0175
    ("S476", _ctx(entries=(_entry(quality_score=-62.5, semantic_match=True),)),
     {"reentry_quality_term": -0.015, "churn_penalty": -0.0025, "total": -0.0175}),

    # --- S477: quality_score=-175.0 ---
    # quality: -(clip(175.0 * 0.0004, 0.08)) = -0.07
    # reentry = -0.07 + 0.01 = -0.06
    # total = -0.06 - 0.0025 = -0.0625
    ("S477", _ctx(entries=(_entry(quality_score=-175.0, semantic_match=True),)),
     {"reentry_quality_term": -0.06, "churn_penalty": -0.0025, "total": -0.0625}),

    # --- S478: quality_score=-0.0001 (very tiny negative) ---
    # quality: -(clip(0.0001 * 0.0004, 0.08)) = -0.00000004
    # reentry = 0.00999996
    # total = 0.00999996 - 0.0025 = 0.00749996
    ("S478", _ctx(entries=(_entry(quality_score=-0.0001, semantic_match=True),)),
     {"reentry_quality_term": 0.00999996, "churn_penalty": -0.0025, "total": 0.00749996}),

    # --- S479: Mix: E1=+1.0, E2=-1.0, E3=+1.0, all sem=True ---
    # E1: 0.018; E2: 0.0096; E3: 0.018
    # reentry = 0.0456, churn = -0.0075
    # total = 0.0456 - 0.0075 = 0.0381
    ("S479", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=-1.0, semantic_match=True),
        _entry(quality_score=1.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.0456, "churn_penalty": -0.0075, "total": 0.0381}),

    # --- S480: quality_score=-300.0 (extreme clipped) ---
    # quality: -(clip(0.12, 0.08)) = -0.08
    # reentry = -0.07, total = -0.0725
    ("S480", _ctx(entries=(_entry(quality_score=-300.0, semantic_match=True),)),
     {"reentry_quality_term": -0.07, "churn_penalty": -0.0025, "total": -0.0725}),

    # ========================================================================
    # S481-S510: Reentry quality - semantic match/mismatch
    # ========================================================================

    # --- S481: semantic_match=True, quality=0.0 ---
    # reentry = 0.01, total = 0.0075
    ("S481", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True),)),
     {"reentry_quality_term": 0.01, "churn_penalty": -0.0025, "total": 0.0075}),

    # --- S482: semantic_match=False, quality=0.0 ---
    # reentry = -0.005, total = -0.0075
    ("S482", _ctx(entries=(_entry(quality_score=0.0, semantic_match=False),)),
     {"reentry_quality_term": -0.005, "churn_penalty": -0.0025, "total": -0.0075}),

    # --- S483: semantic_match=True + quality=1.0 ---
    # 0.008 + 0.01 = 0.018, total = 0.0155
    ("S483", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True),)),
     {"reentry_quality_term": 0.018, "churn_penalty": -0.0025, "total": 0.0155}),

    # --- S484: semantic_match=False + quality=1.0 ---
    # 0.008 - 0.005 = 0.003, total = 0.0005
    ("S484", _ctx(entries=(_entry(quality_score=1.0, semantic_match=False),)),
     {"reentry_quality_term": 0.003, "churn_penalty": -0.0025, "total": 0.0005}),

    # --- S485: semantic_match=True + quality=-1.0 ---
    # -0.0004 + 0.01 = 0.0096, total = 0.0071
    ("S485", _ctx(entries=(_entry(quality_score=-1.0, semantic_match=True),)),
     {"reentry_quality_term": 0.0096, "churn_penalty": -0.0025, "total": 0.0071}),

    # --- S486: semantic_match=False + quality=-1.0 ---
    # -0.0004 - 0.005 = -0.0054, total = -0.0079
    ("S486", _ctx(entries=(_entry(quality_score=-1.0, semantic_match=False),)),
     {"reentry_quality_term": -0.0054, "churn_penalty": -0.0025, "total": -0.0079}),

    # --- S487: Two entries: both sem=True, quality=0.0 ---
    # reentry = 0.02, churn = -0.005, total = 0.015
    ("S487", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True),
        _entry(quality_score=0.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.02, "churn_penalty": -0.005, "total": 0.015}),

    # --- S488: Two entries: both sem=False, quality=0.0 ---
    # reentry = -0.01, churn = -0.005, total = -0.015
    ("S488", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=False),
        _entry(quality_score=0.0, semantic_match=False),
    )),
     {"reentry_quality_term": -0.01, "churn_penalty": -0.005, "total": -0.015}),

    # --- S489: Two entries: one True, one False, quality=0.0 ---
    # E1: 0.01; E2: -0.005
    # reentry = 0.005, churn = -0.005, total = 0.0
    ("S489", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True),
        _entry(quality_score=0.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.005, "churn_penalty": -0.005, "total": 0.0}),

    # --- S490: Semantic asymmetry: 1 True + 2 False = 0.01 - 0.01 = 0.0 ---
    # Three entries q=0
    # reentry = 0.01 + (-0.005) + (-0.005) = 0.0
    # churn = -0.0075, total = -0.0075
    ("S490", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True),
        _entry(quality_score=0.0, semantic_match=False),
        _entry(quality_score=0.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.0, "churn_penalty": -0.0075, "total": -0.0075}),

    # --- S491: Five entries: 3 True, 2 False, quality=0.0 ---
    # 3*0.01 + 2*(-0.005) = 0.03 - 0.01 = 0.02
    # churn = -0.0125, total = 0.0075
    ("S491", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True),
        _entry(quality_score=0.0, semantic_match=True),
        _entry(quality_score=0.0, semantic_match=True),
        _entry(quality_score=0.0, semantic_match=False),
        _entry(quality_score=0.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.02, "churn_penalty": -0.0125, "total": 0.0075}),

    # --- S492: sem=True + quality=4.0 (clipped) ---
    # 0.03 + 0.01 = 0.04, total = 0.0375
    ("S492", _ctx(entries=(_entry(quality_score=4.0, semantic_match=True),)),
     {"reentry_quality_term": 0.04, "churn_penalty": -0.0025, "total": 0.0375}),

    # --- S493: sem=False + quality=4.0 (clipped) ---
    # 0.03 - 0.005 = 0.025, total = 0.0225
    ("S493", _ctx(entries=(_entry(quality_score=4.0, semantic_match=False),)),
     {"reentry_quality_term": 0.025, "churn_penalty": -0.0025, "total": 0.0225}),

    # --- S494: sem=True + quality=-200.0 (clipped) ---
    # -0.08 + 0.01 = -0.07, total = -0.0725
    ("S494", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=True),)),
     {"reentry_quality_term": -0.07, "churn_penalty": -0.0025, "total": -0.0725}),

    # --- S495: sem=False + quality=-200.0 (clipped) ---
    # -0.08 - 0.005 = -0.085, total = -0.0875
    ("S495", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=False),)),
     {"reentry_quality_term": -0.085, "churn_penalty": -0.0025, "total": -0.0875}),

    # --- S496: Three entries: all True, quality=0.5 ---
    # Each: 0.004 + 0.01 = 0.014
    # reentry = 0.042, churn = -0.0075, total = 0.0345
    ("S496", _ctx(entries=(
        _entry(quality_score=0.5, semantic_match=True),
        _entry(quality_score=0.5, semantic_match=True),
        _entry(quality_score=0.5, semantic_match=True),
    )),
     {"reentry_quality_term": 0.042, "churn_penalty": -0.0075, "total": 0.0345}),

    # --- S497: Three entries: all False, quality=0.5 ---
    # Each: 0.004 - 0.005 = -0.001
    # reentry = -0.003, churn = -0.0075, total = -0.0105
    ("S497", _ctx(entries=(
        _entry(quality_score=0.5, semantic_match=False),
        _entry(quality_score=0.5, semantic_match=False),
        _entry(quality_score=0.5, semantic_match=False),
    )),
     {"reentry_quality_term": -0.003, "churn_penalty": -0.0075, "total": -0.0105}),

    # --- S498: Four entries alternating sem True/False, quality=1.0 ---
    # T: 0.018; F: 0.003; T: 0.018; F: 0.003
    # reentry = 0.042, churn = -0.01, total = 0.032
    ("S498", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=1.0, semantic_match=False),
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=1.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.042, "churn_penalty": -0.01, "total": 0.032}),

    # --- S499: sem_match=True + quality=-25.0 (penalty equals sem bonus) ---
    # reentry = 0.0, total = -0.0025
    ("S499", _ctx(entries=(_entry(quality_score=-25.0, semantic_match=True),)),
     {"reentry_quality_term": 0.0, "churn_penalty": -0.0025, "total": -0.0025}),

    # --- S500: sem_match=False + quality=-25.0 ---
    # -0.01 - 0.005 = -0.015, total = -0.0175
    ("S500", _ctx(entries=(_entry(quality_score=-25.0, semantic_match=False),)),
     {"reentry_quality_term": -0.015, "churn_penalty": -0.0025, "total": -0.0175}),

    # --- S501: Five True entries, quality=0.0 ---
    # reentry = 0.05, churn = -0.0125, total = 0.0375
    ("S501", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True) for _ in range(5)
    )),
     {"reentry_quality_term": 0.05, "churn_penalty": -0.0125, "total": 0.0375}),

    # --- S502: Five False entries, quality=0.0 ---
    # reentry = -0.025, churn = -0.0125, total = -0.0375
    ("S502", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=False) for _ in range(5)
    )),
     {"reentry_quality_term": -0.025, "churn_penalty": -0.0125, "total": -0.0375}),

    # --- S503: Two entries: E1 q=1.0 sem=T, E2 q=-50.0 sem=F ---
    # E1: 0.018; E2: -0.02 - 0.005 = -0.025
    # reentry = -0.007, churn = -0.005, total = -0.012
    ("S503", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True),
        _entry(quality_score=-50.0, semantic_match=False),
    )),
     {"reentry_quality_term": -0.007, "churn_penalty": -0.005, "total": -0.012}),

    # --- S504: Two entries: E1 q=-1.0 sem=T, E2 q=-1.0 sem=F ---
    # E1: 0.0096; E2: -0.0054
    # reentry = 0.0042, churn = -0.005, total = -0.0008
    ("S504", _ctx(entries=(
        _entry(quality_score=-1.0, semantic_match=True),
        _entry(quality_score=-1.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.0042, "churn_penalty": -0.005, "total": -0.0008}),

    # --- S505: Two entries: E1 q=3.0 sem=T, E2 q=-5.0 sem=F ---
    # E1: 0.024 + 0.01 = 0.034; E2: -0.002 - 0.005 = -0.007
    # reentry = 0.027, churn = -0.005, total = 0.022
    ("S505", _ctx(entries=(
        _entry(quality_score=3.0, semantic_match=True),
        _entry(quality_score=-5.0, semantic_match=False),
    )),
     {"reentry_quality_term": 0.027, "churn_penalty": -0.005, "total": 0.022}),

    # --- S506: sem=True + quality=0.5 ---
    # 0.004 + 0.01 = 0.014, total = 0.0115
    ("S506", _ctx(entries=(_entry(quality_score=0.5, semantic_match=True),)),
     {"reentry_quality_term": 0.014, "churn_penalty": -0.0025, "total": 0.0115}),

    # --- S507: sem=False + quality=-100.0 ---
    # -0.04 - 0.005 = -0.045, total = -0.0475
    ("S507", _ctx(entries=(_entry(quality_score=-100.0, semantic_match=False),)),
     {"reentry_quality_term": -0.045, "churn_penalty": -0.0025, "total": -0.0475}),

    # --- S508: sem=True + quality=2.0 ---
    # 0.016 + 0.01 = 0.026, total = 0.0235
    ("S508", _ctx(entries=(_entry(quality_score=2.0, semantic_match=True),)),
     {"reentry_quality_term": 0.026, "churn_penalty": -0.0025, "total": 0.0235}),

    # --- S509: sem=False + quality=2.0 ---
    # 0.016 - 0.005 = 0.011, total = 0.0085
    ("S509", _ctx(entries=(_entry(quality_score=2.0, semantic_match=False),)),
     {"reentry_quality_term": 0.011, "churn_penalty": -0.0025, "total": 0.0085}),

    # --- S510: sem=True + quality=-10.0 ---
    # -0.004 + 0.01 = 0.006, total = 0.0035
    ("S510", _ctx(entries=(_entry(quality_score=-10.0, semantic_match=True),)),
     {"reentry_quality_term": 0.006, "churn_penalty": -0.0025, "total": 0.0035}),

    # ========================================================================
    # S511-S535: Reentry quality - no_edge penalty
    # ========================================================================

    # --- S511: no_edge=True, quality=0.0, sem=True ---
    # 0.0 + 0.01 - 0.025 = -0.015, total = -0.0175
    ("S511", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.015, "churn_penalty": -0.0025, "total": -0.0175}),

    # --- S512: no_edge=True, quality=0.0, sem=False ---
    # 0.0 - 0.005 - 0.025 = -0.030, total = -0.0325
    ("S512", _ctx(entries=(_entry(quality_score=0.0, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.030, "churn_penalty": -0.0025, "total": -0.0325}),

    # --- S513: no_edge=False, quality=0.0, sem=True (baseline comparison) ---
    # 0.0 + 0.01 = 0.01, total = 0.0075
    ("S513", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   semantic_target_is_no_edge=False),)),
     {"reentry_quality_term": 0.01, "churn_penalty": -0.0025, "total": 0.0075}),

    # --- S514: no_edge + quality=1.0 + sem=True ---
    # 0.008 + 0.01 - 0.025 = -0.007, total = -0.0095
    ("S514", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.007, "churn_penalty": -0.0025, "total": -0.0095}),

    # --- S515: no_edge + quality=1.0 + sem=False ---
    # 0.008 - 0.005 - 0.025 = -0.022, total = -0.0245
    ("S515", _ctx(entries=(_entry(quality_score=1.0, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.022, "churn_penalty": -0.0025, "total": -0.0245}),

    # --- S516: no_edge + quality=2.0 + sem=True ---
    # 0.016 + 0.01 - 0.025 = 0.001, total = -0.0015
    ("S516", _ctx(entries=(_entry(quality_score=2.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.001, "churn_penalty": -0.0025, "total": -0.0015}),

    # --- S517: no_edge + quality=4.0 (clipped) + sem=True ---
    # 0.03 + 0.01 - 0.025 = 0.015, total = 0.0125
    ("S517", _ctx(entries=(_entry(quality_score=4.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.015, "churn_penalty": -0.0025, "total": 0.0125}),

    # --- S518: no_edge + quality=4.0 + sem=False ---
    # 0.03 - 0.005 - 0.025 = 0.0, total = -0.0025
    ("S518", _ctx(entries=(_entry(quality_score=4.0, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.0, "churn_penalty": -0.0025, "total": -0.0025}),

    # --- S519: no_edge + quality=-1.0 + sem=True ---
    # -0.0004 + 0.01 - 0.025 = -0.0154, total = -0.0179
    ("S519", _ctx(entries=(_entry(quality_score=-1.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.0154, "churn_penalty": -0.0025, "total": -0.0179}),

    # --- S520: no_edge + quality=-1.0 + sem=False ---
    # -0.0004 - 0.005 - 0.025 = -0.0304, total = -0.0329
    ("S520", _ctx(entries=(_entry(quality_score=-1.0, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.0304, "churn_penalty": -0.0025, "total": -0.0329}),

    # --- S521: no_edge + quality=-200.0 (clipped) + sem=False ---
    # -0.08 - 0.005 - 0.025 = -0.110, total = -0.1125
    ("S521", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.110, "churn_penalty": -0.0025, "total": -0.1125}),

    # --- S522: Two no_edge entries, quality=0.0, sem=True ---
    # Each: -0.015; reentry = -0.03, churn = -0.005, total = -0.035
    ("S522", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, semantic_target_is_no_edge=True),
        _entry(quality_score=0.0, semantic_match=True, semantic_target_is_no_edge=True),
    )),
     {"reentry_quality_term": -0.03, "churn_penalty": -0.005, "total": -0.035}),

    # --- S523: Two no_edge entries, quality=0.0, sem=False ---
    # Each: -0.03; reentry = -0.06, churn = -0.005, total = -0.065
    ("S523", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=False, semantic_target_is_no_edge=True),
        _entry(quality_score=0.0, semantic_match=False, semantic_target_is_no_edge=True),
    )),
     {"reentry_quality_term": -0.06, "churn_penalty": -0.005, "total": -0.065}),

    # --- S524: no_edge breakeven: quality=1.875 + sem=T + no_edge=T ---
    # 0.015 + 0.01 - 0.025 = 0.0, total = -0.0025
    ("S524", _ctx(entries=(_entry(quality_score=1.875, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.0, "churn_penalty": -0.0025, "total": -0.0025}),

    # --- S525: no_edge breakeven -1: quality=1.874 ---
    # clip(1.874 * 0.008, 0.03) = 0.014992
    # reentry = 0.014992 + 0.01 - 0.025 = -0.000008
    ("S525", _ctx(entries=(_entry(quality_score=1.874, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.000008, "churn_penalty": -0.0025, "total": -0.002508}),

    # --- S526: no_edge breakeven +1: quality=1.876 ---
    # clip(1.876 * 0.008, 0.03) = 0.015008
    # reentry = 0.015008 + 0.01 - 0.025 = 0.000008
    ("S526", _ctx(entries=(_entry(quality_score=1.876, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.000008, "churn_penalty": -0.0025, "total": -0.002492}),

    # --- S527: Mix: E1 no_edge, E2 not no_edge, both quality=1.0, sem=T ---
    # E1: -0.007; E2: 0.018
    # reentry = 0.011, churn = -0.005, total = 0.006
    ("S527", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True, semantic_target_is_no_edge=True),
        _entry(quality_score=1.0, semantic_match=True, semantic_target_is_no_edge=False),
    )),
     {"reentry_quality_term": 0.011, "churn_penalty": -0.005, "total": 0.006}),

    # --- S528: no_edge + quality=3.0 + sem=True ---
    # 0.024 + 0.01 - 0.025 = 0.009, total = 0.0065
    ("S528", _ctx(entries=(_entry(quality_score=3.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.009, "churn_penalty": -0.0025, "total": 0.0065}),

    # --- S529: no_edge + quality=3.0 + sem=False ---
    # 0.024 - 0.005 - 0.025 = -0.006, total = -0.0085
    ("S529", _ctx(entries=(_entry(quality_score=3.0, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.006, "churn_penalty": -0.0025, "total": -0.0085}),

    # --- S530: Five no_edge entries, quality=0.0, sem=True ---
    # Each: -0.015; reentry = -0.075, churn = -0.0125, total = -0.0875
    ("S530", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True, semantic_target_is_no_edge=True)
        for _ in range(5)
    )),
     {"reentry_quality_term": -0.075, "churn_penalty": -0.0125, "total": -0.0875}),

    # --- S531: no_edge + quality=-10.0 + sem=True ---
    # -0.004 + 0.01 - 0.025 = -0.019, total = -0.0215
    ("S531", _ctx(entries=(_entry(quality_score=-10.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.019, "churn_penalty": -0.0025, "total": -0.0215}),

    # --- S532: no_edge + quality=-50.0 + sem=False ---
    # -0.02 - 0.005 - 0.025 = -0.05, total = -0.0525
    ("S532", _ctx(entries=(_entry(quality_score=-50.0, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.05, "churn_penalty": -0.0025, "total": -0.0525}),

    # --- S533: no_edge + quality=0.5 + sem=True ---
    # 0.004 + 0.01 - 0.025 = -0.011, total = -0.0135
    ("S533", _ctx(entries=(_entry(quality_score=0.5, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.011, "churn_penalty": -0.0025, "total": -0.0135}),

    # --- S534: no_edge + quality=-200.0 + sem=True ---
    # -0.08 + 0.01 - 0.025 = -0.095, total = -0.0975
    ("S534", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=True,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.095, "churn_penalty": -0.0025, "total": -0.0975}),

    # --- S535: no_edge + quality=3.75 (at clip) + sem=False ---
    # 0.03 - 0.005 - 0.025 = 0.0, total = -0.0025
    ("S535", _ctx(entries=(_entry(quality_score=3.75, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.0, "churn_penalty": -0.0025, "total": -0.0025}),

    # ========================================================================
    # S536-S565: Hedge quality
    # ========================================================================

    # --- S536: is_hedge=False, hedge_helpful=False ---
    # hedge = 0.0; reentry = 0.01; total = 0.0075
    ("S536", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   is_hedge=False, hedge_helpful=False),)),
     {"reentry_quality_term": 0.01, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0075}),

    # --- S537: is_hedge=False, hedge_helpful=True (helpful flag IGNORED) ---
    # hedge = 0.0; reentry = 0.01; total = 0.0075
    ("S537", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   is_hedge=False, hedge_helpful=True),)),
     {"reentry_quality_term": 0.01, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0075}),

    # --- S538: is_hedge=True, hedge_helpful=True ---
    # hedge = +0.015; reentry = 0.01; total = 0.01 + 0.015 - 0.0025 = 0.0225
    ("S538", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.01, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0225}),

    # --- S539: is_hedge=True, hedge_helpful=False ---
    # hedge = -0.01; reentry = 0.01; total = 0.01 - 0.01 - 0.0025 = -0.0025
    ("S539", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": 0.01, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.0025}),

    # --- S540: Two helpful hedges ---
    # hedge = 0.03; reentry = 0.02; churn = -0.005; total = 0.045
    ("S540", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
    )),
     {"reentry_quality_term": 0.02, "hedge_quality_term": 0.03, "churn_penalty": -0.005,
      "total": 0.045}),

    # --- S541: Two harmful hedges ---
    # hedge = -0.02; reentry = 0.02; churn = -0.005; total = -0.005
    ("S541", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": 0.02, "hedge_quality_term": -0.02, "churn_penalty": -0.005,
      "total": -0.005}),

    # --- S542: One helpful + one harmful hedge ---
    # hedge = 0.015 - 0.01 = 0.005; reentry = 0.02; churn = -0.005; total = 0.02
    ("S542", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": 0.02, "hedge_quality_term": 0.005, "churn_penalty": -0.005,
      "total": 0.02}),

    # --- S543: Three helpful hedges ---
    # hedge = 0.045; reentry = 0.03; churn = -0.0075; total = 0.0675
    ("S543", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True)
        for _ in range(3)
    )),
     {"reentry_quality_term": 0.03, "hedge_quality_term": 0.045, "churn_penalty": -0.0075,
      "total": 0.0675}),

    # --- S544: Three harmful hedges ---
    # hedge = -0.03; reentry = 0.03; churn = -0.0075; total = -0.0075
    ("S544", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False)
        for _ in range(3)
    )),
     {"reentry_quality_term": 0.03, "hedge_quality_term": -0.03, "churn_penalty": -0.0075,
      "total": -0.0075}),

    # --- S545: Five helpful hedges ---
    # hedge = 0.075; reentry = 0.05; churn = -0.0125; total = 0.1125
    ("S545", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True)
        for _ in range(5)
    )),
     {"reentry_quality_term": 0.05, "hedge_quality_term": 0.075, "churn_penalty": -0.0125,
      "total": 0.1125}),

    # --- S546: Five harmful hedges ---
    # hedge = -0.05; reentry = 0.05; churn = -0.0125; total = -0.0125
    ("S546", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False)
        for _ in range(5)
    )),
     {"reentry_quality_term": 0.05, "hedge_quality_term": -0.05, "churn_penalty": -0.0125,
      "total": -0.0125}),

    # --- S547: 3 helpful + 2 harmful ---
    # hedge = 3*0.015 + 2*(-0.01) = 0.045 - 0.02 = 0.025
    # reentry = 0.05; churn = -0.0125; total = 0.0625
    ("S547", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": 0.05, "hedge_quality_term": 0.025, "churn_penalty": -0.0125,
      "total": 0.0625}),

    # --- S548: 2 helpful + 3 harmful (hedge cancels: 0.03 - 0.03 = 0.0) ---
    # hedge = 0.0; reentry = 0.05; churn = -0.0125; total = 0.0375
    ("S548", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": 0.05, "hedge_quality_term": 0.0, "churn_penalty": -0.0125,
      "total": 0.0375}),

    # --- S549: Mix hedge and non-hedge ---
    # E1: not hedge, q=0, sem=T -> reentry +0.01, hedge 0
    # E2: hedge helpful, q=0, sem=T -> reentry +0.01, hedge +0.015
    # E3: not hedge, q=0, sem=T -> reentry +0.01, hedge 0
    # reentry = 0.03, hedge = 0.015, churn = -0.0075, total = 0.0375
    ("S549", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=False),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=False),
    )),
     {"reentry_quality_term": 0.03, "hedge_quality_term": 0.015, "churn_penalty": -0.0075,
      "total": 0.0375}),

    # --- S550: Helpful hedge + quality=2.0 ---
    # reentry: 0.016 + 0.01 = 0.026; hedge: +0.015
    # churn: -0.0025; total = 0.026 + 0.015 - 0.0025 = 0.0385
    ("S550", _ctx(entries=(_entry(quality_score=2.0, semantic_match=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.026, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0385}),

    # --- S551: Harmful hedge + quality=-50.0 ---
    # reentry: -0.02 + 0.01 = -0.01; hedge: -0.01
    # total = -0.01 - 0.01 - 0.0025 = -0.0225
    ("S551", _ctx(entries=(_entry(quality_score=-50.0, semantic_match=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.01, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.0225}),

    # --- S552: Helpful hedge + semantic=False ---
    # reentry: -0.005; hedge: +0.015; total = -0.005 + 0.015 - 0.0025 = 0.0075
    ("S552", _ctx(entries=(_entry(quality_score=0.0, semantic_match=False,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": -0.005, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0075}),

    # --- S553: Harmful hedge + semantic=False ---
    # reentry: -0.005; hedge: -0.01; total = -0.005 - 0.01 - 0.0025 = -0.0175
    ("S553", _ctx(entries=(_entry(quality_score=0.0, semantic_match=False,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.005, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.0175}),

    # --- S554: Helpful hedge + quality=4.0 (clipped) ---
    # reentry: 0.04; hedge: +0.015; total = 0.0525
    ("S554", _ctx(entries=(_entry(quality_score=4.0, semantic_match=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.04, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0525}),

    # --- S555: Harmful hedge + quality=-200.0 (clipped) ---
    # reentry: -0.07; hedge: -0.01; total = -0.0825
    ("S555", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.07, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.0825}),

    # --- S556: Not-hedge helpful=True + quality=1.0 (flag ignored) ---
    # reentry: 0.018; hedge: 0.0; total = 0.0155
    ("S556", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True,
                                   is_hedge=False, hedge_helpful=True),)),
     {"reentry_quality_term": 0.018, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0155}),

    # --- S557: Not-hedge helpful=False + quality=1.0 (same as S556) ---
    # reentry: 0.018; hedge: 0.0; total = 0.0155
    ("S557", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True,
                                   is_hedge=False, hedge_helpful=False),)),
     {"reentry_quality_term": 0.018, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0155}),

    # --- S558: Hedge + no_edge + quality=1.0, helpful ---
    # reentry: 0.008 + 0.01 - 0.025 = -0.007; hedge: +0.015
    # total = -0.007 + 0.015 - 0.0025 = 0.0055
    ("S558", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": -0.007, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0055}),

    # --- S559: Hedge + no_edge + quality=0, harmful ---
    # reentry: -0.015; hedge: -0.01; total = -0.0275
    ("S559", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.015, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.0275}),

    # --- S560: 3 helpful + 3 harmful hedges (asymmetry: 0.045 - 0.03 = 0.015) ---
    # reentry = 0.06; hedge = 0.015; churn = -0.015; total = 0.06
    ("S560", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": 0.06, "hedge_quality_term": 0.015, "churn_penalty": -0.015,
      "total": 0.06}),

    # --- S561: Ten helpful hedges ---
    # hedge = 0.15; reentry = 0.1; churn = -0.025; total = 0.225
    ("S561", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True, is_hedge=True, hedge_helpful=True)
        for _ in range(10)
    )),
     {"reentry_quality_term": 0.1, "hedge_quality_term": 0.15, "churn_penalty": -0.025,
      "total": 0.225}),

    # --- S562: Helpful hedge + q=0.625 sem=F (reentry zero, hedge positive) ---
    # reentry: 0.005 - 0.005 = 0.0; hedge: +0.015; total = 0.0125
    ("S562", _ctx(entries=(_entry(quality_score=0.625, semantic_match=False,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.0, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0125}),

    # --- S563: Harmful hedge + q=-1000 sem=F ---
    # reentry: -0.085; hedge: -0.01; total = -0.0975
    ("S563", _ctx(entries=(_entry(quality_score=-1000.0, semantic_match=False,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.085, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.0975}),

    # --- S564: Two helpful hedges + one non-hedge + quality varied ---
    # E1: q=1.0 sem=T hedge helpful -> reentry 0.018, hedge +0.015
    # E2: q=0.0 sem=T not hedge -> reentry 0.01, hedge 0
    # E3: q=2.0 sem=T hedge helpful -> reentry 0.026, hedge +0.015
    # reentry = 0.054; hedge = 0.03; churn = -0.0075; total = 0.0765
    ("S564", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=0.0, semantic_match=True, is_hedge=False),
        _entry(quality_score=2.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
    )),
     {"reentry_quality_term": 0.054, "hedge_quality_term": 0.03, "churn_penalty": -0.0075,
      "total": 0.0765}),

    # --- S565: Helpful hedge + q=-100 sem=F ---
    # reentry: -0.04 - 0.005 = -0.045; hedge: +0.015; total = -0.0325
    ("S565", _ctx(entries=(_entry(quality_score=-100.0, semantic_match=False,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": -0.045, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": -0.0325}),

    # ========================================================================
    # S566-S600: Combined entry scenarios
    # ========================================================================

    # --- S566: Best case single entry ---
    # q=4.0, sem=T, no_edge=F, hedge helpful
    # reentry: 0.04; hedge: +0.015; churn: -0.0025; total = 0.0525
    ("S566", _ctx(entries=(_entry(quality_score=4.0, semantic_match=True,
                                   semantic_target_is_no_edge=False,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.04, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0525}),

    # --- S567: Worst case single entry ---
    # q=-1000, sem=F, no_edge=T, hedge harmful
    # reentry: -0.08 - 0.005 - 0.025 = -0.110; hedge: -0.01
    # churn: -0.0025; total = -0.1225
    ("S567", _ctx(entries=(_entry(quality_score=-1000.0, semantic_match=False,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.110, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.1225}),

    # --- S568: Zero quality + semantic_match + no_edge ---
    # reentry: -0.015; hedge: 0.0; total = -0.0175
    ("S568", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   semantic_target_is_no_edge=True, is_hedge=False),)),
     {"reentry_quality_term": -0.015, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0175}),

    # --- S569: Two entries: best + worst ---
    # E1 best: reentry 0.04, hedge +0.015
    # E2 worst: reentry -0.110, hedge -0.01
    # reentry = -0.07; hedge = 0.005; churn = -0.005; total = -0.07
    ("S569", _ctx(entries=(
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-1000.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": -0.07, "hedge_quality_term": 0.005, "churn_penalty": -0.005,
      "total": -0.07}),

    # --- S570: Zero quality, no semantic, no hedge, no_edge ---
    # reentry: -0.005 - 0.025 = -0.03; hedge: 0.0; total = -0.0325
    ("S570", _ctx(entries=(_entry(quality_score=0.0, semantic_match=False,
                                   semantic_target_is_no_edge=True, is_hedge=False),)),
     {"reentry_quality_term": -0.030, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0325}),

    # --- S571: Zero quality, no semantic, no no_edge, no hedge ---
    # reentry: -0.005; hedge: 0.0; total = -0.0075
    ("S571", _ctx(entries=(_entry(quality_score=0.0, semantic_match=False,
                                   semantic_target_is_no_edge=False, is_hedge=False),)),
     {"reentry_quality_term": -0.005, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": -0.0075}),

    # --- S572: No entries at all ---
    # everything = 0.0
    ("S572", _ctx(entries=()),
     {"reentry_quality_term": 0.0, "hedge_quality_term": 0.0, "churn_penalty": 0.0,
      "total": 0.0}),

    # --- S573: Single default entry ---
    # reentry: 0.01; hedge: 0.0; churn: -0.0025; total = 0.0075
    ("S573", _ctx(entries=(_entry(),)),
     {"reentry_quality_term": 0.01, "hedge_quality_term": 0.0, "churn_penalty": -0.0025,
      "total": 0.0075}),

    # --- S574: Best case + no_edge (reduces it) ---
    # q=4.0, sem=T, no_edge=T, hedge helpful
    # reentry: 0.03 + 0.01 - 0.025 = 0.015; hedge: +0.015; total = 0.0275
    ("S574", _ctx(entries=(_entry(quality_score=4.0, semantic_match=True,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.015, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0275}),

    # --- S575: Negative quality but helpful hedge saves it ---
    # q=-25.0, sem=T, hedge helpful
    # reentry: 0.0; hedge: +0.015; total = 0.0125
    ("S575", _ctx(entries=(_entry(quality_score=-25.0, semantic_match=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.0, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0125}),

    # --- S576: Two best case entries ---
    # Each: reentry 0.04, hedge +0.015
    # reentry = 0.08; hedge = 0.03; churn = -0.005; total = 0.105
    ("S576", _ctx(entries=(
        _entry(quality_score=4.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
        _entry(quality_score=4.0, semantic_match=True, is_hedge=True, hedge_helpful=True),
    )),
     {"reentry_quality_term": 0.08, "hedge_quality_term": 0.03, "churn_penalty": -0.005,
      "total": 0.105}),

    # --- S577: Two worst case entries ---
    # Each: reentry -0.110, hedge -0.01
    # reentry = -0.22; hedge = -0.02; churn = -0.005; total = -0.245
    ("S577", _ctx(entries=(
        _entry(quality_score=-1000.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
        _entry(quality_score=-1000.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": -0.22, "hedge_quality_term": -0.02, "churn_penalty": -0.005,
      "total": -0.245}),

    # --- S578: Five entries with all different combinations ---
    # E1: q=0.0, sem=T, no_edge=F, not hedge -> reentry 0.01, hedge 0
    # E2: q=2.0, sem=F, no_edge=F, hedge helpful -> reentry 0.011, hedge +0.015
    # E3: q=-10.0, sem=T, no_edge=T, hedge harmful -> reentry -0.019, hedge -0.01
    # E4: q=4.0, sem=T, no_edge=F, not hedge -> reentry 0.04, hedge 0
    # E5: q=-50.0, sem=F, no_edge=T, not hedge -> reentry -0.05, hedge 0
    # reentry = 0.01 + 0.011 + (-0.019) + 0.04 + (-0.05) = -0.008
    # hedge = 0.005; churn = -0.0125; total = -0.0155
    ("S578", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=False),
        _entry(quality_score=2.0, semantic_match=False, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-10.0, semantic_match=True, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=False),
        _entry(quality_score=-50.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=False),
    )),
     {"reentry_quality_term": -0.008, "hedge_quality_term": 0.005, "churn_penalty": -0.0125,
      "total": -0.0155}),

    # --- S579: quality=3.75 + sem=F + no_edge=T (positive clip exactly overcomes sem+no_edge) ---
    # 0.03 - 0.005 - 0.025 = 0.0; total = -0.0025
    ("S579", _ctx(entries=(_entry(quality_score=3.75, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": 0.0, "churn_penalty": -0.0025, "total": -0.0025}),

    # --- S580: quality=3.74 + sem=F + no_edge=T (cannot fully overcome) ---
    # 0.02992 - 0.005 - 0.025 = -0.00008; total = -0.00258
    ("S580", _ctx(entries=(_entry(quality_score=3.74, semantic_match=False,
                                   semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.00008, "churn_penalty": -0.0025, "total": -0.00258}),

    # --- S581: All flags positive, moderate quality ---
    # q=2.0, sem=T, no_edge=F, hedge helpful
    # reentry: 0.026; hedge: +0.015; total = 0.0385
    ("S581", _ctx(entries=(_entry(quality_score=2.0, semantic_match=True,
                                   semantic_target_is_no_edge=False,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.026, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0385}),

    # --- S582: All flags negative, moderate quality ---
    # q=-50.0, sem=F, no_edge=T, hedge harmful
    # reentry: -0.02 - 0.005 - 0.025 = -0.05; hedge: -0.01; total = -0.0625
    ("S582", _ctx(entries=(_entry(quality_score=-50.0, semantic_match=False,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.05, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.0625}),

    # --- S583: Three mixed entries ---
    # E1: q=1.0, sem=T, no_edge=F, not hedge -> reentry 0.018
    # E2: q=-10.0, sem=F, no_edge=T, hedge helpful -> reentry -0.034, hedge +0.015
    # E3: q=3.0, sem=T, no_edge=F, hedge harmful -> reentry 0.034, hedge -0.01
    # reentry = 0.018; hedge = 0.005; churn = -0.0075; total = 0.0155
    ("S583", _ctx(entries=(
        _entry(quality_score=1.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=False),
        _entry(quality_score=-10.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=3.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": 0.018, "hedge_quality_term": 0.005, "churn_penalty": -0.0075,
      "total": 0.0155}),

    # --- S584: Verify other terms are zero when only entries present ---
    ("S584", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0, "close_quality_term": 0.0,
      "drawdown_penalty": 0.0, "invalid_action_penalty": 0.0}),

    # --- S585: Churn with 7 entries ---
    ("S585", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True) for _ in range(7)
    )),
     {"churn_penalty": -0.0175}),

    # --- S586: Churn with 20 entries ---
    # reentry = 0.2; churn = -0.05; total = 0.15
    ("S586", _ctx(entries=tuple(
        _entry(quality_score=0.0, semantic_match=True) for _ in range(20)
    )),
     {"reentry_quality_term": 0.2, "hedge_quality_term": 0.0, "churn_penalty": -0.05,
      "total": 0.15}),

    # --- S587: Entry every negative flag ---
    # q=-200.0, sem=F, no_edge=T, hedge harmful
    # reentry: -0.11; hedge: -0.01; total = -0.1225
    ("S587", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=False,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.11, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.1225}),

    # --- S588: Entry every positive flag ---
    # q=100.0 (clipped), sem=T, no_edge=F, hedge helpful
    # reentry: 0.04; hedge: +0.015; total = 0.0525
    ("S588", _ctx(entries=(_entry(quality_score=100.0, semantic_match=True,
                                   semantic_target_is_no_edge=False,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.04, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0525}),

    # --- S589: Quality barely positive + all negative flags ---
    # q=0.001, sem=F, no_edge=T, hedge harmful
    # quality: 0.000008; reentry: 0.000008 - 0.005 - 0.025 = -0.029992
    # hedge: -0.01; total = -0.042492
    ("S589", _ctx(entries=(_entry(quality_score=0.001, semantic_match=False,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.029992, "hedge_quality_term": -0.01, "churn_penalty": -0.0025,
      "total": -0.042492}),

    # --- S590: Quality barely negative + all positive flags ---
    # q=-0.001, sem=T, no_edge=F, hedge helpful
    # quality: -0.0000004; reentry: 0.0099996; hedge: +0.015; total = 0.0224996
    ("S590", _ctx(entries=(_entry(quality_score=-0.001, semantic_match=True,
                                   semantic_target_is_no_edge=False,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.0099996, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": 0.0224996}),

    # --- S591: Four diverse entries ---
    # E1: q=0.5, sem=T, no_edge=F, hedge helpful -> reentry 0.014, hedge +0.015
    # E2: q=-5.0, sem=T, no_edge=F, not hedge -> reentry 0.008, hedge 0
    # E3: q=1.0, sem=F, no_edge=T, hedge harmful -> reentry -0.022, hedge -0.01
    # E4: q=3.0, sem=T, no_edge=F, hedge helpful -> reentry 0.034, hedge +0.015
    # reentry = 0.014 + 0.008 + (-0.022) + 0.034 = 0.034
    # hedge = 0.015 + 0 + (-0.01) + 0.015 = 0.02
    # churn = -0.01; total = 0.044
    ("S591", _ctx(entries=(
        _entry(quality_score=0.5, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-5.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=False),
        _entry(quality_score=1.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
        _entry(quality_score=3.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
    )),
     {"reentry_quality_term": 0.034, "hedge_quality_term": 0.02, "churn_penalty": -0.01,
      "total": 0.044}),

    # --- S592: Six entries alternating best/worst ---
    # 3 best + 3 worst:
    # reentry = 3*0.04 + 3*(-0.110) = 0.12 - 0.33 = -0.21
    # hedge = 3*0.015 + 3*(-0.01) = 0.015
    # churn = -0.015; total = -0.21
    ("S592", _ctx(entries=(
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-1000.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-1000.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-1000.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": -0.21, "hedge_quality_term": 0.015, "churn_penalty": -0.015,
      "total": -0.21}),

    # --- S593: Opposite qualities same magnitude ---
    # E1: q=+3.0, sem=T -> 0.034; E2: q=-3.0, sem=T -> -0.0012+0.01 = 0.0088
    # reentry = 0.0428; churn = -0.005; total = 0.0378
    ("S593", _ctx(entries=(
        _entry(quality_score=3.0, semantic_match=True),
        _entry(quality_score=-3.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.0428, "churn_penalty": -0.005, "total": 0.0378}),

    # --- S594: Three all-negative-flag entries ---
    # Each: q=0, sem=F, no_edge=T, hedge harmful
    # reentry per entry: -0.03; hedge per entry: -0.01
    # reentry = -0.09; hedge = -0.03; churn = -0.0075; total = -0.1275
    ("S594", _ctx(entries=(
        _entry(quality_score=0.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
        _entry(quality_score=0.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": -0.09, "hedge_quality_term": -0.03, "churn_penalty": -0.0075,
      "total": -0.1275}),

    # --- S595: Three all-positive-flag entries ---
    # Each: reentry 0.04; hedge +0.015
    # reentry = 0.12; hedge = 0.045; churn = -0.0075; total = 0.1575
    ("S595", _ctx(entries=(
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=4.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
    )),
     {"reentry_quality_term": 0.12, "hedge_quality_term": 0.045, "churn_penalty": -0.0075,
      "total": 0.1575}),

    # --- S596: Hedge cancels no_edge: q=0 sem=T no_edge=T hedge helpful ---
    # reentry: -0.015; hedge: +0.015; net = 0.0; churn = -0.0025; total = -0.0025
    ("S596", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": -0.015, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": -0.0025}),

    # --- S597: Slot/side don't affect calculation ---
    # Three entries with different slot_id/side, same quality
    # reentry = 0.054; churn = -0.0075; total = 0.0465
    ("S597", _ctx(entries=(
        _entry(slot_id=1, side=1, quality_score=1.0, semantic_match=True),
        _entry(slot_id=2, side=-1, quality_score=1.0, semantic_match=True),
        _entry(slot_id=3, side=1, quality_score=1.0, semantic_match=True),
    )),
     {"reentry_quality_term": 0.054, "hedge_quality_term": 0.0, "churn_penalty": -0.0075,
      "total": 0.0465}),

    # --- S598: Complex five-entry scenario ---
    # E1: q=2.0, sem=T, no_edge=F, not hedge -> reentry 0.026
    # E2: q=1.0, sem=T, no_edge=F, hedge helpful -> reentry 0.018, hedge +0.015
    # E3: q=-30.0, sem=F, no_edge=F, not hedge -> reentry -0.012-0.005=-0.017
    # E4: q=0.0, sem=T, no_edge=T, not hedge -> reentry 0.01-0.025=-0.015
    # E5: q=0.5, sem=T, no_edge=F, hedge harmful -> reentry 0.014, hedge -0.01
    # reentry = 0.026 + 0.018 + (-0.017) + (-0.015) + 0.014 = 0.026
    # hedge = 0.015 + (-0.01) = 0.005; churn = -0.0125; total = 0.0185
    ("S598", _ctx(entries=(
        _entry(quality_score=2.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=False),
        _entry(quality_score=1.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-30.0, semantic_match=False, semantic_target_is_no_edge=False,
               is_hedge=False),
        _entry(quality_score=0.0, semantic_match=True, semantic_target_is_no_edge=True,
               is_hedge=False),
        _entry(quality_score=0.5, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": 0.026, "hedge_quality_term": 0.005, "churn_penalty": -0.0125,
      "total": 0.0185}),

    # --- S599: q=-200.0 sem=T no_edge=T hedge helpful (extremely bad, hedge tries to help) ---
    # reentry: -0.08 + 0.01 - 0.025 = -0.095; hedge: +0.015
    # total = -0.095 + 0.015 - 0.0025 = -0.0825
    ("S599", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=True,
                                   semantic_target_is_no_edge=True,
                                   is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": -0.095, "hedge_quality_term": 0.015, "churn_penalty": -0.0025,
      "total": -0.0825}),

    # --- S600: Net-zero scenario: two entries that cancel ---
    # E1: q=3.0, sem=T, no_edge=F, hedge helpful -> reentry 0.034, hedge +0.015
    # E2: q=-50.0, sem=F, no_edge=T, hedge harmful -> reentry -0.05, hedge -0.01
    # reentry = -0.016; hedge = 0.005; churn = -0.005; total = -0.016
    ("S600", _ctx(entries=(
        _entry(quality_score=3.0, semantic_match=True, semantic_target_is_no_edge=False,
               is_hedge=True, hedge_helpful=True),
        _entry(quality_score=-50.0, semantic_match=False, semantic_target_is_no_edge=True,
               is_hedge=True, hedge_helpful=False),
    )),
     {"reentry_quality_term": -0.016, "hedge_quality_term": 0.005, "churn_penalty": -0.005,
      "total": -0.016}),
    # ---- Section 4 ----
    # =========================================================================
    # DRAWDOWN PENALTY SCENARIOS (S601 - S680)
    # =========================================================================

    # --- Basic zero / no-change ---
    # S601: prev=0, curr=0 => increase=0, penalty=0
    ("S601", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S602: prev=5, curr=5 => increase=0, penalty=0
    ("S602", _ctx(previous_drawdown_usd=5.0, current_drawdown_usd=5.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S603: prev=100, curr=100 => increase=0, penalty=0
    ("S603", _ctx(previous_drawdown_usd=100.0, current_drawdown_usd=100.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S604: prev=0.001, curr=0.001 => increase=0, penalty=0
    ("S604", _ctx(previous_drawdown_usd=0.001, current_drawdown_usd=0.001),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # --- Small drawdown increases ---
    # S605: prev=0, curr=1.0 => increase=1, penalty=-(1*0.0015)=-0.0015
    ("S605", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=1.0),
     {"drawdown_penalty": -0.0015, "total": -0.0015}),

    # S606: prev=0, curr=0.5 => increase=0.5, penalty=-0.00075
    ("S606", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.5),
     {"drawdown_penalty": -0.00075, "total": -0.00075}),

    # S607: prev=0, curr=2.0 => increase=2, penalty=-0.003
    ("S607", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=2.0),
     {"drawdown_penalty": -0.003, "total": -0.003}),

    # S608: prev=0, curr=5.0 => increase=5, penalty=-0.0075
    ("S608", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=5.0),
     {"drawdown_penalty": -0.0075, "total": -0.0075}),

    # S609: prev=0, curr=10.0 => increase=10, penalty=-0.015
    ("S609", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=10.0),
     {"drawdown_penalty": -0.015, "total": -0.015}),

    # S610: prev=0, curr=20.0 => increase=20, penalty=-0.03
    ("S610", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=20.0),
     {"drawdown_penalty": -0.03, "total": -0.03}),

    # S611: prev=0, curr=30.0 => increase=30, penalty=-0.045
    ("S611", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=30.0),
     {"drawdown_penalty": -0.045, "total": -0.045}),

    # S612: prev=0, curr=40.0 => increase=40, penalty=-0.06
    ("S612", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=40.0),
     {"drawdown_penalty": -0.06, "total": -0.06}),

    # S613: prev=0, curr=50.0 => increase=50, penalty=-0.075
    ("S613", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=50.0),
     {"drawdown_penalty": -0.075, "total": -0.075}),

    # --- Around the clip boundary (clip=0.08, so 0.08/0.0015 = 53.333...) ---
    # S614: prev=0, curr=53.0 => 53*0.0015=0.0795, below clip => -0.0795
    ("S614", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=53.0),
     {"drawdown_penalty": -0.0795, "total": -0.0795}),

    # S615: prev=0, curr=53.333... => 53.333*0.0015=0.08 exactly at clip => -0.08
    ("S615", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=53.333333333333336),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # S616: prev=0, curr=54.0 => 54*0.0015=0.081 > 0.08 => clipped to -0.08
    ("S616", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=54.0),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # S617: prev=0, curr=55.0 => 55*0.0015=0.0825 > 0.08 => clipped to -0.08
    ("S617", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=55.0),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # S618: prev=0, curr=100.0 => 100*0.0015=0.15 > 0.08 => clipped to -0.08
    ("S618", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=100.0),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # S619: prev=0, curr=1000.0 => clipped to -0.08
    ("S619", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=1000.0),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # S620: prev=0, curr=10000.0 => clipped to -0.08
    ("S620", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=10000.0),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # --- Drawdown decrease (recovery) -- penalty should be 0 ---
    # S621: prev=5, curr=3 => max(3-5,0)=0, penalty=0
    ("S621", _ctx(previous_drawdown_usd=5.0, current_drawdown_usd=3.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S622: prev=10, curr=0 => max(0-10,0)=0, penalty=0
    ("S622", _ctx(previous_drawdown_usd=10.0, current_drawdown_usd=0.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S623: prev=100, curr=50 => max(50-100,0)=0, penalty=0
    ("S623", _ctx(previous_drawdown_usd=100.0, current_drawdown_usd=50.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S624: prev=50, curr=49.999 => decrease, penalty=0
    ("S624", _ctx(previous_drawdown_usd=50.0, current_drawdown_usd=49.999),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S625: prev=1000, curr=0 => full recovery, penalty=0
    ("S625", _ctx(previous_drawdown_usd=1000.0, current_drawdown_usd=0.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S626: prev=0.1, curr=0.05 => decrease, penalty=0
    ("S626", _ctx(previous_drawdown_usd=0.1, current_drawdown_usd=0.05),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # --- Drawdown from existing level ---
    # S627: prev=5, curr=8 => increase=3, penalty=-(3*0.0015)=-0.0045
    ("S627", _ctx(previous_drawdown_usd=5.0, current_drawdown_usd=8.0),
     {"drawdown_penalty": -0.0045, "total": -0.0045}),

    # S628: prev=5, curr=6 => increase=1, penalty=-0.0015
    ("S628", _ctx(previous_drawdown_usd=5.0, current_drawdown_usd=6.0),
     {"drawdown_penalty": -0.0015, "total": -0.0015}),

    # S629: prev=10, curr=15 => increase=5, penalty=-0.0075
    ("S629", _ctx(previous_drawdown_usd=10.0, current_drawdown_usd=15.0),
     {"drawdown_penalty": -0.0075, "total": -0.0075}),

    # S630: prev=20, curr=30 => increase=10, penalty=-0.015
    ("S630", _ctx(previous_drawdown_usd=20.0, current_drawdown_usd=30.0),
     {"drawdown_penalty": -0.015, "total": -0.015}),

    # S631: prev=50, curr=103.33 => increase=53.33, 53.33*0.0015=0.07999... < 0.08 => -0.079995
    ("S631", _ctx(previous_drawdown_usd=50.0, current_drawdown_usd=103.33),
     {"drawdown_penalty": -0.079995, "total": -0.079995}),

    # S632: prev=50, curr=104 => increase=54, 54*0.0015=0.081>0.08 => clipped -0.08
    ("S632", _ctx(previous_drawdown_usd=50.0, current_drawdown_usd=104.0),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # --- Very small drawdown increments ---
    # S633: prev=0, curr=0.01 => increase=0.01, penalty=-0.000015
    ("S633", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.01),
     {"drawdown_penalty": -0.000015, "total": -0.000015}),

    # S634: prev=0.01, curr=0.02 => increase=0.01, penalty=-0.000015
    ("S634", _ctx(previous_drawdown_usd=0.01, current_drawdown_usd=0.02),
     {"drawdown_penalty": -0.000015, "total": -0.000015}),

    # S635: prev=0, curr=0.001 => increase=0.001, penalty=-0.0000015
    ("S635", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.001),
     {"drawdown_penalty": -0.0000015, "total": -0.0000015}),

    # S636: prev=0, curr=0.0001 => increase=0.0001, penalty=-0.00000015
    ("S636", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.0001),
     {"drawdown_penalty": -0.00000015, "total": -0.00000015}),

    # --- Negative drawdown values (edge cases) ---
    # S637: prev=-1, curr=0 => increase=max(0-(-1),0)=1, penalty=-0.0015
    ("S637", _ctx(previous_drawdown_usd=-1.0, current_drawdown_usd=0.0),
     {"drawdown_penalty": -0.0015, "total": -0.0015}),

    # S638: prev=-2, curr=-1 => increase=max(-1-(-2),0)=1, penalty=-0.0015
    ("S638", _ctx(previous_drawdown_usd=-2.0, current_drawdown_usd=-1.0),
     {"drawdown_penalty": -0.0015, "total": -0.0015}),

    # S639: prev=-5, curr=5 => increase=max(5-(-5),0)=10, penalty=-0.015
    ("S639", _ctx(previous_drawdown_usd=-5.0, current_drawdown_usd=5.0),
     {"drawdown_penalty": -0.015, "total": -0.015}),

    # S640: prev=-1, curr=-2 => increase=max(-2-(-1),0)=max(-1,0)=0, penalty=0
    ("S640", _ctx(previous_drawdown_usd=-1.0, current_drawdown_usd=-2.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S641: prev=-10, curr=-10 => increase=0, penalty=0
    ("S641", _ctx(previous_drawdown_usd=-10.0, current_drawdown_usd=-10.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # --- Various specific increase amounts ---
    # S642: increase=3.5 => 3.5*0.0015=0.00525 => -0.00525
    ("S642", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=3.5),
     {"drawdown_penalty": -0.00525, "total": -0.00525}),

    # S643: increase=7.0 => 7*0.0015=0.0105 => -0.0105
    ("S643", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=7.0),
     {"drawdown_penalty": -0.0105, "total": -0.0105}),

    # S644: increase=13.0 => 13*0.0015=0.0195 => -0.0195
    ("S644", _ctx(previous_drawdown_usd=2.0, current_drawdown_usd=15.0),
     {"drawdown_penalty": -0.0195, "total": -0.0195}),

    # S645: increase=25.0 => 25*0.0015=0.0375 => -0.0375
    ("S645", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=25.0),
     {"drawdown_penalty": -0.0375, "total": -0.0375}),

    # S646: increase=33.333 => 33.333*0.0015=0.0499995 => -0.0499995
    ("S646", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=33.333),
     {"drawdown_penalty": -0.0499995, "total": -0.0499995}),

    # S647: increase=45.0 => 45*0.0015=0.0675 => -0.0675
    ("S647", _ctx(previous_drawdown_usd=5.0, current_drawdown_usd=50.0),
     {"drawdown_penalty": -0.0675, "total": -0.0675}),

    # S648: increase=0.1 => 0.1*0.0015=0.00015 => -0.00015
    ("S648", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.1),
     {"drawdown_penalty": -0.00015, "total": -0.00015}),

    # S649: increase=0.5 from base => prev=10, curr=10.5
    ("S649", _ctx(previous_drawdown_usd=10.0, current_drawdown_usd=10.5),
     {"drawdown_penalty": -0.00075, "total": -0.00075}),

    # S650: increase=0.02 => 0.02*0.0015=0.00003 => -0.00003
    ("S650", _ctx(previous_drawdown_usd=1.0, current_drawdown_usd=1.02),
     {"drawdown_penalty": -0.00003, "total": -0.00003}),

    # --- Drawdown combined with realized PnL ---
    # S651: realized +$10 (0.1), DD increase=5 (-0.0075) => total=0.0925
    ("S651", _ctx(realized_pnl_usd=10.0, previous_drawdown_usd=0.0, current_drawdown_usd=5.0),
     {"realized_pnl_term": 0.1, "drawdown_penalty": -0.0075, "total": 0.0925}),

    # S652: realized -$10 (-0.1), DD increase=10 (-0.015) => total=-0.115
    ("S652", _ctx(realized_pnl_usd=-10.0, previous_drawdown_usd=0.0, current_drawdown_usd=10.0),
     {"realized_pnl_term": -0.1, "drawdown_penalty": -0.015, "total": -0.115}),

    # S653: realized +$50 (clip 0.5), DD increase=100 (clip -0.08) => total=0.42
    ("S653", _ctx(realized_pnl_usd=50.0, previous_drawdown_usd=0.0, current_drawdown_usd=100.0),
     {"realized_pnl_term": 0.5, "drawdown_penalty": -0.08, "total": 0.42}),

    # S654: realized -$50 (clip -0.5), DD increase=100 (clip -0.08) => total=-0.58
    ("S654", _ctx(realized_pnl_usd=-50.0, previous_drawdown_usd=0.0, current_drawdown_usd=100.0),
     {"realized_pnl_term": -0.5, "drawdown_penalty": -0.08, "total": -0.58}),

    # --- Drawdown combined with floating ---
    # S655: float +$10 => clip(10*0.0025,0.08)=0.025, DD increase=5 => -0.0075, total=0.0175
    ("S655", _ctx(delta_unrealized_usd=10.0, previous_drawdown_usd=0.0, current_drawdown_usd=5.0),
     {"floating_quality_term": 0.025, "drawdown_penalty": -0.0075, "total": 0.0175}),

    # S656: float -$20 => clip(-20*0.0025,0.08)=-0.05, DD increase=20 => -0.03, total=-0.08
    ("S656", _ctx(delta_unrealized_usd=-20.0, previous_drawdown_usd=0.0, current_drawdown_usd=20.0),
     {"floating_quality_term": -0.05, "drawdown_penalty": -0.03, "total": -0.08}),

    # S657: float +$32 => 32*0.0025=0.08 at clip, DD increase=53.33.. => clip -0.08, total=0.0
    ("S657", _ctx(delta_unrealized_usd=32.0, previous_drawdown_usd=0.0,
                  current_drawdown_usd=53.333333333333336),
     {"floating_quality_term": 0.08, "drawdown_penalty": -0.08, "total": 0.0}),

    # --- Drawdown with fractional increases ---
    # S658: prev=0, curr=0.666... => increase=0.666, 0.666*0.0015=0.000999 => -0.000999
    ("S658", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.666),
     {"drawdown_penalty": -0.000999, "total": -0.000999}),

    # S659: prev=1.5, curr=4.5 => increase=3, 3*0.0015=0.0045 => -0.0045
    ("S659", _ctx(previous_drawdown_usd=1.5, current_drawdown_usd=4.5),
     {"drawdown_penalty": -0.0045, "total": -0.0045}),

    # S660: prev=99, curr=100 => increase=1, penalty=-0.0015
    ("S660", _ctx(previous_drawdown_usd=99.0, current_drawdown_usd=100.0),
     {"drawdown_penalty": -0.0015, "total": -0.0015}),

    # S661: prev=0, curr=15 => 15*0.0015=0.0225 => -0.0225
    ("S661", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=15.0),
     {"drawdown_penalty": -0.0225, "total": -0.0225}),

    # S662: prev=0, curr=26.667 => 26.667*0.0015=0.0400005 => -0.0400005
    ("S662", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=26.667),
     {"drawdown_penalty": -0.0400005, "total": -0.0400005}),

    # S663: prev=0, curr=52 => 52*0.0015=0.078 => -0.078
    ("S663", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=52.0),
     {"drawdown_penalty": -0.078, "total": -0.078}),

    # S664: prev=0, curr=53.3 => 53.3*0.0015=0.07995 => -0.07995
    ("S664", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=53.3),
     {"drawdown_penalty": -0.07995, "total": -0.07995}),

    # S665: prev=0, curr=53.34 => 53.34*0.0015=0.08001>0.08 => clipped to -0.08
    ("S665", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=53.34),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # S666: prev=10, curr=63.34 => increase=53.34, 53.34*0.0015=0.08001>0.08 => clipped -0.08
    ("S666", _ctx(previous_drawdown_usd=10.0, current_drawdown_usd=63.34),
     {"drawdown_penalty": -0.08, "total": -0.08}),

    # S667: prev=0, curr=4 => 4*0.0015=0.006 => -0.006
    ("S667", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=4.0),
     {"drawdown_penalty": -0.006, "total": -0.006}),

    # S668: prev=0, curr=8 => 8*0.0015=0.012 => -0.012
    ("S668", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=8.0),
     {"drawdown_penalty": -0.012, "total": -0.012}),

    # S669: prev=0, curr=12 => 12*0.0015=0.018 => -0.018
    ("S669", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=12.0),
     {"drawdown_penalty": -0.018, "total": -0.018}),

    # S670: prev=0, curr=16 => 16*0.0015=0.024 => -0.024
    ("S670", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=16.0),
     {"drawdown_penalty": -0.024, "total": -0.024}),

    # S671: prev=3, curr=3.001 => increase=0.001, penalty=-0.0000015
    ("S671", _ctx(previous_drawdown_usd=3.0, current_drawdown_usd=3.001),
     {"drawdown_penalty": -0.0000015, "total": -0.0000015}),

    # S672: prev=0, curr=35 => 35*0.0015=0.0525 => -0.0525
    ("S672", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=35.0),
     {"drawdown_penalty": -0.0525, "total": -0.0525}),

    # S673: prev=10, curr=20 => increase=10, penalty=-0.015
    ("S673", _ctx(previous_drawdown_usd=10.0, current_drawdown_usd=20.0),
     {"drawdown_penalty": -0.015, "total": -0.015}),

    # S674: prev=20, curr=20.01 => increase=0.01, penalty=-0.000015
    ("S674", _ctx(previous_drawdown_usd=20.0, current_drawdown_usd=20.01),
     {"drawdown_penalty": -0.000015, "total": -0.000015}),

    # S675: prev=0.5, curr=1.5 => increase=1, penalty=-0.0015
    ("S675", _ctx(previous_drawdown_usd=0.5, current_drawdown_usd=1.5),
     {"drawdown_penalty": -0.0015, "total": -0.0015}),

    # S676: prev=0, curr=6 => 6*0.0015=0.009 => -0.009
    ("S676", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=6.0),
     {"drawdown_penalty": -0.009, "total": -0.009}),

    # S677: prev=0, curr=9 => 9*0.0015=0.0135 => -0.0135
    ("S677", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=9.0),
     {"drawdown_penalty": -0.0135, "total": -0.0135}),

    # S678: prev=0, curr=11 => 11*0.0015=0.0165 => -0.0165
    ("S678", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=11.0),
     {"drawdown_penalty": -0.0165, "total": -0.0165}),

    # S679: prev=7, curr=7 => increase=0, penalty=0  (exact same)
    ("S679", _ctx(previous_drawdown_usd=7.0, current_drawdown_usd=7.0),
     {"drawdown_penalty": 0.0, "total": 0.0}),

    # S680: prev=0, curr=0.0000001 => increase=1e-7, 1e-7*0.0015=1.5e-10 => -1.5e-10
    ("S680", _ctx(previous_drawdown_usd=0.0, current_drawdown_usd=0.0000001),
     {"drawdown_penalty": -1.5e-10, "total": -1.5e-10}),

    # =========================================================================
    # INVALID ACTION PENALTY SCENARIOS (S681 - S720)
    # =========================================================================

    # S681: 0 invalid actions => 0.0
    ("S681", _ctx(invalid_action_count=0),
     {"invalid_action_penalty": 0.0, "total": 0.0}),

    # S682: 1 invalid action => -0.05
    ("S682", _ctx(invalid_action_count=1),
     {"invalid_action_penalty": -0.05, "total": -0.05}),

    # S683: 2 invalid actions => -0.10
    ("S683", _ctx(invalid_action_count=2),
     {"invalid_action_penalty": -0.10, "total": -0.10}),

    # S684: 3 invalid actions => -0.15
    ("S684", _ctx(invalid_action_count=3),
     {"invalid_action_penalty": -0.15, "total": -0.15}),

    # S685: 4 invalid actions => -0.20
    ("S685", _ctx(invalid_action_count=4),
     {"invalid_action_penalty": -0.20, "total": -0.20}),

    # S686: 5 invalid actions => -0.25
    ("S686", _ctx(invalid_action_count=5),
     {"invalid_action_penalty": -0.25, "total": -0.25}),

    # S687: 6 invalid actions => -0.30
    ("S687", _ctx(invalid_action_count=6),
     {"invalid_action_penalty": -0.30, "total": -0.30}),

    # S688: 7 invalid actions => -0.35
    ("S688", _ctx(invalid_action_count=7),
     {"invalid_action_penalty": -0.35, "total": -0.35}),

    # S689: 8 invalid actions => -0.40
    ("S689", _ctx(invalid_action_count=8),
     {"invalid_action_penalty": -0.40, "total": -0.40}),

    # S690: 10 invalid actions => -0.50
    ("S690", _ctx(invalid_action_count=10),
     {"invalid_action_penalty": -0.50, "total": -0.50}),

    # S691: 20 invalid actions => -1.0
    ("S691", _ctx(invalid_action_count=20),
     {"invalid_action_penalty": -1.0, "total": -1.0}),

    # S692: 100 invalid actions => -5.0 (no clip!)
    ("S692", _ctx(invalid_action_count=100),
     {"invalid_action_penalty": -5.0, "total": -5.0}),

    # S693: 50 invalid actions => -2.5
    ("S693", _ctx(invalid_action_count=50),
     {"invalid_action_penalty": -2.5, "total": -2.5}),

    # --- Invalid + drawdown combined ---
    # S694: 1 invalid (-0.05) + DD increase=10 (-0.015) => total=-0.065
    ("S694", _ctx(invalid_action_count=1, previous_drawdown_usd=0.0, current_drawdown_usd=10.0),
     {"invalid_action_penalty": -0.05, "drawdown_penalty": -0.015, "total": -0.065}),

    # S695: 2 invalid (-0.10) + DD increase=20 (-0.03) => total=-0.13
    ("S695", _ctx(invalid_action_count=2, previous_drawdown_usd=0.0, current_drawdown_usd=20.0),
     {"invalid_action_penalty": -0.10, "drawdown_penalty": -0.03, "total": -0.13}),

    # S696: 5 invalid (-0.25) + DD clipped (-0.08) => total=-0.33
    ("S696", _ctx(invalid_action_count=5, previous_drawdown_usd=0.0, current_drawdown_usd=100.0),
     {"invalid_action_penalty": -0.25, "drawdown_penalty": -0.08, "total": -0.33}),

    # --- Invalid + close events combined ---
    # S697: 1 invalid (-0.05) + 1 manual close (semantic match, hold=50)
    #   close_quality=+0.01, churn=-0.0025, invalid=-0.05
    #   total = 0.01 - 0.0025 - 0.05 = -0.0425
    ("S697", _ctx(invalid_action_count=1,
                  closes=(_close(semantic_match=True, hold_bars=50),)),
     {"close_quality_term": 0.01, "churn_penalty": -0.0025,
      "invalid_action_penalty": -0.05, "total": -0.0425}),

    # S698: 3 invalid (-0.15) + 1 auto_stop close (mismatch, hold=2)
    #   close_quality: -0.01 (mismatch) -0.015 (auto_stop) = -0.025
    #   churn: -0.00125 (auto*0.5) -0.005 (quick) = -0.00625
    #   total = -0.025 - 0.00625 - 0.15 = -0.18125
    ("S698", _ctx(invalid_action_count=3,
                  closes=(_close(semantic_mismatch=True, hold_bars=2,
                                 was_auto_exit=True, exit_reason="auto_stop"),)),
     {"close_quality_term": -0.025, "churn_penalty": -0.00625,
      "invalid_action_penalty": -0.15, "total": -0.18125}),

    # --- Invalid + entry events combined ---
    # S699: 2 invalid (-0.10) + 1 entry (quality=1.0, semantic match)
    #   reentry: clip(1.0*0.008, 0.03)=0.008 + 0.01 = 0.018
    #   churn: -0.0025
    #   total = 0.018 - 0.0025 - 0.10 = -0.0845
    ("S699", _ctx(invalid_action_count=2,
                  entries=(_entry(quality_score=1.0, semantic_match=True),)),
     {"reentry_quality_term": 0.018, "churn_penalty": -0.0025,
      "invalid_action_penalty": -0.10, "total": -0.0845}),

    # S700: 1 invalid (-0.05) + 1 entry (quality=-1.0, semantic mismatch, no_edge)
    #   reentry: -clip(1.0*0.0004, 0.08) - 0.005 - 0.025 = -0.0004 -0.005 -0.025 = -0.0304
    #   churn: -0.0025
    #   total = -0.0304 - 0.0025 - 0.05 = -0.0829
    ("S700", _ctx(invalid_action_count=1,
                  entries=(_entry(quality_score=-1.0, semantic_match=False,
                                  semantic_target_is_no_edge=True),)),
     {"reentry_quality_term": -0.0304, "churn_penalty": -0.0025,
      "invalid_action_penalty": -0.05, "total": -0.0829}),

    # S701: 9 invalid actions => -0.45
    ("S701", _ctx(invalid_action_count=9),
     {"invalid_action_penalty": -0.45, "total": -0.45}),

    # S702: 15 invalid actions => -0.75
    ("S702", _ctx(invalid_action_count=15),
     {"invalid_action_penalty": -0.75, "total": -0.75}),

    # S703: 1 invalid + realized +$5 (0.05) => total = 0.05 - 0.05 = 0.0
    ("S703", _ctx(invalid_action_count=1, realized_pnl_usd=5.0),
     {"realized_pnl_term": 0.05, "invalid_action_penalty": -0.05, "total": 0.0}),

    # S704: 2 invalid (-0.10) + realized +$10 (0.1) => total=0.0
    ("S704", _ctx(invalid_action_count=2, realized_pnl_usd=10.0),
     {"realized_pnl_term": 0.1, "invalid_action_penalty": -0.10, "total": 0.0}),

    # S705: 1 invalid (-0.05) + float +$8 => 8*0.0025=0.02 => total=-0.03
    ("S705", _ctx(invalid_action_count=1, delta_unrealized_usd=8.0),
     {"floating_quality_term": 0.02, "invalid_action_penalty": -0.05, "total": -0.03}),

    # S706: 1 invalid + 1 entry (quality=0, semantic match) + DD increase=2
    #   reentry: clip(0*0.008,0.03)=0 + 0.01 = 0.01
    #   churn: -0.0025
    #   DD: -(2*0.0015) = -0.003
    #   invalid: -0.05
    #   total = 0.01 - 0.0025 - 0.003 - 0.05 = -0.0455
    ("S706", _ctx(invalid_action_count=1,
                  previous_drawdown_usd=0.0, current_drawdown_usd=2.0,
                  entries=(_entry(quality_score=0.0, semantic_match=True),)),
     {"reentry_quality_term": 0.01, "churn_penalty": -0.0025,
      "drawdown_penalty": -0.003, "invalid_action_penalty": -0.05, "total": -0.0455}),

    # S707: 25 invalid => -1.25
    ("S707", _ctx(invalid_action_count=25),
     {"invalid_action_penalty": -1.25, "total": -1.25}),

    # S708: 200 invalid => -10.0
    ("S708", _ctx(invalid_action_count=200),
     {"invalid_action_penalty": -10.0, "total": -10.0}),

    # S709: 1000 invalid => -50.0 (no clip!)
    ("S709", _ctx(invalid_action_count=1000),
     {"invalid_action_penalty": -50.0, "total": -50.0}),

    # S710: 1 invalid + DD decrease (no penalty) => total = -0.05
    ("S710", _ctx(invalid_action_count=1, previous_drawdown_usd=10.0, current_drawdown_usd=5.0),
     {"invalid_action_penalty": -0.05, "drawdown_penalty": 0.0, "total": -0.05}),

    # S711: 1 invalid (-0.05) + 1 close (match) + 1 entry (match, q=0)
    #   close_quality=0.01, reentry=0+0.01=0.01
    #   churn: -0.0025 (close manual) -0.0025 (entry) = -0.005
    #   total = 0.01 + 0.01 - 0.005 - 0.05 = -0.035
    ("S711", _ctx(invalid_action_count=1,
                  closes=(_close(semantic_match=True, hold_bars=50),),
                  entries=(_entry(quality_score=0.0, semantic_match=True),)),
     {"close_quality_term": 0.01, "reentry_quality_term": 0.01,
      "churn_penalty": -0.005, "invalid_action_penalty": -0.05, "total": -0.035}),

    # S712: 12 invalid => -0.60
    ("S712", _ctx(invalid_action_count=12),
     {"invalid_action_penalty": -0.60, "total": -0.60}),

    # S713: 0 invalid + DD increase=0 => all zero
    ("S713", _ctx(invalid_action_count=0, previous_drawdown_usd=0.0, current_drawdown_usd=0.0),
     {"invalid_action_penalty": 0.0, "drawdown_penalty": 0.0, "total": 0.0}),

    # S714: 1 invalid + close (auto_target, match, hold=10)
    #   close_quality: +0.01 (match) -0.004 (auto_target) = 0.006
    #   churn: -0.00125 (auto*0.5) = -0.00125
    #   total = 0.006 - 0.00125 - 0.05 = -0.04525
    ("S714", _ctx(invalid_action_count=1,
                  closes=(_close(semantic_match=True, hold_bars=10,
                                 was_auto_exit=True, exit_reason="auto_target"),)),
     {"close_quality_term": 0.006, "churn_penalty": -0.00125,
      "invalid_action_penalty": -0.05, "total": -0.04525}),

    # S715: 4 invalid (-0.20) + realized -$3 (-0.03) => total=-0.23
    ("S715", _ctx(invalid_action_count=4, realized_pnl_usd=-3.0),
     {"realized_pnl_term": -0.03, "invalid_action_penalty": -0.20, "total": -0.23}),

    # S716: 1 invalid + helpful hedge entry (q=0, semantic match)
    #   reentry: 0+0.01=0.01, hedge=+0.015, churn=-0.0025
    #   total = 0.01 + 0.015 - 0.0025 - 0.05 = -0.0275
    ("S716", _ctx(invalid_action_count=1,
                  entries=(_entry(quality_score=0.0, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True),)),
     {"reentry_quality_term": 0.01, "hedge_quality_term": 0.015,
      "churn_penalty": -0.0025, "invalid_action_penalty": -0.05, "total": -0.0275}),

    # S717: 2 invalid + harmful hedge entry (q=-2.0, semantic mismatch)
    #   reentry: -clip(2*0.0004,0.08)=-0.0008, -0.005 (mismatch*0.5) => -0.0058
    #   hedge: -0.01
    #   churn: -0.0025
    #   total = -0.0058 - 0.01 - 0.0025 - 0.10 = -0.1183
    ("S717", _ctx(invalid_action_count=2,
                  entries=(_entry(quality_score=-2.0, semantic_match=False,
                                  is_hedge=True, hedge_helpful=False),)),
     {"reentry_quality_term": -0.0058, "hedge_quality_term": -0.01,
      "churn_penalty": -0.0025, "invalid_action_penalty": -0.10, "total": -0.1183}),

    # S718: 30 invalid => -1.50
    ("S718", _ctx(invalid_action_count=30),
     {"invalid_action_penalty": -1.50, "total": -1.50}),

    # S719: 11 invalid => -0.55
    ("S719", _ctx(invalid_action_count=11),
     {"invalid_action_penalty": -0.55, "total": -0.55}),

    # S720: 1 invalid + 2 entries (both quality=0, match)
    #   reentry: (0+0.01)*2 = 0.02
    #   churn: -0.0025*2 = -0.005
    #   total = 0.02 - 0.005 - 0.05 = -0.035
    ("S720", _ctx(invalid_action_count=1,
                  entries=(_entry(quality_score=0.0, semantic_match=True),
                           _entry(slot_id=2, quality_score=0.0, semantic_match=True))),
     {"reentry_quality_term": 0.02, "churn_penalty": -0.005,
      "invalid_action_penalty": -0.05, "total": -0.035}),

    # =========================================================================
    # FULL INTEGRATION SCENARIOS (S721 - S800)
    # =========================================================================

    # S721: Idle step - no trades, no drawdown, no invalid => all zeros
    ("S721", _ctx(),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.0}),

    # S722: Good manual close - realized +$5, semantic match, hold_bars=50
    #   realized: 5*0.01=0.05
    #   close_quality: +0.01 (match)
    #   churn: -0.0025 (manual close)
    #   total = 0.05 + 0.01 - 0.0025 = 0.0575
    ("S722", _ctx(realized_pnl_usd=5.0,
                  closes=(_close(semantic_match=True, hold_bars=50),)),
     {"realized_pnl_term": 0.05, "floating_quality_term": 0.0,
      "close_quality_term": 0.01, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0575}),

    # S723: Bad auto stop - realized -$10, semantic mismatch, auto_stop, hold_bars=3
    #   realized: -10*0.01=-0.10
    #   close_quality: -0.01 (mismatch) -0.015 (auto_stop) = -0.025
    #   churn: -0.00125 (auto*0.5) -0.005 (quick, hold<5) = -0.00625
    #   total = -0.10 - 0.025 - 0.00625 = -0.13125
    ("S723", _ctx(realized_pnl_usd=-10.0,
                  closes=(_close(semantic_mismatch=True, hold_bars=3,
                                 was_auto_exit=True, exit_reason="auto_stop"),)),
     {"realized_pnl_term": -0.10, "floating_quality_term": 0.0,
      "close_quality_term": -0.025, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.00625, "invalid_action_penalty": 0.0, "total": -0.13125}),

    # S724: Good entry - quality=2.0, semantic match, no hedge
    #   reentry: clip(2.0*0.008, 0.03)=clip(0.016, 0.03)=0.016 + 0.01 = 0.026
    #   churn: -0.0025
    #   total = 0.026 - 0.0025 = 0.0235
    ("S724", _ctx(entries=(_entry(quality_score=2.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.026,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0235}),

    # S725: Entry into no_edge - quality=0.5, semantic mismatch, no_edge
    #   reentry: clip(0.5*0.008, 0.03)=0.004 - 0.005 (mismatch*0.5) - 0.025 (no_edge) = -0.026
    #   churn: -0.0025
    #   total = -0.026 - 0.0025 = -0.0285
    ("S725", _ctx(entries=(_entry(quality_score=0.5, semantic_match=False,
                                  semantic_target_is_no_edge=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": -0.026,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0285}),

    # S726: Helpful hedge entry - quality=1.0, semantic match, hedge helpful
    #   reentry: clip(1.0*0.008, 0.03)=0.008 + 0.01 = 0.018
    #   hedge: +0.015
    #   churn: -0.0025
    #   total = 0.018 + 0.015 - 0.0025 = 0.0305
    ("S726", _ctx(entries=(_entry(quality_score=1.0, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.018,
      "hedge_quality_term": 0.015, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0305}),

    # S727: Quick scalp - entry + close same step, PnL +$2, hold_bars=2
    #   Entry: quality=0, semantic match => reentry=0+0.01=0.01
    #   Close: semantic match, hold_bars=2, manual close
    #   realized: 2*0.01=0.02
    #   close_quality: +0.01 (match)
    #   churn: -0.0025 (manual close) -0.0025 (entry) -0.005 (quick close hold<5) = -0.01
    #   total = 0.02 + 0.01 + 0.01 - 0.01 = 0.03
    ("S727", _ctx(realized_pnl_usd=2.0,
                  entries=(_entry(quality_score=0.0, semantic_match=True),),
                  closes=(_close(semantic_match=True, hold_bars=2),)),
     {"realized_pnl_term": 0.02, "floating_quality_term": 0.0,
      "close_quality_term": 0.01, "reentry_quality_term": 0.01,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.01, "invalid_action_penalty": 0.0, "total": 0.03}),

    # S728: Double stop-out - 2 auto stops, both -$14 each (total -$28 realized),
    #   both mismatch, hold_bars=50 (not quick), DD increase $28
    #   realized: -28*0.01=-0.28
    #   close_quality: (-0.01 -0.015)*2 = -0.05
    #   churn: (-0.00125)*2 = -0.0025  (auto*0.5 each, hold>=5 so no quick)
    #   DD: -(28*0.0015) = -0.042
    #   total = -0.28 - 0.05 - 0.0025 - 0.042 = -0.3745
    ("S728", _ctx(realized_pnl_usd=-28.0,
                  previous_drawdown_usd=0.0, current_drawdown_usd=28.0,
                  closes=(_close(slot_id=1, semantic_mismatch=True, hold_bars=50,
                                 was_auto_exit=True, exit_reason="auto_stop"),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=50,
                                 was_auto_exit=True, exit_reason="auto_stop"))),
     {"realized_pnl_term": -0.28, "floating_quality_term": 0.0,
      "close_quality_term": -0.05, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": -0.042,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.3745}),

    # S729: Maximum reward step - large win + match + good entry + hedge helpful + no DD
    #   realized +$50 => clip(0.5, 0.5)=0.5
    #   float +$32 => clip(0.08, 0.08)=0.08
    #   close: semantic match, hold=100 => close_quality=+0.01, churn=-0.0025
    #   entry: quality=3.75 => clip(3.75*0.008,0.03)=clip(0.03,0.03)=0.03+0.01=0.04
    #          hedge helpful => +0.015
    #   churn: -0.0025 (close manual) -0.0025 (entry) = -0.005
    #   total = 0.5 + 0.08 + 0.01 + 0.04 + 0.015 + 0 - 0.005 + 0 = 0.64
    ("S729", _ctx(realized_pnl_usd=50.0, delta_unrealized_usd=32.0,
                  closes=(_close(semantic_match=True, hold_bars=100),),
                  entries=(_entry(quality_score=3.75, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True),)),
     {"realized_pnl_term": 0.5, "floating_quality_term": 0.08,
      "close_quality_term": 0.01, "reentry_quality_term": 0.04,
      "hedge_quality_term": 0.015, "drawdown_penalty": 0.0,
      "churn_penalty": -0.005, "invalid_action_penalty": 0.0, "total": 0.64}),

    # S730: Maximum penalty step
    #   realized -$50 => clip(-0.5, 0.5) = -0.5
    #   float -$32 => clip(-0.08, 0.08) = -0.08
    #   close: mismatch, auto_stop, hold=1 => close_quality=-0.01-0.015=-0.025
    #     churn from close: -0.00125 (auto*0.5) -0.005 (quick) = -0.00625
    #   entry: quality=-200 => -clip(200*0.0004,0.08)=-0.08
    #     semantic mismatch => -0.005
    #     no_edge => -0.025
    #     reentry = -0.08-0.005-0.025 = -0.11
    #     hedge harmful => -0.01
    #     churn: -0.0025
    #   churn total: -0.00625 -0.0025 = -0.00875
    #   DD increase=100 => clip(-0.08)
    #   invalid=10 => -0.50
    #   total = -0.5 -0.08 -0.025 -0.11 -0.01 -0.08 -0.00875 -0.50 = -1.31375
    ("S730", _ctx(realized_pnl_usd=-50.0, delta_unrealized_usd=-32.0,
                  previous_drawdown_usd=0.0, current_drawdown_usd=100.0,
                  invalid_action_count=10,
                  closes=(_close(semantic_mismatch=True, hold_bars=1,
                                 was_auto_exit=True, exit_reason="auto_stop"),),
                  entries=(_entry(quality_score=-200.0, semantic_match=False,
                                  semantic_target_is_no_edge=True,
                                  is_hedge=True, hedge_helpful=False),)),
     {"realized_pnl_term": -0.5, "floating_quality_term": -0.08,
      "close_quality_term": -0.025, "reentry_quality_term": -0.11,
      "hedge_quality_term": -0.01, "drawdown_penalty": -0.08,
      "churn_penalty": -0.00875, "invalid_action_penalty": -0.50, "total": -1.31375}),

    # --- Profit factor exploration (S731-S740) ---

    # S731: Small win, no events - realized +$1
    #   realized=0.01, total=0.01
    ("S731", _ctx(realized_pnl_usd=1.0),
     {"realized_pnl_term": 0.01, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.01}),

    # S732: Small loss - realized -$1
    ("S732", _ctx(realized_pnl_usd=-1.0),
     {"realized_pnl_term": -0.01, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": -0.01}),

    # S733: Medium win +$15 with manual close match
    #   realized=0.15, close_quality=0.01, churn=-0.0025
    #   total = 0.15 + 0.01 - 0.0025 = 0.1575
    ("S733", _ctx(realized_pnl_usd=15.0,
                  closes=(_close(semantic_match=True, hold_bars=50),)),
     {"realized_pnl_term": 0.15, "floating_quality_term": 0.0,
      "close_quality_term": 0.01, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.1575}),

    # S734: Medium loss -$15 with auto_stop mismatch hold=10
    #   realized=-0.15, close_quality=-0.01-0.015=-0.025
    #   churn: -0.00125 (auto*0.5)
    #   total = -0.15 - 0.025 - 0.00125 = -0.17625
    ("S734", _ctx(realized_pnl_usd=-15.0,
                  closes=(_close(semantic_mismatch=True, hold_bars=10,
                                 was_auto_exit=True, exit_reason="auto_stop"),)),
     {"realized_pnl_term": -0.15, "floating_quality_term": 0.0,
      "close_quality_term": -0.025, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.00125, "invalid_action_penalty": 0.0, "total": -0.17625}),

    # S735: Large win +$50 clipped with float +$10
    #   realized=clip(0.5,0.5)=0.5, float=clip(0.025,0.08)=0.025
    #   total=0.525
    ("S735", _ctx(realized_pnl_usd=50.0, delta_unrealized_usd=10.0),
     {"realized_pnl_term": 0.5, "floating_quality_term": 0.025,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.525}),

    # S736: Large loss -$50 clipped with float -$10
    #   realized=-0.5, float=-0.025
    #   total=-0.525
    ("S736", _ctx(realized_pnl_usd=-50.0, delta_unrealized_usd=-10.0),
     {"realized_pnl_term": -0.5, "floating_quality_term": -0.025,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": -0.525}),

    # S737: Breakeven close with match
    #   realized=0, close_quality=0.01, churn=-0.0025
    #   total=0.0075
    ("S737", _ctx(realized_pnl_usd=0.0,
                  closes=(_close(semantic_match=True, hold_bars=50),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.01, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0075}),

    # S738: realized +$25 (0.25) + DD increase=10 (-0.015)
    #   total = 0.25 - 0.015 = 0.235
    ("S738", _ctx(realized_pnl_usd=25.0, previous_drawdown_usd=0.0, current_drawdown_usd=10.0),
     {"realized_pnl_term": 0.25, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": -0.015,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.235}),

    # S739: Two close wins: +$3 each, both match, hold=20, manual
    #   realized=6*0.01=0.06
    #   close_quality=0.01+0.01=0.02
    #   churn=-0.0025*2=-0.005
    #   total=0.06+0.02-0.005=0.075
    ("S739", _ctx(realized_pnl_usd=6.0,
                  closes=(_close(slot_id=1, semantic_match=True, hold_bars=20),
                          _close(slot_id=2, semantic_match=True, hold_bars=20))),
     {"realized_pnl_term": 0.06, "floating_quality_term": 0.0,
      "close_quality_term": 0.02, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.005, "invalid_action_penalty": 0.0, "total": 0.075}),

    # S740: Win $8 + loss $5 net $3 with 2 closes (1 match, 1 mismatch)
    #   realized=3*0.01=0.03
    #   close_quality: +0.01 (match) -0.01 (mismatch) = 0.0
    #   churn: -0.0025*2 = -0.005 (both manual, hold>=5)
    #   total = 0.03 + 0 - 0.005 = 0.025
    ("S740", _ctx(realized_pnl_usd=3.0,
                  closes=(_close(slot_id=1, semantic_match=True, hold_bars=20),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=20))),
     {"realized_pnl_term": 0.03, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.005, "invalid_action_penalty": 0.0, "total": 0.025}),

    # --- Drawdown recovery scenarios (S741-S760) ---

    # S741: Recovery from DD, no events
    #   prev=20, curr=15 => decrease, penalty=0, total=0
    ("S741", _ctx(previous_drawdown_usd=20.0, current_drawdown_usd=15.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.0}),

    # S742: Recovery + good entry
    #   prev=30, curr=25 => DD penalty=0
    #   entry: q=1.5, match => clip(1.5*0.008,0.03)=0.012+0.01=0.022
    #   churn=-0.0025
    #   total = 0.022 - 0.0025 = 0.0195
    ("S742", _ctx(previous_drawdown_usd=30.0, current_drawdown_usd=25.0,
                  entries=(_entry(quality_score=1.5, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.022,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0195}),

    # S743: Recovery + realized profit
    #   prev=50, curr=40, realized +$10 => 0.1
    #   DD penalty=0
    #   total = 0.1
    ("S743", _ctx(realized_pnl_usd=10.0, previous_drawdown_usd=50.0, current_drawdown_usd=40.0),
     {"realized_pnl_term": 0.1, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.1}),

    # S744: Recovery + close match + float positive
    #   prev=40, curr=35, realized +$5 (0.05), float +$4 (0.01)
    #   close match hold=30 => close_quality=0.01, churn=-0.0025
    #   total = 0.05 + 0.01 + 0.01 - 0.0025 = 0.0675
    ("S744", _ctx(realized_pnl_usd=5.0, delta_unrealized_usd=4.0,
                  previous_drawdown_usd=40.0, current_drawdown_usd=35.0,
                  closes=(_close(semantic_match=True, hold_bars=30),)),
     {"realized_pnl_term": 0.05, "floating_quality_term": 0.01,
      "close_quality_term": 0.01, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0675}),

    # S745: Full recovery from deep DD + big win
    #   prev=100, curr=0, realized +$50 => clip 0.5
    #   total = 0.5
    ("S745", _ctx(realized_pnl_usd=50.0, previous_drawdown_usd=100.0, current_drawdown_usd=0.0),
     {"realized_pnl_term": 0.5, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.5}),

    # S746: Recovery but new entry with poor quality
    #   prev=25, curr=20 => DD=0
    #   entry: q=-5, mismatch => reentry=-clip(5*0.0004,0.08)=-0.002 -0.005=-0.007
    #   churn=-0.0025
    #   total = -0.007 - 0.0025 = -0.0095
    ("S746", _ctx(previous_drawdown_usd=25.0, current_drawdown_usd=20.0,
                  entries=(_entry(quality_score=-5.0, semantic_match=False),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": -0.007,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0095}),

    # S747: Partial recovery + new re-entry to DD
    #   prev=30, curr=28 => decrease by 2, DD penalty=0
    #   Positive float +$2 => 0.005
    #   total = 0.005
    ("S747", _ctx(delta_unrealized_usd=2.0,
                  previous_drawdown_usd=30.0, current_drawdown_usd=28.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.005,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.005}),

    # S748: Deep DD, slight worsening + stop out
    #   prev=80, curr=85 => increase=5, DD=-(5*0.0015)=-0.0075
    #   realized=-$7 => -0.07
    #   close: mismatch, auto_stop, hold=20 => close_quality=-0.01-0.015=-0.025
    #   churn: -0.00125 (auto*0.5)
    #   total = -0.07 -0.025 -0.0075 -0.00125 = -0.10375
    ("S748", _ctx(realized_pnl_usd=-7.0,
                  previous_drawdown_usd=80.0, current_drawdown_usd=85.0,
                  closes=(_close(semantic_mismatch=True, hold_bars=20,
                                 was_auto_exit=True, exit_reason="auto_stop"),)),
     {"realized_pnl_term": -0.07, "floating_quality_term": 0.0,
      "close_quality_term": -0.025, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": -0.0075,
      "churn_penalty": -0.00125, "invalid_action_penalty": 0.0, "total": -0.10375}),

    # S749: Recovery + hedge helpful entry
    #   prev=15, curr=10 => DD=0
    #   entry: q=0.5, match, hedge helpful
    #   reentry=clip(0.5*0.008,0.03)=0.004+0.01=0.014
    #   hedge=+0.015
    #   churn=-0.0025
    #   total=0.014+0.015-0.0025=0.0265
    ("S749", _ctx(previous_drawdown_usd=15.0, current_drawdown_usd=10.0,
                  entries=(_entry(quality_score=0.5, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.014,
      "hedge_quality_term": 0.015, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0265}),

    # S750: Recovery scenario with 2 entries (one good, one bad)
    #   prev=40, curr=35 => DD=0
    #   entry1: q=2, match => reentry=0.016+0.01=0.026
    #   entry2: q=-3, mismatch => reentry=-clip(3*0.0004,0.08)=-0.0012 -0.005=-0.0062
    #   total reentry = 0.026 - 0.0062 = 0.0198
    #   churn: -0.0025*2 = -0.005
    #   total = 0.0198 - 0.005 = 0.0148
    ("S750", _ctx(previous_drawdown_usd=40.0, current_drawdown_usd=35.0,
                  entries=(_entry(slot_id=1, quality_score=2.0, semantic_match=True),
                           _entry(slot_id=2, quality_score=-3.0, semantic_match=False))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0198,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.005, "invalid_action_penalty": 0.0, "total": 0.0148}),

    # S751: Recovery with close and float
    #   prev=60, curr=50 => DD=0
    #   realized +$8 (0.08), float +$3 (0.0075)
    #   close: match, hold=40 => close_quality=0.01, churn=-0.0025
    #   total = 0.08 + 0.0075 + 0.01 - 0.0025 = 0.095
    ("S751", _ctx(realized_pnl_usd=8.0, delta_unrealized_usd=3.0,
                  previous_drawdown_usd=60.0, current_drawdown_usd=50.0,
                  closes=(_close(semantic_match=True, hold_bars=40),)),
     {"realized_pnl_term": 0.08, "floating_quality_term": 0.0075,
      "close_quality_term": 0.01, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.095}),

    # S752: Flat in DD, just float improvement
    #   prev=20, curr=20 => DD=0
    #   float +$16 => 16*0.0025=0.04
    #   total = 0.04
    ("S752", _ctx(delta_unrealized_usd=16.0,
                  previous_drawdown_usd=20.0, current_drawdown_usd=20.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.04,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.04}),

    # S753: Recovery but invalid action
    #   prev=10, curr=5 => DD=0
    #   invalid=1 => -0.05
    #   total = -0.05
    ("S753", _ctx(invalid_action_count=1,
                  previous_drawdown_usd=10.0, current_drawdown_usd=5.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": -0.05, "total": -0.05}),

    # S754: Recovery + auto_target close
    #   prev=15, curr=12 => DD=0
    #   realized +$3 (0.03), close: match, auto_target, hold=15
    #   close_quality: +0.01 -0.004 = 0.006
    #   churn: -0.00125 (auto*0.5)
    #   total = 0.03 + 0.006 - 0.00125 = 0.03475
    ("S754", _ctx(realized_pnl_usd=3.0,
                  previous_drawdown_usd=15.0, current_drawdown_usd=12.0,
                  closes=(_close(semantic_match=True, hold_bars=15,
                                 was_auto_exit=True, exit_reason="auto_target"),)),
     {"realized_pnl_term": 0.03, "floating_quality_term": 0.0,
      "close_quality_term": 0.006, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.00125, "invalid_action_penalty": 0.0, "total": 0.03475}),

    # S755: Recovery + harmful hedge
    #   prev=20, curr=18 => DD=0
    #   entry: q=-1, mismatch, hedge harmful
    #   reentry: -clip(1*0.0004,0.08)=-0.0004 -0.005=-0.0054
    #   hedge: -0.01
    #   churn: -0.0025
    #   total = -0.0054 - 0.01 - 0.0025 = -0.0179
    ("S755", _ctx(previous_drawdown_usd=20.0, current_drawdown_usd=18.0,
                  entries=(_entry(quality_score=-1.0, semantic_match=False,
                                  is_hedge=True, hedge_helpful=False),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": -0.0054,
      "hedge_quality_term": -0.01, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0179}),

    # S756: Recovery from near-clip DD
    #   prev=100, curr=50 => decrease, DD=0
    #   realized +$20 (0.2)
    #   total = 0.2
    ("S756", _ctx(realized_pnl_usd=20.0,
                  previous_drawdown_usd=100.0, current_drawdown_usd=50.0),
     {"realized_pnl_term": 0.2, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.2}),

    # S757: Tiny recovery + tiny float
    #   prev=5, curr=4.99 => DD=0
    #   float +$0.5 => 0.5*0.0025=0.00125
    #   total = 0.00125
    ("S757", _ctx(delta_unrealized_usd=0.5,
                  previous_drawdown_usd=5.0, current_drawdown_usd=4.99),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.00125,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.00125}),

    # S758: Recovery + re-entering DD with new entry
    #   prev=30, curr=28 => DD=0 (recovery)
    #   entry: q=3.75, match (reentry at clip) => clip(3.75*0.008,0.03)=0.03+0.01=0.04
    #   churn=-0.0025
    #   total = 0.04 - 0.0025 = 0.0375
    ("S758", _ctx(previous_drawdown_usd=30.0, current_drawdown_usd=28.0,
                  entries=(_entry(quality_score=3.75, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.04,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0375}),

    # S759: Recovery + float negative (slipping back)
    #   prev=50, curr=45 => DD=0
    #   float -$5 => -5*0.0025=-0.0125
    #   total = -0.0125
    ("S759", _ctx(delta_unrealized_usd=-5.0,
                  previous_drawdown_usd=50.0, current_drawdown_usd=45.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": -0.0125,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": -0.0125}),

    # S760: Recovery but new DD from new position (complex: recovery DD=0 but other penalties)
    #   prev=25, curr=20 => DD=0
    #   realized=-$2 (-0.02), 1 close mismatch hold=10, manual
    #   close_quality: -0.01
    #   churn: -0.0025
    #   total = -0.02 - 0.01 - 0.0025 = -0.0325
    ("S760", _ctx(realized_pnl_usd=-2.0,
                  previous_drawdown_usd=25.0, current_drawdown_usd=20.0,
                  closes=(_close(semantic_mismatch=True, hold_bars=10),)),
     {"realized_pnl_term": -0.02, "floating_quality_term": 0.0,
      "close_quality_term": -0.01, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0325}),

    # --- Multi-event steps (S761-S780) ---

    # S761: 2 closes + 1 entry
    #   realized +$4 (0.04)
    #   close1: match, hold=30, manual => cq=+0.01, churn=-0.0025
    #   close2: mismatch, hold=20, manual => cq=-0.01, churn=-0.0025
    #   entry: q=1, match => reentry=0.008+0.01=0.018, churn=-0.0025
    #   close_quality=0.01-0.01=0.0
    #   churn=-0.0025-0.0025-0.0025=-0.0075
    #   total=0.04+0.0+0.018+0-0.0075=0.0505
    ("S761", _ctx(realized_pnl_usd=4.0,
                  closes=(_close(slot_id=1, semantic_match=True, hold_bars=30),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=20)),
                  entries=(_entry(slot_id=3, quality_score=1.0, semantic_match=True),)),
     {"realized_pnl_term": 0.04, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.018,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0075, "invalid_action_penalty": 0.0, "total": 0.0505}),

    # S762: 1 close + 2 entries
    #   realized +$2 (0.02)
    #   close: match, hold=50, manual => cq=+0.01, churn=-0.0025
    #   entry1: q=0.5, match => reentry=0.004+0.01=0.014
    #   entry2: q=1.0, match => reentry=0.008+0.01=0.018
    #   total reentry = 0.014+0.018=0.032
    #   churn: -0.0025 -0.0025 -0.0025 = -0.0075
    #   total = 0.02+0.01+0.032-0.0075 = 0.0545
    ("S762", _ctx(realized_pnl_usd=2.0,
                  closes=(_close(semantic_match=True, hold_bars=50),),
                  entries=(_entry(slot_id=1, quality_score=0.5, semantic_match=True),
                           _entry(slot_id=2, quality_score=1.0, semantic_match=True))),
     {"realized_pnl_term": 0.02, "floating_quality_term": 0.0,
      "close_quality_term": 0.01, "reentry_quality_term": 0.032,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0075, "invalid_action_penalty": 0.0, "total": 0.0545}),

    # S763: 3 closes (1 auto_target + 2 manual) + 2 entries
    #   realized +$10 (0.1)
    #   close1: auto_target, match, hold=15 => cq=+0.01-0.004=0.006, churn=-0.00125
    #   close2: manual, match, hold=25 => cq=+0.01, churn=-0.0025
    #   close3: manual, mismatch, hold=8 => cq=-0.01, churn=-0.0025
    #   close_quality = 0.006+0.01-0.01 = 0.006
    #   entry1: q=2, match => reentry=0.016+0.01=0.026, churn=-0.0025
    #   entry2: q=-1, mismatch => reentry=-0.0004-0.005=-0.0054, churn=-0.0025
    #   reentry = 0.026-0.0054 = 0.0206
    #   churn = -0.00125-0.0025-0.0025-0.0025-0.0025 = -0.01125
    #   total = 0.1+0.006+0.0206-0.01125 = 0.11535
    ("S763", _ctx(realized_pnl_usd=10.0,
                  closes=(_close(slot_id=1, semantic_match=True, hold_bars=15,
                                 was_auto_exit=True, exit_reason="auto_target"),
                          _close(slot_id=2, semantic_match=True, hold_bars=25),
                          _close(slot_id=3, semantic_mismatch=True, hold_bars=8)),
                  entries=(_entry(slot_id=4, quality_score=2.0, semantic_match=True),
                           _entry(slot_id=5, quality_score=-1.0, semantic_match=False))),
     {"realized_pnl_term": 0.1, "floating_quality_term": 0.0,
      "close_quality_term": 0.006, "reentry_quality_term": 0.0206,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.01125, "invalid_action_penalty": 0.0, "total": 0.11535}),

    # S764: 2 entries (one hedge helpful, one normal)
    #   entry1: q=1.0, match, hedge helpful => reentry=0.008+0.01=0.018, hedge=+0.015
    #   entry2: q=0.5, match => reentry=0.004+0.01=0.014
    #   reentry=0.018+0.014=0.032, hedge=0.015
    #   churn=-0.0025*2=-0.005
    #   total=0.032+0.015-0.005=0.042
    ("S764", _ctx(entries=(_entry(slot_id=1, quality_score=1.0, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True),
                           _entry(slot_id=2, quality_score=0.5, semantic_match=True))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.032,
      "hedge_quality_term": 0.015, "drawdown_penalty": 0.0,
      "churn_penalty": -0.005, "invalid_action_penalty": 0.0, "total": 0.042}),

    # S765: 3 entries all with different semantics
    #   entry1: q=1, match => 0.008+0.01=0.018
    #   entry2: q=0, mismatch => 0+(-0.005)=-0.005
    #   entry3: q=-2, match, no_edge => -clip(2*0.0004,0.08)=-0.0008+0.01-0.025=-0.0158
    #   reentry = 0.018-0.005-0.0158=-0.0028
    #   churn=-0.0025*3=-0.0075
    #   total=-0.0028-0.0075=-0.0103
    ("S765", _ctx(entries=(_entry(slot_id=1, quality_score=1.0, semantic_match=True),
                           _entry(slot_id=2, quality_score=0.0, semantic_match=False),
                           _entry(slot_id=3, quality_score=-2.0, semantic_match=True,
                                  semantic_target_is_no_edge=True))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": -0.0028,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0075, "invalid_action_penalty": 0.0, "total": -0.0103}),

    # S766: Close + entry + DD increase + invalid
    #   realized +$1 (0.01)
    #   close: match, hold=10, manual => cq=+0.01, churn=-0.0025
    #   entry: q=0.5, match => reentry=0.004+0.01=0.014, churn=-0.0025
    #   DD: prev=0, curr=5 => -0.0075
    #   invalid=1 => -0.05
    #   churn=-0.0025-0.0025=-0.005
    #   total=0.01+0.01+0.014-0.005-0.0075-0.05=-0.0285
    ("S766", _ctx(realized_pnl_usd=1.0, invalid_action_count=1,
                  previous_drawdown_usd=0.0, current_drawdown_usd=5.0,
                  closes=(_close(semantic_match=True, hold_bars=10),),
                  entries=(_entry(quality_score=0.5, semantic_match=True),)),
     {"realized_pnl_term": 0.01, "floating_quality_term": 0.0,
      "close_quality_term": 0.01, "reentry_quality_term": 0.014,
      "hedge_quality_term": 0.0, "drawdown_penalty": -0.0075,
      "churn_penalty": -0.005, "invalid_action_penalty": -0.05, "total": -0.0285}),

    # S767: 2 closes both auto_target, both match
    #   close1: auto_target, match, hold=30 => cq=+0.01-0.004=0.006, churn=-0.00125
    #   close2: auto_target, match, hold=20 => cq=+0.01-0.004=0.006, churn=-0.00125
    #   close_quality=0.012, churn=-0.0025
    #   total=0.012-0.0025=0.0095
    ("S767", _ctx(closes=(_close(slot_id=1, semantic_match=True, hold_bars=30,
                                 was_auto_exit=True, exit_reason="auto_target"),
                          _close(slot_id=2, semantic_match=True, hold_bars=20,
                                 was_auto_exit=True, exit_reason="auto_target"))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.012, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0095}),

    # S768: 2 entries both hedges (one helpful, one harmful)
    #   entry1: q=0, match, hedge helpful => reentry=0+0.01=0.01, hedge=+0.015
    #   entry2: q=0, mismatch, hedge harmful => reentry=0-0.005=-0.005, hedge=-0.01
    #   reentry=0.01-0.005=0.005, hedge=0.015-0.01=0.005
    #   churn=-0.0025*2=-0.005
    #   total=0.005+0.005-0.005=0.005
    ("S768", _ctx(entries=(_entry(slot_id=1, quality_score=0.0, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True),
                           _entry(slot_id=2, quality_score=0.0, semantic_match=False,
                                  is_hedge=True, hedge_helpful=False))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.005,
      "hedge_quality_term": 0.005, "drawdown_penalty": 0.0,
      "churn_penalty": -0.005, "invalid_action_penalty": 0.0, "total": 0.005}),

    # S769: 3 closes all quick (hold<5), all manual, all mismatch
    #   close_quality: -0.01*3 = -0.03
    #   churn: (-0.0025 -0.005)*3 = -0.0225
    #   total = -0.03 - 0.0225 = -0.0525
    ("S769", _ctx(closes=(_close(slot_id=1, semantic_mismatch=True, hold_bars=2),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=3),
                          _close(slot_id=3, semantic_mismatch=True, hold_bars=4))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": -0.03, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0225, "invalid_action_penalty": 0.0, "total": -0.0525}),

    # S770: 4 entries, mixed quality
    #   e1: q=3.0, match => clip(3*0.008,0.03)=0.024+0.01=0.034
    #   e2: q=0.5, match => 0.004+0.01=0.014
    #   e3: q=-10, mismatch => -clip(10*0.0004,0.08)=-0.004-0.005=-0.009
    #   e4: q=0, match => 0+0.01=0.01
    #   reentry = 0.034+0.014-0.009+0.01 = 0.049
    #   churn = -0.0025*4 = -0.01
    #   total = 0.049-0.01 = 0.039
    ("S770", _ctx(entries=(_entry(slot_id=1, quality_score=3.0, semantic_match=True),
                           _entry(slot_id=2, quality_score=0.5, semantic_match=True),
                           _entry(slot_id=3, quality_score=-10.0, semantic_match=False),
                           _entry(slot_id=4, quality_score=0.0, semantic_match=True))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.049,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.01, "invalid_action_penalty": 0.0, "total": 0.039}),

    # S771: 1 close + 3 entries with everything
    #   realized -$5 (-0.05)
    #   close: mismatch, hold=4 (quick), manual => cq=-0.01, churn=-0.0025-0.005=-0.0075
    #   e1: q=2, match => 0.016+0.01=0.026, churn=-0.0025
    #   e2: q=-5, mismatch, no_edge => -clip(5*0.0004,0.08)=-0.002-0.005-0.025=-0.032, churn=-0.0025
    #   e3: q=0, match, hedge helpful => 0+0.01=0.01, hedge=+0.015, churn=-0.0025
    #   reentry = 0.026-0.032+0.01 = 0.004
    #   hedge = 0.015
    #   churn = -0.0075-0.0025-0.0025-0.0025 = -0.015
    #   total = -0.05-0.01+0.004+0.015-0.015 = -0.056
    ("S771", _ctx(realized_pnl_usd=-5.0,
                  closes=(_close(semantic_mismatch=True, hold_bars=4),),
                  entries=(_entry(slot_id=1, quality_score=2.0, semantic_match=True),
                           _entry(slot_id=2, quality_score=-5.0, semantic_match=False,
                                  semantic_target_is_no_edge=True),
                           _entry(slot_id=3, quality_score=0.0, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True))),
     {"realized_pnl_term": -0.05, "floating_quality_term": 0.0,
      "close_quality_term": -0.01, "reentry_quality_term": 0.004,
      "hedge_quality_term": 0.015, "drawdown_penalty": 0.0,
      "churn_penalty": -0.015, "invalid_action_penalty": 0.0, "total": -0.056}),

    # S772: 2 closes + 2 entries + DD + float
    #   realized +$6 (0.06), float +$4 (0.01)
    #   close1: match, hold=20, manual => cq=+0.01, churn=-0.0025
    #   close2: mismatch, hold=10, auto_stop => cq=-0.01-0.015=-0.025, churn=-0.00125
    #   close_quality = 0.01-0.025 = -0.015
    #   e1: q=1, match => 0.008+0.01=0.018, churn=-0.0025
    #   e2: q=-2, mismatch => -clip(2*0.0004,0.08)=-0.0008-0.005=-0.0058, churn=-0.0025
    #   reentry = 0.018-0.0058 = 0.0122
    #   DD: prev=10, curr=15 => increase=5, penalty=-0.0075
    #   churn = -0.0025-0.00125-0.0025-0.0025 = -0.00875
    #   total = 0.06+0.01-0.015+0.0122+0-0.0075-0.00875 = 0.05095
    ("S772", _ctx(realized_pnl_usd=6.0, delta_unrealized_usd=4.0,
                  previous_drawdown_usd=10.0, current_drawdown_usd=15.0,
                  closes=(_close(slot_id=1, semantic_match=True, hold_bars=20),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=10,
                                 was_auto_exit=True, exit_reason="auto_stop")),
                  entries=(_entry(slot_id=3, quality_score=1.0, semantic_match=True),
                           _entry(slot_id=4, quality_score=-2.0, semantic_match=False))),
     {"realized_pnl_term": 0.06, "floating_quality_term": 0.01,
      "close_quality_term": -0.015, "reentry_quality_term": 0.0122,
      "hedge_quality_term": 0.0, "drawdown_penalty": -0.0075,
      "churn_penalty": -0.00875, "invalid_action_penalty": 0.0, "total": 0.05095}),

    # S773: 5 closes all manual, no semantics
    #   (no match/mismatch flags) close_quality=0 each
    #   churn: -0.0025*5 = -0.0125
    #   total = -0.0125
    ("S773", _ctx(closes=(_close(slot_id=1, hold_bars=50),
                          _close(slot_id=2, hold_bars=50),
                          _close(slot_id=3, hold_bars=50),
                          _close(slot_id=4, hold_bars=50),
                          _close(slot_id=5, hold_bars=50))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0125, "invalid_action_penalty": 0.0, "total": -0.0125}),

    # S774: 5 entries all match, quality=0
    #   reentry: (0+0.01)*5 = 0.05
    #   churn: -0.0025*5 = -0.0125
    #   total = 0.05-0.0125 = 0.0375
    ("S774", _ctx(entries=(_entry(slot_id=1, quality_score=0.0, semantic_match=True),
                           _entry(slot_id=2, quality_score=0.0, semantic_match=True),
                           _entry(slot_id=3, quality_score=0.0, semantic_match=True),
                           _entry(slot_id=4, quality_score=0.0, semantic_match=True),
                           _entry(slot_id=5, quality_score=0.0, semantic_match=True))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.05,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0125, "invalid_action_penalty": 0.0, "total": 0.0375}),

    # S775: Close auto_target (match) + close auto_stop (mismatch) same step
    #   close1: auto_target, match, hold=10 => cq=+0.01-0.004=0.006, churn=-0.00125
    #   close2: auto_stop, mismatch, hold=3 => cq=-0.01-0.015=-0.025, churn=-0.00125-0.005=-0.00625
    #   close_quality=0.006-0.025=-0.019
    #   churn=-0.00125-0.00625=-0.0075
    #   total=-0.019-0.0075=-0.0265
    ("S775", _ctx(closes=(_close(slot_id=1, semantic_match=True, hold_bars=10,
                                 was_auto_exit=True, exit_reason="auto_target"),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=3,
                                 was_auto_exit=True, exit_reason="auto_stop"))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": -0.019, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0075, "invalid_action_penalty": 0.0, "total": -0.0265}),

    # S776: 10 entries + 10 closes in one step
    #   10 closes: all manual, no semantics, hold=50 => cq=0, churn=-0.0025*10=-0.025
    #   10 entries: all q=0, match => reentry=(0+0.01)*10=0.1, churn=-0.0025*10=-0.025
    #   total churn = -0.025-0.025 = -0.05
    #   total = 0.1-0.05 = 0.05
    ("S776", _ctx(closes=tuple(_close(slot_id=i, hold_bars=50) for i in range(1, 11)),
                  entries=tuple(_entry(slot_id=i+10, quality_score=0.0, semantic_match=True)
                                for i in range(1, 11))),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.1,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.05, "invalid_action_penalty": 0.0, "total": 0.05}),

    # S777: 3 closes + 3 entries + DD + invalid + float
    #   realized +$3 (0.03), float -$2 (-0.005)
    #   close1: match, hold=10, manual => cq=+0.01, churn=-0.0025
    #   close2: mismatch, hold=4 (quick), manual => cq=-0.01, churn=-0.0025-0.005=-0.0075
    #   close3: match, hold=50, auto_target => cq=+0.01-0.004=0.006, churn=-0.00125
    #   close_quality = 0.01-0.01+0.006 = 0.006
    #   e1: q=1, match => 0.008+0.01=0.018, churn=-0.0025
    #   e2: q=0, mismatch => 0-0.005=-0.005, churn=-0.0025
    #   e3: q=-1, match => -0.0004+0.01=0.0096, churn=-0.0025
    #   reentry = 0.018-0.005+0.0096 = 0.0226
    #   DD: prev=5, curr=8 => increase=3, penalty=-0.0045
    #   invalid=2 => -0.10
    #   churn = -0.0025-0.0075-0.00125-0.0025-0.0025-0.0025 = -0.01875
    #   total = 0.03-0.005+0.006+0.0226+0-0.0045-0.01875-0.10 = -0.06965
    ("S777", _ctx(realized_pnl_usd=3.0, delta_unrealized_usd=-2.0,
                  previous_drawdown_usd=5.0, current_drawdown_usd=8.0,
                  invalid_action_count=2,
                  closes=(_close(slot_id=1, semantic_match=True, hold_bars=10),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=4),
                          _close(slot_id=3, semantic_match=True, hold_bars=50,
                                 was_auto_exit=True, exit_reason="auto_target")),
                  entries=(_entry(slot_id=4, quality_score=1.0, semantic_match=True),
                           _entry(slot_id=5, quality_score=0.0, semantic_match=False),
                           _entry(slot_id=6, quality_score=-1.0, semantic_match=True))),
     {"realized_pnl_term": 0.03, "floating_quality_term": -0.005,
      "close_quality_term": 0.006, "reentry_quality_term": 0.0226,
      "hedge_quality_term": 0.0, "drawdown_penalty": -0.0045,
      "churn_penalty": -0.01875, "invalid_action_penalty": -0.10, "total": -0.06965}),

    # S778: 2 closes (both quick auto_stop) + 1 hedge entry
    #   close1: auto_stop, mismatch, hold=1 => cq=-0.01-0.015=-0.025, churn=-0.00125-0.005=-0.00625
    #   close2: auto_stop, mismatch, hold=2 => cq=-0.01-0.015=-0.025, churn=-0.00125-0.005=-0.00625
    #   close_quality=-0.05
    #   entry: q=0, match, hedge harmful => reentry=0+0.01=0.01, hedge=-0.01, churn=-0.0025
    #   churn = -0.00625-0.00625-0.0025 = -0.015
    #   total = -0.05+0.01-0.01-0.015 = -0.065
    ("S778", _ctx(closes=(_close(slot_id=1, semantic_mismatch=True, hold_bars=1,
                                 was_auto_exit=True, exit_reason="auto_stop"),
                          _close(slot_id=2, semantic_mismatch=True, hold_bars=2,
                                 was_auto_exit=True, exit_reason="auto_stop")),
                  entries=(_entry(slot_id=3, quality_score=0.0, semantic_match=True,
                                  is_hedge=True, hedge_helpful=False),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": -0.05, "reentry_quality_term": 0.01,
      "hedge_quality_term": -0.01, "drawdown_penalty": 0.0,
      "churn_penalty": -0.015, "invalid_action_penalty": 0.0, "total": -0.065}),

    # S779: Only float, large positive clipped
    #   float +$100 => clip(100*0.0025, 0.08) = clip(0.25, 0.08) = 0.08
    #   total = 0.08
    ("S779", _ctx(delta_unrealized_usd=100.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.08,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.08}),

    # S780: Only float, large negative clipped
    #   float -$100 => clip(-0.25, 0.08) = -0.08
    #   total = -0.08
    ("S780", _ctx(delta_unrealized_usd=-100.0),
     {"realized_pnl_term": 0.0, "floating_quality_term": -0.08,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": -0.08}),

    # --- Edge cases and adversarial scenarios (S781-S800) ---

    # S781: All terms cancel to exactly 0.0
    #   realized +$5 (0.05), 1 invalid (-0.05)
    #   total = 0.05-0.05 = 0.0
    ("S781", _ctx(realized_pnl_usd=5.0, invalid_action_count=1),
     {"realized_pnl_term": 0.05, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": -0.05, "total": 0.0}),

    # S782: PnL=+$50 exactly at clip + DD at clip
    #   realized=clip(0.5,0.5)=0.5, DD increase=100 => clip -0.08
    #   total = 0.5-0.08 = 0.42
    ("S782", _ctx(realized_pnl_usd=50.0,
                  previous_drawdown_usd=0.0, current_drawdown_usd=100.0),
     {"realized_pnl_term": 0.5, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": -0.08,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.42}),

    # S783: Float epsilon positive (1e-10)
    #   float: 1e-10 * 0.0025 = 2.5e-13, within clip
    #   total = 2.5e-13
    ("S783", _ctx(delta_unrealized_usd=1e-10),
     {"realized_pnl_term": 0.0, "floating_quality_term": 2.5e-13,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 2.5e-13}),

    # S784: Float epsilon negative (-1e-10)
    #   float: -1e-10 * 0.0025 = -2.5e-13
    #   total = -2.5e-13
    ("S784", _ctx(delta_unrealized_usd=-1e-10),
     {"realized_pnl_term": 0.0, "floating_quality_term": -2.5e-13,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": -2.5e-13}),

    # S785: CloseFeedback with semantic_match=True AND semantic_mismatch=True simultaneously
    #   close_quality: +0.01 (match) -0.01 (mismatch) = 0.0
    #   churn: -0.0025 (manual)
    #   total = -0.0025
    ("S785", _ctx(closes=(_close(semantic_match=True, semantic_mismatch=True, hold_bars=50),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0025}),

    # S786: Entry with quality_score=0.0 exactly (boundary of >= 0 branch)
    #   quality>=0, so: clip(0*0.008,0.03)=0.0, +0.01 (match) => 0.01
    #   churn=-0.0025
    #   total = 0.01-0.0025 = 0.0075
    ("S786", _ctx(entries=(_entry(quality_score=0.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.01,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0075}),

    # S787: Entry with quality_score=-0.0 (negative zero)
    #   In Python, -0.0 >= 0.0 is True, so takes positive branch
    #   clip(-0.0*0.008,0.03)=clip(0.0,0.03)=0.0, +0.01 => 0.01
    #   churn=-0.0025
    #   total = 0.01-0.0025 = 0.0075
    ("S787", _ctx(entries=(_entry(quality_score=-0.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.01,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0075}),

    # S788: Invalid count = 0 vs 1 boundary (0 case - covered, here just validate 0)
    ("S788", _ctx(invalid_action_count=0),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.0}),

    # S789: hold_bars = 4 (quick close boundary - TRIGGERS penalty)
    #   close: no semantics, hold=4, manual => quick_close (hold<5)
    #   churn: -0.0025 -0.005 = -0.0075
    #   total = -0.0075
    ("S789", _ctx(closes=(_close(hold_bars=4),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0075, "invalid_action_penalty": 0.0, "total": -0.0075}),

    # S790: hold_bars = 5 (quick close boundary - does NOT trigger)
    #   close: no semantics, hold=5, manual => hold>=5, no quick penalty
    #   churn: -0.0025
    #   total = -0.0025
    ("S790", _ctx(closes=(_close(hold_bars=5),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0025}),

    # S791: quality_score at exact positive clip boundary
    #   clip boundary: score*0.008 = 0.03 => score=3.75
    #   reentry=clip(3.75*0.008,0.03)=clip(0.03,0.03)=0.03+0.01=0.04
    #   churn=-0.0025
    #   total=0.04-0.0025=0.0375
    ("S791", _ctx(entries=(_entry(quality_score=3.75, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.04,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0375}),

    # S792: quality_score just above positive clip boundary
    #   score=4.0 => 4*0.008=0.032 > 0.03 => clipped to 0.03+0.01=0.04
    #   churn=-0.0025
    #   total=0.04-0.0025=0.0375
    ("S792", _ctx(entries=(_entry(quality_score=4.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.04,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0375}),

    # S793: quality_score just below positive clip boundary
    #   score=3.5 => 3.5*0.008=0.028 < 0.03 => 0.028+0.01=0.038
    #   churn=-0.0025
    #   total=0.038-0.0025=0.0355
    ("S793", _ctx(entries=(_entry(quality_score=3.5, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.038,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": 0.0355}),

    # S794: Negative quality at exact clip: abs(q)*0.0004=0.08 => q=-200
    #   reentry: -clip(200*0.0004,0.08)=-0.08, +0.01 (match) => -0.07
    #   churn=-0.0025
    #   total=-0.07-0.0025=-0.0725
    ("S794", _ctx(entries=(_entry(quality_score=-200.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": -0.07,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0725}),

    # S795: Negative quality above clip: q=-300
    #   abs(-300)*0.0004=0.12 > 0.08 => clipped to 0.08
    #   reentry: -0.08+0.01=-0.07
    #   churn=-0.0025
    #   total=-0.07-0.0025=-0.0725
    ("S795", _ctx(entries=(_entry(quality_score=-300.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": -0.07,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0725}),

    # S796: Negative quality below clip: q=-100
    #   100*0.0004=0.04 < 0.08 => -0.04, +0.01 => -0.03
    #   churn=-0.0025
    #   total=-0.03-0.0025=-0.0325
    ("S796", _ctx(entries=(_entry(quality_score=-100.0, semantic_match=True),)),
     {"realized_pnl_term": 0.0, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": -0.03,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": -0.0025, "invalid_action_penalty": 0.0, "total": -0.0325}),

    # S797: Realized PnL exactly at positive clip: 50*0.01=0.5
    #   PnL=$50 => 0.5 exactly, + PnL=$51 would clip, let's test $50
    #   total = 0.5
    ("S797", _ctx(realized_pnl_usd=50.0),
     {"realized_pnl_term": 0.5, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.5}),

    # S798: Realized PnL just above clip: $51 => 0.51 > 0.5, clipped to 0.5
    ("S798", _ctx(realized_pnl_usd=51.0),
     {"realized_pnl_term": 0.5, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": 0.5}),

    # S799: Realized PnL at negative clip: -$50 => -0.5 exactly at clip
    ("S799", _ctx(realized_pnl_usd=-50.0),
     {"realized_pnl_term": -0.5, "floating_quality_term": 0.0,
      "close_quality_term": 0.0, "reentry_quality_term": 0.0,
      "hedge_quality_term": 0.0, "drawdown_penalty": 0.0,
      "churn_penalty": 0.0, "invalid_action_penalty": 0.0, "total": -0.5}),

    # S800: Kitchen sink - everything nonzero, validate total precision
    #   realized +$12 => 12*0.01=0.12
    #   float -$6 => -6*0.0025=-0.015
    #   close: match, hold=4 (quick), auto_target
    #     cq: +0.01 -0.004 = 0.006
    #     churn: -0.00125 (auto*0.5) -0.005 (quick) = -0.00625
    #   entry: q=2.5, match, hedge helpful
    #     reentry: clip(2.5*0.008,0.03)=clip(0.02,0.03)=0.02+0.01=0.03
    #     hedge: +0.015
    #     churn: -0.0025
    #   DD: prev=3, curr=7 => increase=4, penalty=-(4*0.0015)=-0.006
    #   invalid=1 => -0.05
    #   churn total = -0.00625 -0.0025 = -0.00875
    #   total = 0.12 - 0.015 + 0.006 + 0.03 + 0.015 - 0.006 - 0.00875 - 0.05
    #         = 0.12 - 0.015 + 0.006 + 0.03 + 0.015 - 0.006 - 0.00875 - 0.05
    #         = 0.09125
    ("S800", _ctx(realized_pnl_usd=12.0, delta_unrealized_usd=-6.0,
                  previous_drawdown_usd=3.0, current_drawdown_usd=7.0,
                  invalid_action_count=1,
                  closes=(_close(semantic_match=True, hold_bars=4,
                                 was_auto_exit=True, exit_reason="auto_target"),),
                  entries=(_entry(quality_score=2.5, semantic_match=True,
                                  is_hedge=True, hedge_helpful=True),)),
     {"realized_pnl_term": 0.12, "floating_quality_term": -0.015,
      "close_quality_term": 0.006, "reentry_quality_term": 0.03,
      "hedge_quality_term": 0.015, "drawdown_penalty": -0.006,
      "churn_penalty": -0.00875, "invalid_action_penalty": -0.05, "total": 0.09125})
]


@pytest.mark.parametrize("scenario_id,context,expected", ALL_SCENARIOS, ids=lambda x: x if isinstance(x, str) else "")
def test_reward_v1(scenario_id, context, expected):
    result = reward.compute(context)
    for field_name, expected_value in expected.items():
        actual = getattr(result, field_name)
        assert actual == pytest.approx(expected_value, abs=1e-9), (
            f"[{scenario_id}] {field_name}: expected {expected_value}, got {actual}"
        )


def test_short_winner_capture_scale_reduces_capture_shaping_only_for_short_winners():
    capture_reward = RewardV1(
        RewardV1Config(
            winner_target_capture_bonus_scale=0.16,
            winner_target_capture_bonus_clip=1.0,
            low_target_capture_penalty_scale=0.28,
            low_target_capture_threshold=0.82,
            low_mfe_capture_penalty_scale=0.22,
            low_mfe_capture_threshold=0.88,
            premature_winner_retrace_penalty_scale=0.20,
            premature_winner_retrace_threshold=0.84,
            capture_penalty_clip=1.0,
            short_winner_capture_scale=0.35,
        )
    )
    close_kwargs = dict(
        pnl_usd=8.0,
        pnl_points=8.0,
        mfe_points=16.0,
        target_points=32.0,
        stop_points=14.0,
        semantic_match=False,
        semantic_mismatch=False,
        was_auto_exit=False,
    )
    long_close = CloseFeedback(slot_id=1, hold_bars=50, side=1, exit_reason="manual_close", **close_kwargs)
    short_close = CloseFeedback(slot_id=1, hold_bars=50, side=-1, exit_reason="manual_close", **close_kwargs)

    long_result = capture_reward.compute(_ctx(realized_pnl_usd=8.0, closes=(long_close,)))
    short_result = capture_reward.compute(_ctx(realized_pnl_usd=8.0, closes=(short_close,)))

    assert long_result.close_quality_term == pytest.approx(-0.2712)
    assert short_result.close_quality_term == pytest.approx(-0.09492)


def test_loser_giveback_penalty_charges_negative_close_after_meaningful_mfe():
    capture_reward = RewardV1(
        RewardV1Config(
            loser_giveback_penalty_scale=0.085,
            loser_giveback_min_mfe_to_target=0.30,
            loser_giveback_min_sl_usage=0.35,
            capture_penalty_clip=1.0,
        )
    )
    close = CloseFeedback(
        slot_id=1,
        pnl_usd=-8.0,
        pnl_points=-8.0,
        mfe_points=14.4,
        target_points=32.0,
        stop_points=14.0,
        hold_bars=500,
        semantic_match=False,
        semantic_mismatch=False,
        was_auto_exit=False,
        exit_reason="manual_close",
        side=1,
    )

    result = capture_reward.compute(_ctx(realized_pnl_usd=-8.0, closes=(close,)))

    expected_penalty = (14.4 / 32.0) * (8.0 / 14.0) * 0.085
    assert result.close_quality_term == pytest.approx(-expected_penalty)


def test_loser_giveback_penalty_ignores_low_mfe_loser():
    capture_reward = RewardV1(
        RewardV1Config(
            loser_giveback_penalty_scale=0.085,
            loser_giveback_min_mfe_to_target=0.30,
            loser_giveback_min_sl_usage=0.35,
            capture_penalty_clip=1.0,
        )
    )
    close = CloseFeedback(
        slot_id=1,
        pnl_usd=-8.0,
        pnl_points=-8.0,
        mfe_points=4.0,
        target_points=32.0,
        stop_points=14.0,
        hold_bars=80,
        semantic_match=False,
        semantic_mismatch=False,
        was_auto_exit=False,
        exit_reason="manual_close",
        side=1,
    )

    result = capture_reward.compute(_ctx(realized_pnl_usd=-8.0, closes=(close,)))

    assert result.close_quality_term == pytest.approx(0.0)
