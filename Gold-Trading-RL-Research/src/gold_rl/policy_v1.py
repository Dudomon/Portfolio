#!/usr/bin/env python
"""Policy module for Revival RecurrentPPO."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Categorical


ENTRY_OPERATIONAL_DIM = 3
MANAGEMENT_OPERATIONAL_DIM = 3
ENTRY_SEMANTIC_DIM = 7
MANAGEMENT_SEMANTIC_DIM = 7
ORACLE_DIM = 2
ENTRY_OUTCOME_DIM = 3
ORACLE_HORIZON_NAMES = ("fast", "mid", "slow")
ORACLE_NUM_HORIZONS = len(ORACLE_HORIZON_NAMES)
# Run62: the oracle no longer predicts a mutually-exclusive no_edge class.
# Each horizon emits independent logits [short_edge, long_edge]. The derived
# feature stays three scalars per horizon:
# [long-short edge score, edge confidence, normalized binary uncertainty].
ORACLE_FEATURE_DIM = ORACLE_NUM_HORIZONS * 3

INVALID_LOGIT = -1e9
HALF_INVALID_LOGIT = -1e4


def _to_dtype_if_needed(tensor: Tensor, dtype: torch.dtype) -> Tensor:
    """Avoid launching a no-op cast kernel in the recurrent hot path."""
    return tensor if tensor.dtype == dtype else tensor.to(dtype=dtype)


def _to_dtype_device_if_needed(
    tensor: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Avoid no-op parameter casts while keeping mixed dtype/device safety."""
    if tensor.dtype == dtype and tensor.device == device:
        return tensor
    return tensor.to(dtype=dtype, device=device)


def _dropout_or_identity(dropout: float) -> nn.Module:
    """Avoid Dropout dispatch in hot paths when dropout is disabled."""
    return nn.Identity() if float(dropout) == 0.0 else nn.Dropout(dropout)


def oracle_side_probs_from_logits(logits: Tensor) -> Tensor:
    """Return detached-compatible [short_edge, long_edge] probabilities.

    Run62 oracle heads emit two independent side logits and use sigmoid. Older
    checkpoints may still carry the legacy 3-class [short, no_edge, long]
    oracle; keep inference/eval compatible by projecting that softmax into the
    same two side probabilities.
    """
    if logits.shape[-1] == 2:
        return torch.sigmoid(logits)
    if logits.shape[-1] == 3:
        probs = torch.softmax(logits, dim=-1)
        return torch.stack((probs[..., 0], probs[..., 2]), dim=-1)
    raise ValueError(f"oracle logits must have last dim 2 or 3, got {logits.shape[-1]}")


def _gru_sequence_with_cell(
    gru_cell: nn.GRUCell,
    tensor_seq: Tensor,
    initial_state: Tensor,
    *,
    training: bool,
) -> tuple[Tensor, Tensor]:
    """Run a batched-time GRU sweep using a single-layer ``nn.GRUCell``'s
    parameters.

    Goes through ``torch._VF.gru`` so the kernel can use cuDNN's fused
    sequence implementation when available. Numerically equivalent to
    iterating ``gru_cell(...)`` per timestep (parity ~1e-7 in fp32).

    Args:
        gru_cell: the ``nn.GRUCell`` whose parameters drive the recurrence.
        tensor_seq: shape ``(batch, T, input_dim)`` with ``T >= 1``.
        initial_state: shape ``(batch, hidden_dim)``.
        training: passes through to ``_VF.gru``'s ``train`` flag (matters only
            with non-zero dropout, which we never set).

    Returns:
        ``(output_seq, final_state)`` with shapes
        ``(batch, T, hidden_dim)`` and ``(batch, hidden_dim)``.
    """
    flat_weights = [
        gru_cell.weight_ih,
        gru_cell.weight_hh,
        gru_cell.bias_ih,
        gru_cell.bias_hh,
    ]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="RNN module weights are not part of single contiguous chunk of memory.*",
            category=UserWarning,
        )
        output_seq, hn = torch._VF.gru(
            tensor_seq,
            initial_state.unsqueeze(0).contiguous(),
            flat_weights,
            True,           # has_biases
            1,              # num_layers
            0.0,            # dropout
            training,
            False,          # bidirectional
            True,           # batch_first
        )
    return output_seq, hn.squeeze(0)


@dataclass(frozen=True)
class PolicyV1Config:
    market_features_dim: int
    position_features_dim: int
    bypass_features_dim: int = 11
    # Checkpoint-conversion compatibility for removing market channels that
    # were identically zero. The compact policy reconstructs the legacy
    # LayerNorm statistics over ``reference_dim`` implicit inputs and emits one
    # correction scalar consumed by the converted actor/critic stems.
    market_implicit_zero_reference_dim: int = 0
    market_implicit_zero_keep_indices: tuple[int, ...] = ()
    actor_sequence_core: str = "lstm_gru"
    actor_stem_dim: int = 256
    actor_lstm_hidden_dim: int = 192
    actor_gru_hidden_dim: int = 128
    actor_retnet_decay: float = 0.95
    actor_mamba_decay: float = 0.95
    actor_mamba_d_state: int = 16
    actor_mamba_expand: int = 2
    actor_mamba_conv_kernel: int = 4
    actor_mamba_dt_min: float = 0.001
    actor_mamba_dt_max: float = 0.1
    actor_mamba_dt_init_floor: float = 1e-4
    actor_xlstm_layers: int = 2
    actor_xlstm_expansion: int = 2
    # Hybrid (GRU + RetNet + reduced Mamba) actor core. Only used when
    # ``actor_sequence_core == "hybrid_mamba_retnet_gru"``. The Mamba branch is
    # intentionally reduced (smaller d_state, expand=1) so the combined cost
    # stays close to the other architecture probes.
    hybrid_branch_hidden_dim: int = 128
    hybrid_fusion_hidden_dim: int = 192
    hybrid_mamba_d_state: int = 8
    hybrid_mamba_expand: int = 1
    hybrid_mamba_conv_kernel: int = 4
    hybrid_retnet_decay: float = 0.95
    # Cheap variant ``hybrid_retnet_gru_mambagate``: Mamba-inspired selective
    # SSM as a gating context (no causal conv), modulating GRU + RetNet fusion.
    # State per-channel scalar by default; ``hybrid_gate_state_dim`` accepts
    # multiples of ``hybrid_gate_hidden_dim`` to widen the per-channel SSM.
    hybrid_gate_hidden_dim: int = 128
    hybrid_gate_state_dim: int = 128
    hybrid_gate_dt_min: float = 0.001
    hybrid_gate_dt_max: float = 0.1
    hybrid_gate_residual_scale: float = 0.25
    hybrid_gate_min_branch_weight: float = 0.0
    hybrid_gate_temperature: float = 1.0
    long_context_drop_gru_prob: float = 0.0
    long_context_drop_long_prob: float = 0.0
    actor_fusion_dim: int = 192
    critic_stem_dim: int = 128
    critic_gru_hidden_dim: int = 64
    # Opt-in: let the value function see the detached oracle summary so entry
    # advantages can be bootstrapped from regime/edge information without PPO
    # gradients flowing back into the oracle heads.
    critic_uses_oracle_feature: bool = False
    bypass_hidden_dim: int = 32
    position_hidden_dim: int = 64
    # Parity-preserving position-slot expansion. ``position_legacy_dim`` > 0
    # splits the position LayerNorm into a legacy block (kept bit-identical to
    # the 2-slot checkpoint) and an appended block for the extra slot.
    # ``management_slot_count`` widens the factorized management head so the
    # action space becomes [hold, close_pos1 .. close_posN].
    position_legacy_dim: int = 0
    management_slot_count: int = 2
    head_hidden_dim: int = 128
    purpose_action_heads_enabled: bool = False
    semantic_action_heads_enabled: bool = True
    dropout: float = 0.0
    entry_initial_short_bias: float = -0.85
    entry_initial_hold_bias: float = 1.35
    entry_initial_buy_bias: float = -0.85
    management_initial_hold_bias: float = 0.65
    management_initial_close1_bias: float = -0.25
    management_initial_close2_bias: float = -0.25
    entry_operational_dim: int = ENTRY_OPERATIONAL_DIM
    management_operational_dim: int = MANAGEMENT_OPERATIONAL_DIM
    entry_semantic_dim: int = ENTRY_SEMANTIC_DIM
    management_semantic_dim: int = MANAGEMENT_SEMANTIC_DIM
    oracle_dim: int = ORACLE_DIM
    oracle_fast_context_dim: int = 60
    oracle_mid_context_dim: int = 53
    oracle_slow_context_dim: int = 29
    oracle_heads_enabled: bool = True
    oracle_encoder_hidden_dim: int = 96
    oracle_adapter_hidden_dim: int = 64
    entry_uses_position_embedding: bool = False
    oracle_prior_strength: float = 0.00
    oracle_prior_activation_threshold: float = 0.0
    oracle_prior_fast_weight: float = 0.10
    oracle_prior_mid_weight: float = 0.35
    oracle_prior_slow_weight: float = 0.55
    oracle_prior_signal_gain: float = 6.0
    oracle_prior_min_strength: float = 0.40
    oracle_prior_min_activeness: float = 0.35
    oracle_prior_hold_strength: float = 2.25
    oracle_prior_opposite_penalty: float = 0.60
    # Run71: long/neutral was still profitable, but materially weaker than
    # long/agree. Penalize only the weak-positive oracle band so strong
    # oracle-confirmed longs remain untouched while marginal longs must beat a
    # small hold tax instead of being hard-blocked.
    oracle_weak_long_penalty_enabled: bool = False
    oracle_weak_long_penalty_floor_score: float = 0.03
    oracle_weak_long_penalty_target_score: float = 0.05
    oracle_weak_long_buy_penalty: float = 0.45
    oracle_weak_long_hold_bonus: float = 0.25
    # Run77: replay of Run76 showed neutral positives stayed useful, but
    # oracle-labeled longs in [0.05, 0.11) were weak and overlapped a material
    # share of fast/medium losers. This remains an opt-in soft throttle, not a
    # hard veto.
    oracle_mid_long_penalty_enabled: bool = False
    oracle_mid_long_penalty_min_score: float = 0.05
    oracle_mid_long_penalty_max_score: float = 0.11
    oracle_mid_long_buy_penalty: float = 0.75
    oracle_mid_long_hold_bonus: float = 0.45
    # Run56 M1: oracle disagreement entry veto. The score is now operational
    # edge (long_edge - short_edge), not close-to-close direction. When the
    # score crosses the threshold against a side, that side is masked out of
    # the effective entry mask before sampling. Disabled by default; enable
    # via ``oracle_disagree_veto_enabled`` so Run19 / earlier runs stay
    # bit-identical.
    #
    # Run21 M1: per-side thresholds make the veto asymmetric. A score above
    # ``threshold_short`` blocks short; a score at or below
    # ``-threshold_long`` blocks long. ``oracle_disagree_veto_threshold``
    # remains as a backwards-compatible fallback used when the per-side
    # values are left at their sentinel ``-1.0``. Values above the sentinel,
    # including small negative thresholds, are real thresholds.
    oracle_disagree_veto_enabled: bool = False
    oracle_disagree_veto_threshold: float = 0.05
    oracle_disagree_veto_threshold_short: float = -1.0
    oracle_disagree_veto_threshold_long: float = -1.0
    # Run57: the edge oracle can also be used as a confirmation gate. This is
    # stricter than the disagree veto: a side can be masked not only when the
    # oracle says the opposite side has edge, but also when the side itself is
    # not confirmed strongly enough. Defaults stay disabled for standalone
    # PolicyV1 compatibility; trainer defaults opt in only where validated.
    oracle_short_confirmation_required: bool = False
    oracle_short_confirmation_max_score: float = -0.05
    oracle_short_confirmation_min_prob: float = 0.0
    oracle_long_confirmation_required: bool = False
    oracle_long_confirmation_min_score: float = 0.05
    oracle_long_confirmation_min_prob: float = 0.0
    # Run33: side-specific entry outcome heads. Unlike the directional oracle,
    # these predict whether a hypothetical entry on each side would have
    # survived the local noise and reached useful MFE before being stopped.
    # The detached probabilities can bias/veto the actor without letting PPO
    # gradients corrupt the auxiliary classifier.
    entry_outcome_enabled: bool = False
    entry_outcome_dim: int = ENTRY_OUTCOME_DIM
    entry_outcome_prior_strength: float = 0.20
    entry_outcome_hold_strength: float = 0.15
    entry_outcome_veto_enabled: bool = False
    entry_outcome_veto_bad_prob: float = 0.68
    entry_outcome_veto_good_prob: float = 0.18
    entry_outcome_veto_bad_prob_long: float = -1.0
    entry_outcome_veto_good_prob_long: float = -1.0
    entry_outcome_veto_bad_prob_short: float = -1.0
    entry_outcome_veto_good_prob_short: float = -1.0
    entry_outcome_veto_min_scale: float = 0.95
    # Run49: keep oracle/output diagnostics available, but do not let a weak
    # oracle dominate decision fusion while the policy is learning entry.
    decision_oracle_feature_scale: float = 0.35
    # Run38: feed detached oracle/outcome features into the decision heads
    # through explicit fusion blocks. This keeps oracle/outcome heads protected
    # from PPO gradients while giving the actor richer context than raw bias
    # offsets and hard vetoes.
    decision_fusion_enabled: bool = False
    decision_fusion_hidden_dim: int = 192
    # Run86: narrow oracle->entry residual path. This is intentionally separate
    # from legacy decision_fusion: it can only add a bounded residual to entry
    # logits, while the validated oracle prior/veto remains the floor.
    oracle_entry_residual_enabled: bool = False
    oracle_entry_residual_hidden_dim: int = 32
    oracle_entry_residual_cap: float = 0.25


@dataclass
class PolicyState:
    actor_lstm_h: Tensor
    actor_lstm_c: Tensor
    actor_gru_h: Tensor
    critic_gru_h: Tensor

    def detach(self) -> "PolicyState":
        return PolicyState(
            actor_lstm_h=self.actor_lstm_h.detach(),
            actor_lstm_c=self.actor_lstm_c.detach(),
            actor_gru_h=self.actor_gru_h.detach(),
            critic_gru_h=self.critic_gru_h.detach(),
        )


@dataclass
class PolicyOutput:
    entry_operational_logits: Tensor
    entry_operational_logits_raw: Tensor
    entry_semantic_logits: Tensor
    entry_semantic_logits_raw: Tensor
    management_operational_logits: Tensor
    management_operational_logits_raw: Tensor
    management_semantic_logits: Tensor
    management_semantic_logits_raw: Tensor
    oracle_fast_logits: Tensor
    oracle_mid_logits: Tensor
    oracle_slow_logits: Tensor
    oracle_feature: Tensor
    oracle_entry_bias_logits: Tensor
    oracle_entry_bias: Tensor
    oracle_entry_residual: Tensor
    oracle_directional_score: Tensor
    oracle_directional_confidence: Tensor
    oracle_disagree_veto_short: Tensor
    oracle_disagree_veto_long: Tensor
    entry_outcome_long_logits: Tensor
    entry_outcome_short_logits: Tensor
    entry_outcome_long_score: Tensor
    entry_outcome_short_score: Tensor
    entry_outcome_veto_long: Tensor
    entry_outcome_veto_short: Tensor
    entry_outcome_entry_bias: Tensor
    late_continuation_logits: Tensor
    long_context_features: Tensor | None
    effective_entry_operational_mask: Tensor
    value: Tensor
    state: PolicyState
    actor_features: Tensor
    critic_features: Tensor
    bypass_embedding: Tensor
    position_embedding: Tensor
    sequence_gate_raw_weights: Tensor | None = None
    sequence_gate_effective_weights: Tensor | None = None

    def oracle_logits_by_horizon(self) -> dict[str, Tensor]:
        return {
            "fast": self.oracle_fast_logits,
            "mid": self.oracle_mid_logits,
            "slow": self.oracle_slow_logits,
        }


class FeedForwardBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, tensor: Tensor) -> Tensor:
        return self.net(tensor)


class ImplicitZeroFeatureLayerNorm(nn.Module):
    """Preserve a wider LayerNorm after removing identically-zero channels.

    The returned tensor contains the affine-normalized retained channels plus
    one final scalar: the standardized value shared by every implicit zero
    channel. A checkpoint converter folds the removed affine/linear
    contributions into that scalar and the following linear bias.
    """

    def __init__(
        self,
        input_dim: int,
        reference_dim: int,
        keep_indices: tuple[int, ...] | list[int],
        *,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        compact_dim = int(input_dim)
        legacy_dim = int(reference_dim)
        indices = tuple(int(index) for index in keep_indices)
        if compact_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {compact_dim}.")
        if legacy_dim <= compact_dim:
            raise ValueError(
                "reference_dim must be greater than input_dim for implicit-zero "
                f"normalization, got reference_dim={legacy_dim}, input_dim={compact_dim}."
            )
        if len(indices) != compact_dim:
            raise ValueError(
                "keep_indices length must equal input_dim, "
                f"got {len(indices)} and {compact_dim}."
            )
        if len(set(indices)) != len(indices):
            raise ValueError("keep_indices must not contain duplicates.")
        if any(index < 0 or index >= legacy_dim for index in indices):
            raise ValueError(
                f"keep_indices must stay inside [0, {legacy_dim}), got {indices}."
            )

        dropped = sorted(set(range(legacy_dim)).difference(indices))
        if not dropped:
            raise ValueError("At least one implicit-zero channel is required.")

        self.input_dim = compact_dim
        self.reference_dim = legacy_dim
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(compact_dim))
        self.bias = nn.Parameter(torch.zeros(compact_dim))
        self.register_buffer(
            "_keep_indices",
            torch.as_tensor(indices, dtype=torch.long),
            persistent=False,
        )
        self._implicit_zero_index = int(dropped[0])
        self.register_buffer(
            "_affine_indices",
            torch.as_tensor((*indices, self._implicit_zero_index), dtype=torch.long),
            persistent=False,
        )

    @property
    def output_dim(self) -> int:
        return self.input_dim + 1

    def forward(self, tensor: Tensor) -> Tensor:
        if tensor.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected last dim {self.input_dim}, got {tensor.shape[-1]}."
            )
        padded_shape = (*tensor.shape[:-1], self.reference_dim)
        padded = tensor.new_zeros(padded_shape)
        padded.index_copy_(-1, self._keep_indices, tensor)
        affine_weight = tensor.new_zeros(self.reference_dim).index_copy(
            0,
            self._affine_indices,
            torch.cat((self.weight, self.weight.new_ones(1))),
        )
        affine_bias = tensor.new_zeros(self.reference_dim).index_copy(
            0,
            self._keep_indices,
            self.bias,
        )
        normalized = F.layer_norm(
            padded,
            (self.reference_dim,),
            weight=affine_weight,
            bias=affine_bias,
            eps=self.eps,
        )
        retained = normalized.index_select(-1, self._keep_indices)
        implicit_zero = normalized[..., self._implicit_zero_index : self._implicit_zero_index + 1]
        return torch.cat((retained, implicit_zero), dim=-1)


class SplitBlockLayerNorm(nn.Module):
    """LayerNorm over a legacy block plus an independently normalized tail.

    ``nn.LayerNorm`` standardizes across the feature axis, so widening it from
    ``legacy_dim`` to ``legacy_dim + extra_dim`` changes the per-sample mean and
    variance and therefore perturbs every legacy channel -- even when the new
    channels are identically zero. Normalizing the two blocks separately keeps
    the legacy outputs bit-identical to ``nn.LayerNorm(legacy_dim)``, which is
    what makes an appended position slot a parity-preserving conversion.

    With an all-zero tail the extra block emits its own bias (zeros at
    initialization), so the widened downstream Linear sees zeros in the new
    columns and contributes nothing.
    """

    def __init__(self, legacy_dim: int, extra_dim: int, *, eps: float = 1e-5) -> None:
        super().__init__()
        if legacy_dim <= 0 or extra_dim <= 0:
            raise ValueError(
                f"SplitBlockLayerNorm needs positive blocks, got {legacy_dim} and {extra_dim}."
            )
        self.legacy_dim = int(legacy_dim)
        self.extra_dim = int(extra_dim)
        self.legacy = nn.LayerNorm(self.legacy_dim, eps=eps)
        self.extra = nn.LayerNorm(self.extra_dim, eps=eps)

    @property
    def normalized_dim(self) -> int:
        return self.legacy_dim + self.extra_dim

    def forward(self, tensor: Tensor) -> Tensor:
        if tensor.shape[-1] != self.normalized_dim:
            raise ValueError(
                f"Expected last dim {self.normalized_dim}, got {tensor.shape[-1]}."
            )
        legacy = self.legacy(tensor[..., : self.legacy_dim])
        extra = self.extra(tensor[..., self.legacy_dim :])
        return torch.cat((legacy, extra), dim=-1)


class HeadBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, tensor: Tensor) -> Tensor:
        return self.net(tensor)


class PurposeEntryOperationalHead(nn.Module):
    """Entry head factorized into opportunity gating and side selection.

    The action space stays `[short, hold, buy]`, but the head no longer has to
    learn the sparse "should I trade?" decision and the side decision in one
    flat 3-way classifier. This directly matches the trading problem:
    first decide whether the bar is worth an entry, then choose short vs long.
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
        )
        self.gate_head = nn.Linear(hidden_dim, 2)  # [hold, operate]
        self.side_head = nn.Linear(hidden_dim, 2)  # [short, buy]

    def set_initial_biases(self, short_bias: float, hold_bias: float, buy_bias: float) -> None:
        operate_bias = 0.5 * (float(short_bias) + float(buy_bias))
        with torch.no_grad():
            self.gate_head.bias.zero_()
            self.gate_head.bias[0] = float(hold_bias)
            self.gate_head.bias[1] = operate_bias
            self.side_head.bias.zero_()
            self.side_head.bias[0] = float(short_bias) - operate_bias
            self.side_head.bias[1] = float(buy_bias) - operate_bias

    def forward(self, tensor: Tensor) -> Tensor:
        hidden = self.trunk(tensor)
        gate_logits = self.gate_head(hidden)
        side_logits = self.side_head(hidden)
        operate_logit = gate_logits[..., 1]
        short_logit = operate_logit + side_logits[..., 0]
        hold_logit = gate_logits[..., 0]
        buy_logit = operate_logit + side_logits[..., 1]
        return torch.stack((short_logit, hold_logit, buy_logit), dim=-1)


class PurposeManagementOperationalHead(nn.Module):
    """Management head factorized into close gating and slot selection.

    The action space is `[hold, close_pos1, ... close_posN]`. The model first
    decides whether any close is warranted, then selects which slot to close.
    This is better aligned with capture learning than a flat classifier where
    `hold` competes independently with each close action.

    ``slot_count`` defaults to 2 so existing checkpoints stay bit-identical.
    A converted checkpoint that appends a slot keeps rows 0..N-2 of
    ``slot_head`` untouched, so the extra action only changes the output when
    the environment unmasks it.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
        slot_count: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.slot_count = max(1, int(slot_count))
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
        )
        self.gate_head = nn.Linear(hidden_dim, 2)  # [hold, close_any]
        self.slot_head = nn.Linear(hidden_dim, self.slot_count)  # [slot1..slotN]

    def set_initial_biases(self, hold_bias: float, *close_biases: float) -> None:
        if not close_biases:
            raise ValueError("set_initial_biases requires at least one close bias.")
        values = [float(value) for value in close_biases]
        if len(values) < self.slot_count:
            values.extend([values[-1]] * (self.slot_count - len(values)))
        values = values[: self.slot_count]
        close_bias = float(sum(values) / len(values))
        with torch.no_grad():
            self.gate_head.bias.zero_()
            self.gate_head.bias[0] = float(hold_bias)
            self.gate_head.bias[1] = close_bias
            self.slot_head.bias.zero_()
            for index, value in enumerate(values):
                self.slot_head.bias[index] = value - close_bias

    def forward(self, tensor: Tensor) -> Tensor:
        hidden = self.trunk(tensor)
        gate_logits = self.gate_head(hidden)
        slot_logits = self.slot_head(hidden)
        close_logit = gate_logits[..., 1]
        hold_logit = gate_logits[..., 0]
        columns = [hold_logit]
        for index in range(self.slot_count):
            columns.append(close_logit + slot_logits[..., index])
        return torch.stack(columns, dim=-1)


class OracleEncoder(nn.Module):
    """Dedicated Oracle encoder: 3-layer MLP over a per-horizon context vector.

    Fully independent from the shared actor/critic backbone so PPO gradients
    cannot polarize the features the Oracle must discriminate. The classifier
    head sits at the end of the same stack to keep the implementation trivial.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        mid_dim = max(hidden_dim // 2, 16)
        bottleneck_dim = max(hidden_dim // 3, 16)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(mid_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, output_dim),
        )

    def forward(self, tensor: Tensor) -> Tensor:
        return self.net(tensor)


class RetNetTinyCore(nn.Module):
    """Small RetNet-inspired actor core for controlled architecture probes.

    This is intentionally minimal: a vector retention state with a learnable
    decay, not a full multi-scale RetNet implementation. It keeps the recurrent
    state shape identical to ``actor_gru_h`` so trainer/live plumbing can be
    tested before committing to a larger architecture rewrite.
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, decay: float) -> None:
        super().__init__()
        decay = min(max(float(decay), 1e-4), 1.0 - 1e-4)
        self.decay_logit = nn.Parameter(torch.tensor(math.log(decay / (1.0 - decay))))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.SiLU()
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            _dropout_or_identity(dropout),
        )

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        base = self.activation(self.input_proj(tensor))
        query = torch.tanh(self.query_proj(base))
        key = torch.sigmoid(self.key_proj(base))
        value = torch.tanh(self.value_proj(base))
        gate = torch.sigmoid(self.gate_proj(base))
        decay = _to_dtype_device_if_needed(
            torch.sigmoid(self.decay_logit),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        state = decay * state + (1.0 - decay) * (key * value)
        retained = query * state
        output = self.norm(base + gate * retained)
        output = output + self.ff(output)
        return output, state

    def forward_sequence(self, tensor_seq: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Batched sequence path with closed-form scalar-decay scan.

        Numerically equivalent to ``step()`` iterated ``T`` times (parity ~1e-7
        empirically). Used by hybrids in their ``forward_sequence`` paths;
        ``step()`` itself is untouched.
        """
        if tensor_seq.dim() != 3:
            raise ValueError(
                f"RetNetTinyCore.forward_sequence expects (batch, T, input_dim), "
                f"got {tuple(tensor_seq.shape)}"
            )
        batch, seq_len, _ = tensor_seq.shape
        if seq_len < 1:
            raise ValueError(f"forward_sequence requires T >= 1, got T={seq_len}")
        state = _to_dtype_if_needed(state, tensor_seq.dtype)

        # Batched projections.
        base_seq = self.activation(self.input_proj(tensor_seq))  # (B, T, H)
        query_seq = torch.tanh(self.query_proj(base_seq))
        key_seq = torch.sigmoid(self.key_proj(base_seq))
        value_seq = torch.tanh(self.value_proj(base_seq))
        gate_seq = torch.sigmoid(self.gate_proj(base_seq))

        decay = _to_dtype_device_if_needed(
            torch.sigmoid(self.decay_logit),
            dtype=tensor_seq.dtype,
            device=tensor_seq.device,
        )  # scalar
        one_minus = 1.0 - decay

        # Closed-form: s_t = decay^(t+1) * s_init
        #                 + sum_{i<=t} decay^(t-i) * (1 - decay) * kv_i.
        kv_seq = key_seq * value_seq  # (B, T, H)
        time_idx = torch.arange(seq_len, device=tensor_seq.device, dtype=tensor_seq.dtype)
        # exponents[t, i] = (t - i) for i<=t, else any -- mask handles validity.
        exponents = time_idx.unsqueeze(1) - time_idx.unsqueeze(0)  # (T, T)
        mask = (exponents >= 0).to(dtype=tensor_seq.dtype)
        weight_matrix = (decay ** exponents.clamp(min=0)) * one_minus * mask  # (T, T)

        init_pows = decay ** (time_idx + 1.0)  # (T,)
        init_contrib = init_pows.view(1, seq_len, 1) * state.unsqueeze(1)  # (B, T, H)
        kv_contrib = torch.einsum("ti,bih->bth", weight_matrix, kv_seq)  # (B, T, H)
        state_seq = init_contrib + kv_contrib  # (B, T, H)
        final_state = state_seq[:, -1]

        retained_seq = query_seq * state_seq
        output_seq = self.norm(base_seq + gate_seq * retained_seq)
        output_seq = output_seq + self.ff(output_seq)
        return output_seq, final_state


class RetNetWideCore(nn.Module):
    """Wider RetNet-inspired actor core for production architecture probes.

    The state contract deliberately remains identical to ``actor_gru_h``:
    one recurrent vector per batch item. Compared with ``RetNetTinyCore``, this
    core uses per-channel retention decays and a wider residual mixer/FFN, so
    Run30 can test RetNet capacity without changing trainer/eval/live plumbing.
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, decay: float) -> None:
        super().__init__()
        decay = min(max(float(decay), 1e-4), 1.0 - 1e-4)
        decay_spread = torch.linspace(-0.04, 0.025, hidden_dim)
        initial_decay = torch.clamp(torch.full((hidden_dim,), decay) + decay_spread, 1e-4, 1.0 - 1e-4)
        self.decay_logit = nn.Parameter(torch.logit(initial_decay))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.SiLU()
        self.pre_norm = nn.LayerNorm(hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.retention_mixer = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
            _dropout_or_identity(dropout),
        )

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        base = self.activation(self.input_proj(tensor))
        normalized = self.pre_norm(base)
        query = torch.tanh(self.query_proj(normalized))
        key = torch.sigmoid(self.key_proj(normalized))
        value = torch.tanh(self.value_proj(normalized))
        gate = torch.sigmoid(self.gate_proj(normalized))
        decay = _to_dtype_device_if_needed(
            torch.sigmoid(self.decay_logit),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        state = decay * state + (1.0 - decay) * (key * value)
        retained = query * state
        mixed = self.retention_mixer(torch.cat([base, gate * retained], dim=-1))
        output = self.norm(base + mixed)
        output = output + self.ff(output)
        return output, state


class MambaTinyCore(nn.Module):
    """Small Mamba-inspired selective SSM actor core.

    This is not the full CUDA Mamba kernel. It is a local per-channel selective
    state-space core for architecture probing while preserving the existing
    online recurrent state contract used by trainer/eval/live runtime.
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, decay: float) -> None:
        super().__init__()
        decay = min(max(float(decay), 1e-4), 1.0 - 1e-4)
        initial_a = -math.log(decay)
        initial_a_param = math.log(math.expm1(max(initial_a, 1e-6)))
        self.a_logit = nn.Parameter(torch.full((hidden_dim,), initial_a_param))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.dt_proj = nn.Linear(hidden_dim, hidden_dim)
        self.b_proj = nn.Linear(hidden_dim, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.skip = nn.Parameter(torch.ones(hidden_dim))
        self.activation = nn.SiLU()
        self.norm = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            _dropout_or_identity(dropout),
        )

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        base = self.activation(self.input_proj(tensor))
        dt = 0.01 + 0.99 * torch.sigmoid(self.dt_proj(base))
        a = _to_dtype_device_if_needed(
            torch.nn.functional.softplus(self.a_logit),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        decay = torch.exp(-dt * a).clamp(1.0e-4, 1.0 - 1.0e-4)
        b = torch.sigmoid(self.b_proj(base))
        c = torch.tanh(self.c_proj(base))
        value = torch.tanh(self.value_proj(base))
        gate = torch.sigmoid(self.gate_proj(base))
        state = decay * state + (1.0 - decay) * (b * value)
        skip = _to_dtype_device_if_needed(
            self.skip,
            dtype=tensor.dtype,
            device=tensor.device,
        )
        mixed = c * state + skip * base
        output = self.norm(base + gate * mixed)
        output = output + self.ff(output)
        return output, state


class MambaFullLocalCore(nn.Module):
    """Local PyTorch implementation closer to the official Mamba/Mamba2 block.

    Compared with ``MambaTinyCore`` (a per-channel selective decay), this core
    adds:
      * a true ``d_model -> d_inner*2`` input projection split into ``x_branch``
        and ``z_gate``;
      * a causal depthwise Conv1D over ``x_branch`` (kernel ``conv_kernel``,
        ``groups=d_inner``);
      * input-dependent ``dt``, ``B``, ``C`` projections with proper
        softplus-clamped time-step;
      * a per-(d_inner, d_state) ``A = -exp(A_log)`` parameterization;
      * the standard discretization ``dA = exp(dt * A)``, ``dB = dt * B``,
        ``state = dA * state + dB * x``, ``y = sum(state * C) + D * x``;
      * a gating ``y *= silu(z_gate)`` followed by ``d_inner -> hidden_dim``
        output projection, LayerNorm + residual FFN.

    The state is flattened into ``actor_gru_h``'s last dim as
    ``[ssm_state (d_inner*d_state) | conv_buffer (d_inner*(conv_kernel-1))]`` so
    the existing ``PolicyState`` fields stay unchanged. ``actor_lstm_h`` /
    ``actor_lstm_c`` remain for checkpoint/live compatibility but are unused.

    Not the official ``mamba-ssm`` CUDA kernel: no custom CUDA, no Triton, no
    ``causal-conv1d``, no ``torch.compile``, no mixed precision dependence.
    Pure PyTorch eager so the Windows training line can use it directly.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        d_state: int = 16,
        expand: int = 2,
        conv_kernel: int = 4,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_state < 1:
            raise ValueError(f"actor_mamba_d_state must be >= 1, got {d_state!r}")
        if expand < 1:
            raise ValueError(f"actor_mamba_expand must be >= 1, got {expand!r}")
        if conv_kernel < 1:
            raise ValueError(f"actor_mamba_conv_kernel must be >= 1, got {conv_kernel!r}")
        if not (0.0 < dt_min < dt_max):
            raise ValueError(f"require 0 < dt_min < dt_max, got dt_min={dt_min}, dt_max={dt_max}")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.d_state = int(d_state)
        self.expand = int(expand)
        self.d_inner = self.hidden_dim * self.expand
        self.conv_kernel = int(conv_kernel)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.dt_init_floor = float(dt_init_floor)
        self.step_conv1d_min_d_inner = 256

        self.pre_proj = nn.Linear(self.input_dim, self.hidden_dim)
        self.in_proj = nn.Linear(self.hidden_dim, self.d_inner * 2, bias=False)

        # Depthwise causal conv weights (we apply it manually so the same code
        # path serves both the step kernel and the sequence iteration).
        self.conv_weight = nn.Parameter(torch.empty(self.d_inner, self.conv_kernel))
        self.conv_bias = nn.Parameter(torch.zeros(self.d_inner))
        nn.init.kaiming_uniform_(self.conv_weight, a=math.sqrt(5))

        # Fused dt / B / C projection. Standard Mamba uses a dt_rank
        # intermediate; we go direct since d_inner stays small in our configs.
        # Keeping these three projections in one Linear saves two kernel
        # launches in the single-step collect path.
        self.xbc_proj = nn.Linear(self.d_inner, self.d_inner + 2 * self.d_state, bias=False)
        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(self.d_inner)
                * (math.log(self.dt_max) - math.log(self.dt_min))
                + math.log(self.dt_min)
            ).clamp(min=self.dt_init_floor)
            # Inverse of softplus so initial output of softplus(dt_raw) ~= dt_init.
            inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias = nn.Parameter(inv_dt)

        # A_log so A = -exp(A_log) is always negative -> stable SSM.
        # Initialize with the canonical S4D-Real distribution.
        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32)
        a_init = a_init.unsqueeze(0).expand(self.d_inner, -1).contiguous()
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, self.hidden_dim, bias=False)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            _dropout_or_identity(dropout),
        )
        self._a_matrix_cache: Tensor | None = None
        self._a_matrix_cache_key: tuple[int, torch.dtype, torch.device] | None = None

    @property
    def state_size(self) -> int:
        return self.d_inner * self.d_state + self.d_inner * (self.conv_kernel - 1)

    def _unpack_state(self, state: Tensor) -> tuple[Tensor, Tensor]:
        batch = state.shape[0]
        ssm_numel = self.d_inner * self.d_state
        ssm = state[:, :ssm_numel].reshape(batch, self.d_inner, self.d_state)
        if self.conv_kernel > 1:
            conv = state[:, ssm_numel:].reshape(batch, self.d_inner, self.conv_kernel - 1)
        else:
            conv = state.new_zeros(batch, self.d_inner, 0)
        return ssm, conv

    def _pack_state(self, ssm: Tensor, conv: Tensor) -> Tensor:
        batch = ssm.shape[0]
        if self.conv_kernel > 1:
            return torch.cat(
                [ssm.reshape(batch, -1), conv.reshape(batch, -1)], dim=-1
            )
        return ssm.reshape(batch, -1)

    def _project_dt_b_c(self, x_act: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project activated conv features to dt, B, C with one Linear call."""
        xbc = self.xbc_proj(x_act)
        dt_raw = xbc[..., : self.d_inner] + self.dt_bias
        b_start = self.d_inner
        c_start = b_start + self.d_state
        dt = F.softplus(dt_raw).clamp(min=self.dt_min, max=self.dt_max)
        b = xbc[..., b_start:c_start]
        c = xbc[..., c_start:]
        return dt, b, c

    def _negative_a_matrix(self, reference: Tensor) -> Tensor:
        """Return ``-exp(A_log)`` with a no-grad versioned cache for collect/live.

        Training forwards need a fresh tensor so autograd can connect gradients
        to ``A_log``. Rollout/live forwards run under ``no_grad`` and can safely
        reuse the tensor until the parameter version changes after an optimizer
        step.
        """
        if torch.is_grad_enabled():
            return -_to_dtype_if_needed(torch.exp(self.A_log), reference.dtype)
        cache_key = (self.A_log._version, reference.dtype, reference.device)
        if self._a_matrix_cache is None or self._a_matrix_cache_key != cache_key:
            self._a_matrix_cache = -_to_dtype_device_if_needed(
                torch.exp(self.A_log),
                dtype=reference.dtype,
                device=reference.device,
            )
            self._a_matrix_cache_key = cache_key
        return self._a_matrix_cache

    def _step_causal_conv(self, x: Tensor, conv_state: Tensor) -> tuple[Tensor, Tensor]:
        """Depthwise causal conv for one timestep.

        ``F.conv1d`` is faster for the full Mamba (`d_inner=384`) but slower for
        the reduced hybrid branch (`d_inner=128`), so keep both paths.
        """
        if self.conv_kernel > 1:
            window = torch.cat([conv_state, x.unsqueeze(-1)], dim=-1)
        else:
            window = x.unsqueeze(-1)
        if self.conv_kernel > 1 and self.d_inner >= self.step_conv1d_min_d_inner:
            x_conv = F.conv1d(
                window,
                self.conv_weight.unsqueeze(1),
                bias=self.conv_bias,
                groups=self.d_inner,
            ).squeeze(-1)
        else:
            x_conv = (window * self.conv_weight.unsqueeze(0)).sum(dim=-1) + self.conv_bias
        new_conv_state = window[..., 1:] if self.conv_kernel > 1 else conv_state
        return x_conv, new_conv_state

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Migrate pre-fusion dt_proj/b_proj/c_proj checkpoints if encountered."""
        fused_key = prefix + "xbc_proj.weight"
        dt_bias_key = prefix + "dt_bias"
        old_dt_weight_key = prefix + "dt_proj.weight"
        old_dt_bias_key = prefix + "dt_proj.bias"
        old_b_weight_key = prefix + "b_proj.weight"
        old_c_weight_key = prefix + "c_proj.weight"
        old_keys = (
            old_dt_weight_key,
            old_dt_bias_key,
            old_b_weight_key,
            old_c_weight_key,
        )
        if fused_key not in state_dict and all(key in state_dict for key in old_keys):
            state_dict[fused_key] = torch.cat(
                [
                    state_dict[old_dt_weight_key],
                    state_dict[old_b_weight_key],
                    state_dict[old_c_weight_key],
                ],
                dim=0,
            )
            state_dict[dt_bias_key] = state_dict[old_dt_bias_key]
            for key in old_keys:
                state_dict.pop(key, None)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Single-step forward.

        Args:
            tensor: shape ``(batch, input_dim)``.
            state: shape ``(batch, state_size)``, flattened
                ``[ssm | conv_buffer]``.

        Returns:
            ``(output, new_state)`` with ``output`` of shape
            ``(batch, hidden_dim)`` and ``new_state`` of shape
            ``(batch, state_size)``.
        """
        if tensor.dim() != 2:
            raise ValueError(
                f"MambaFullLocalCore.step expects (batch, input_dim), got {tuple(tensor.shape)}"
            )
        ssm_state, conv_state = self._unpack_state(state)
        ssm_state = _to_dtype_if_needed(ssm_state, tensor.dtype)
        conv_state = _to_dtype_if_needed(conv_state, tensor.dtype)

        u = self.pre_proj(tensor)  # (B, hidden_dim)
        xz = self.in_proj(u)  # (B, 2 * d_inner)
        x, z = xz.chunk(2, dim=-1)  # each (B, d_inner)

        # Causal depthwise conv at step time. Use the benchmarked fast path
        # only for full-width Mamba; the reduced hybrid branch stays manual.
        x_conv, new_conv_state = self._step_causal_conv(x, conv_state)
        x_act = torch.nn.functional.silu(x_conv)

        dt, b, c = self._project_dt_b_c(x_act)

        a_matrix = self._negative_a_matrix(tensor)  # (d_inner, d_state)
        dA = torch.exp(dt.unsqueeze(-1) * a_matrix.unsqueeze(0))  # (B, d_inner, d_state)
        dB = dt.unsqueeze(-1) * b.unsqueeze(1)  # (B, d_inner, d_state)
        new_ssm = dA * ssm_state + dB * x_act.unsqueeze(-1)
        d_vec = _to_dtype_if_needed(self.D, tensor.dtype)
        y = (new_ssm * c.unsqueeze(1)).sum(dim=-1) + d_vec * x_act

        y = y * torch.nn.functional.silu(z)
        out = self.out_proj(y)
        out = self.norm(u + out)
        out = out + self.ff(out)

        new_state = self._pack_state(new_ssm, new_conv_state)
        return out, new_state

    def forward_sequence(self, tensor_seq: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Batched sequence path.

        Numerically equivalent to ``step()`` iterated ``T`` times on a
        contiguous segment with the same initial state. The SSM scan stays
        sequential per timestep — parallel selective scan is out of scope for
        this patch.

        Args:
            tensor_seq: shape ``(batch, T, input_dim)`` with ``T >= 1``.
            state: shape ``(batch, state_size)``.

        Returns:
            ``(output_seq, new_state)`` with shapes
            ``(batch, T, hidden_dim)`` and ``(batch, state_size)``.
        """
        if tensor_seq.dim() != 3:
            raise ValueError(
                f"MambaFullLocalCore.forward_sequence expects (batch, T, input_dim), "
                f"got {tuple(tensor_seq.shape)}"
            )
        batch, seq_len, _ = tensor_seq.shape
        if seq_len < 1:
            raise ValueError(f"forward_sequence requires T >= 1, got T={seq_len}")
        ssm_state, conv_state = self._unpack_state(state)
        ssm_state = _to_dtype_if_needed(ssm_state, tensor_seq.dtype)
        conv_state = _to_dtype_if_needed(conv_state, tensor_seq.dtype)

        # Batched pre-projections + input projection.
        u_seq = self.pre_proj(tensor_seq)  # (B, T, hidden_dim)
        xz_seq = self.in_proj(u_seq)  # (B, T, 2 * d_inner)
        x_seq, z_seq = xz_seq.chunk(2, dim=-1)  # each (B, T, d_inner)

        # Batched causal depthwise convolution. Prepend the rolling buffer so
        # each output position sees exactly the same K-element window the step
        # path would build.
        x_seq_t = x_seq.transpose(1, 2)  # (B, d_inner, T)
        if self.conv_kernel > 1:
            padded = torch.cat([conv_state, x_seq_t], dim=-1)  # (B, d_inner, T + K - 1)
        else:
            padded = x_seq_t
        x_conv_seq = F.conv1d(
            padded,
            self.conv_weight.unsqueeze(1),  # (d_inner, 1, K)
            bias=self.conv_bias,
            groups=self.d_inner,
        )  # (B, d_inner, T)
        x_conv_seq = x_conv_seq.transpose(1, 2)  # (B, T, d_inner)
        x_act_seq = F.silu(x_conv_seq)
        if self.conv_kernel > 1:
            # New conv buffer = last K-1 of [conv_state | x_seq_t].
            new_conv_state = padded[..., -(self.conv_kernel - 1) :]
        else:
            new_conv_state = conv_state

        # Batched dt / B / C projection in time.
        dt_seq, b_seq, c_seq = self._project_dt_b_c(x_act_seq)

        a_matrix = self._negative_a_matrix(tensor_seq)  # (d_inner, d_state)
        # SSM scan stays sequential - same recurrence as step().
        #
        # In rollout/live/eval (no_grad), precomputing dA/dB for the whole
        # segment is faster. During PPO updates, those tensors are large
        # autograd intermediates (B*T*d_inner*d_state). Compute them per-step
        # only when gradients are enabled to reduce update graph/memory cost
        # without changing the recurrence.
        D_vec = _to_dtype_if_needed(self.D, tensor_seq.dtype)
        y_seq = tensor_seq.new_empty(batch, seq_len, self.d_inner)
        s = ssm_state
        if torch.is_grad_enabled():
            for t in range(seq_len):
                dt_t = dt_seq[:, t]
                x_t = x_act_seq[:, t]
                dA_t = torch.exp(dt_t.unsqueeze(-1) * a_matrix)
                dB_t = dt_t.unsqueeze(-1) * b_seq[:, t].unsqueeze(1)
                s = dA_t * s + dB_t * x_t.unsqueeze(-1)
                y_seq[:, t, :] = (s * c_seq[:, t].unsqueeze(1)).sum(dim=-1) + D_vec * x_t
        else:
            # Pre-compute dA, dB per timestep - broadcast over batch.
            dA_seq = torch.exp(dt_seq.unsqueeze(-1) * a_matrix)  # (B, T, d_inner, d_state)
            dB_seq = dt_seq.unsqueeze(-1) * b_seq.unsqueeze(2)  # (B, T, d_inner, d_state)
            for t in range(seq_len):
                x_t = x_act_seq[:, t]
                s = dA_seq[:, t] * s + dB_seq[:, t] * x_t.unsqueeze(-1)
                y_seq[:, t, :] = (s * c_seq[:, t].unsqueeze(1)).sum(dim=-1) + D_vec * x_t
        new_ssm = s

        y_seq = y_seq * F.silu(z_seq)
        out_seq = self.out_proj(y_seq)
        out_seq = self.norm(u_seq + out_seq)
        out_seq = out_seq + self.ff(out_seq)

        new_state = self._pack_state(new_ssm, new_conv_state)
        return out_seq, new_state


class HybridMambaRetNetGruCore(nn.Module):
    """Parallel GRU + RetNet + reduced MambaFullLocal branches with per-timestep
    branch attention fusion.

    Motivation:
      * GRU: short/medium memory, reactive.
      * RetNet (`RetNetTinyCore`): stable retention, validated by Run28/Run30.
      * Mamba (`MambaFullLocalCore`, reduced): input-dependent selective SSM,
        kept small (``expand=1``, lower ``d_state``) so the combined cost stays
        close to the other architecture probes.

    Fusion is attention between branches at the same timestep, *not* temporal
    attention. For every step ``t`` we compute ``[gru_out, retnet_out,
    mamba_out]`` of shape ``(batch, 3, branch_hidden)``, score each branch with
    a small linear layer, softmax across branches, mix, project to
    ``output_dim`` (the regular ``actor_gru_hidden_dim``), then LayerNorm +
    residual FFN.

    The hybrid state is flattened in ``actor_gru_h`` as
    ``[gru_state | retnet_state | mamba_state]`` so the existing
    ``PolicyState`` fields stay unchanged. ``actor_lstm_h`` / ``actor_lstm_c``
    remain for checkpoint/live compatibility but are unused.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        branch_hidden: int = 128,
        fusion_hidden: int = 192,
        mamba_d_state: int = 8,
        mamba_expand: int = 1,
        mamba_conv_kernel: int = 4,
        retnet_decay: float = 0.95,
        mamba_dt_min: float = 0.001,
        mamba_dt_max: float = 0.1,
        mamba_dt_init_floor: float = 1e-4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if branch_hidden <= 0:
            raise ValueError(f"hybrid_branch_hidden_dim must be > 0, got {branch_hidden!r}")
        if fusion_hidden <= 0:
            raise ValueError(f"hybrid_fusion_hidden_dim must be > 0, got {fusion_hidden!r}")
        if mamba_d_state <= 0:
            raise ValueError(f"hybrid_mamba_d_state must be > 0, got {mamba_d_state!r}")
        if mamba_expand <= 0:
            raise ValueError(f"hybrid_mamba_expand must be > 0, got {mamba_expand!r}")
        if mamba_conv_kernel <= 0:
            raise ValueError(f"hybrid_mamba_conv_kernel must be > 0, got {mamba_conv_kernel!r}")

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.branch_hidden = int(branch_hidden)
        self.fusion_hidden = int(fusion_hidden)

        # GRU branch (per-step via GRUCell so sequence iteration mirrors the
        # other branches exactly without nn.GRU's seq-API overhead).
        self.gru_cell = nn.GRUCell(self.input_dim, self.branch_hidden)

        # RetNet branch reuses RetNetTinyCore at the branch hidden width.
        self.retnet = RetNetTinyCore(
            input_dim=self.input_dim,
            hidden_dim=self.branch_hidden,
            dropout=dropout,
            decay=float(retnet_decay),
        )

        # Mamba branch reuses MambaFullLocalCore at reduced capacity.
        self.mamba = MambaFullLocalCore(
            input_dim=self.input_dim,
            hidden_dim=self.branch_hidden,
            d_state=int(mamba_d_state),
            expand=int(mamba_expand),
            conv_kernel=int(mamba_conv_kernel),
            dt_min=float(mamba_dt_min),
            dt_max=float(mamba_dt_max),
            dt_init_floor=float(mamba_dt_init_floor),
            dropout=dropout,
        )

        # Per-branch LayerNorm so each branch enters the fusion in a
        # comparable distribution. Without these, GRU contributes its raw
        # hidden state (tanh-bounded) while RetNet / Mamba contribute
        # post-norm + post-FF block outputs — the softmax over branches
        # would bias by magnitude rather than relevance.
        self.gru_branch_norm = nn.LayerNorm(self.branch_hidden)
        self.retnet_branch_norm = nn.LayerNorm(self.branch_hidden)
        self.mamba_branch_norm = nn.LayerNorm(self.branch_hidden)

        # Cross-branch scorer: every branch sees every other branch plus the
        # stem input. Keep it linear after normalization to avoid making the
        # collect path pay an extra MLP on every market bar.
        scorer_in_dim = 3 * self.branch_hidden + self.input_dim
        self.branch_scorer = nn.Sequential(
            nn.LayerNorm(scorer_in_dim),
            nn.Linear(scorer_in_dim, 3),
        )

        self.fusion_proj = nn.Linear(self.branch_hidden, self.output_dim)
        self.norm = nn.LayerNorm(self.output_dim)
        self.ff = nn.Sequential(
            nn.Linear(self.output_dim, self.fusion_hidden),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(self.fusion_hidden, self.output_dim),
            _dropout_or_identity(dropout),
        )

        # Diagnostics: accumulate detached branch-attention weights across
        # ``step()`` calls so external code (benchmark / smoke / future
        # logging) can read mean weights and entropy without recomputing the
        # forward. Buffers are non-persistent — checkpoints are unaffected.
        # ``float64`` so long horizons do not lose precision against the
        # large step counter.
        self.register_buffer(
            "_diag_branch_weight_accum",
            torch.zeros(3, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_diag_branch_steps",
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.diagnostics_enabled = False

    def reset_diagnostics(self, *, enabled: bool = True) -> None:
        """Zero the branch-attention accumulators. Call before a measurement window."""
        self._diag_branch_weight_accum.zero_()
        self._diag_branch_steps.zero_()
        self.diagnostics_enabled = bool(enabled)

    def disable_diagnostics(self) -> None:
        self.diagnostics_enabled = False

    @property
    def last_branch_weights_mean(self) -> Tensor | None:
        """Mean softmax weights ``[gru, retnet, mamba]`` across all ``step()``
        calls since the last ``reset_diagnostics()``. Returns ``None`` if no
        step has been observed yet.
        """
        steps = int(self._diag_branch_steps.item())
        if steps == 0:
            return None
        return self._diag_branch_weight_accum.detach() / float(steps)

    @property
    def last_branch_weights_entropy(self) -> float | None:
        """Entropy in nats of ``last_branch_weights_mean``. ``None`` if no
        step has been observed.
        """
        mean = self.last_branch_weights_mean
        if mean is None:
            return None
        probs = mean.clamp(min=1e-12)
        probs = probs / probs.sum()
        return float(-(probs * torch.log(probs)).sum().item())

    @property
    def gru_state_size(self) -> int:
        return self.branch_hidden

    @property
    def retnet_state_size(self) -> int:
        return self.branch_hidden

    @property
    def mamba_state_size(self) -> int:
        return int(self.mamba.state_size)

    @property
    def state_size(self) -> int:
        return self.gru_state_size + self.retnet_state_size + self.mamba_state_size

    def zero_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        ref_param = next(self.parameters())
        device = device or ref_param.device
        dtype = dtype or ref_param.dtype
        return torch.zeros(batch_size, self.state_size, device=device, dtype=dtype)

    def split_state(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if state.dim() != 2 or state.shape[-1] != self.state_size:
            raise ValueError(
                f"Hybrid state must have shape (batch, {self.state_size}), got {tuple(state.shape)}"
            )
        g = self.gru_state_size
        r = self.retnet_state_size
        return state[:, :g], state[:, g : g + r], state[:, g + r :]

    def merge_state(self, gru: Tensor, retnet: Tensor, mamba: Tensor) -> Tensor:
        return torch.cat([gru, retnet, mamba], dim=-1)

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        if tensor.dim() != 2:
            raise ValueError(
                f"HybridMambaRetNetGruCore.step expects (batch, input_dim), got {tuple(tensor.shape)}"
            )
        gru_state, retnet_state, mamba_state = self.split_state(state)
        gru_state = _to_dtype_if_needed(gru_state, tensor.dtype)
        retnet_state = _to_dtype_if_needed(retnet_state, tensor.dtype)
        mamba_state = _to_dtype_if_needed(mamba_state, tensor.dtype)

        new_gru_state = self.gru_cell(tensor, gru_state)
        retnet_out, new_retnet_state = self.retnet.step(tensor, retnet_state)
        mamba_out, new_mamba_state = self.mamba.step(tensor, mamba_state)

        # Normalize each branch so the softmax mixes comparable distributions
        # instead of being biased by raw magnitude. ``new_state`` keeps the
        # un-normalized recurrent states so the next step's recurrence math is
        # untouched.
        gru_branch = self.gru_branch_norm(new_gru_state)
        retnet_branch = self.retnet_branch_norm(retnet_out)
        mamba_branch = self.mamba_branch_norm(mamba_out)

        # Per-timestep cross-branch attention. Every branch sees every other
        # branch plus the stem input, so scores reflect relative usefulness
        # rather than each branch's own magnitude.
        scorer_in = torch.cat(
            [gru_branch, retnet_branch, mamba_branch, tensor], dim=-1
        )
        logits = self.branch_scorer(scorer_in)  # (B, 3)
        weights = torch.softmax(logits, dim=-1)  # (B, 3)
        if self.diagnostics_enabled:
            with torch.no_grad():
                self._diag_branch_weight_accum += weights.mean(dim=0).to(
                    self._diag_branch_weight_accum.dtype
                )
                self._diag_branch_steps += 1
        fused = (
            weights[:, 0:1] * gru_branch
            + weights[:, 1:2] * retnet_branch
            + weights[:, 2:3] * mamba_branch
        )  # (B, H)

        projected = self.fusion_proj(fused)
        output = self.norm(projected)
        output = output + self.ff(output)

        new_state = self.merge_state(new_gru_state, new_retnet_state, new_mamba_state)
        return output, new_state

    def forward_sequence(self, tensor_seq: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Batched sequence path for a contiguous segment (no resets inside).

        GRU and RetNet branches still iterate per-timestep to keep the
        recurrence numerically identical to ``step()``. The Mamba branch
        delegates to ``MambaFullLocalCore.forward_sequence`` for batched conv +
        projections. Branch normalization, the cross-branch scorer, fusion,
        and the FFN run batched over time.
        """
        if tensor_seq.dim() != 3:
            raise ValueError(
                f"HybridMambaRetNetGruCore.forward_sequence expects (batch, T, input_dim), "
                f"got {tuple(tensor_seq.shape)}"
            )
        batch, seq_len, _ = tensor_seq.shape
        if seq_len < 1:
            raise ValueError(f"forward_sequence requires T >= 1, got T={seq_len}")
        gru_state, retnet_state, mamba_state = self.split_state(state)
        gru_state = _to_dtype_if_needed(gru_state, tensor_seq.dtype)
        retnet_state = _to_dtype_if_needed(retnet_state, tensor_seq.dtype)
        mamba_state = _to_dtype_if_needed(mamba_state, tensor_seq.dtype)

        # GRU branch via batched cuDNN sequence path (shares GRUCell weights).
        gru_seq, new_gru_state = _gru_sequence_with_cell(
            self.gru_cell, tensor_seq, gru_state, training=self.training
        )

        # RetNet branch via closed-form scan fast-path.
        retnet_seq, new_retnet_state = self.retnet.forward_sequence(
            tensor_seq, retnet_state
        )

        # Mamba branch via batched fast-path.
        mamba_seq, new_mamba_state = self.mamba.forward_sequence(tensor_seq, mamba_state)

        # Batched branch norms, cross-branch scorer, fusion.
        gru_branch_seq = self.gru_branch_norm(gru_seq)
        retnet_branch_seq = self.retnet_branch_norm(retnet_seq)
        mamba_branch_seq = self.mamba_branch_norm(mamba_seq)

        scorer_in_seq = torch.cat(
            [gru_branch_seq, retnet_branch_seq, mamba_branch_seq, tensor_seq], dim=-1
        )
        logits_seq = self.branch_scorer(scorer_in_seq)  # (B, T, 3)
        weights_seq = torch.softmax(logits_seq, dim=-1)
        if self.diagnostics_enabled:
            with torch.no_grad():
                # Equivalent to stepwise: each timestep adds mean_batch(weights[t]).
                self._diag_branch_weight_accum += weights_seq.mean(dim=0).sum(dim=0).to(
                    self._diag_branch_weight_accum.dtype
                )
                self._diag_branch_steps += seq_len
        fused_seq = (
            weights_seq[..., 0:1] * gru_branch_seq
            + weights_seq[..., 1:2] * retnet_branch_seq
            + weights_seq[..., 2:3] * mamba_branch_seq
        )  # (B, T, H)

        projected_seq = self.fusion_proj(fused_seq)
        out_seq = self.norm(projected_seq)
        out_seq = out_seq + self.ff(out_seq)

        new_state = self.merge_state(new_gru_state, new_retnet_state, new_mamba_state)
        return out_seq, new_state


class HybridRetNetGruMambaGateCore(nn.Module):
    """Cheap hybrid: GRU + RetNet as parallel branches, Mamba-inspired
    selective SSM acting as a *gate / context adapter* (not a full third
    branch).

    Goal: keep selective input-dependent recurrence influence at a fraction of
    ``HybridMambaRetNetGruCore``'s update cost. No causal Conv1D. The SSM
    state stays small (per-channel scalar by default, configurable via
    ``gate_state_dim`` as a multiple of ``gate_hidden_dim``).

    Per-step pipeline:
      * ``gru_state_new = GRUCell(x, gru_state)``
      * ``retnet_out, retnet_state_new = RetNetTinyCore.step(x, retnet_state)``
      * ``x_proj = gate_input_proj(x)``
      * fused ``gate_xbc_proj(x_proj)`` split into
        ``dt = softplus(dt_raw).clamp(dt_min, dt_max)``, ``B`` and ``C``,
        ``A = -exp(A_log)``
      * ``dA = exp(dt * A)``, ``dB = dt * b``,
        ``new_gate_state = dA * gate_state + dB * x_proj``,
        ``gate_context = sum(new_gate_state * c) + D * x_proj`` -> ``SiLU``
      * ``logits = gate_logits_proj([gru_state_new, retnet_out, gate_context])``,
        ``weights = softmax(logits)`` (2-way: GRU vs RetNet)
      * ``fused = w_gru * gru_state_new + w_retnet * retnet_out + gate_residual_scale * residual_proj(gate_context)``
      * ``out = LayerNorm(fusion_proj(fused))``, ``out = out + FFN(out)``

    State flattened in ``actor_gru_h`` as
    ``[gru_state | retnet_state | gate_state]``. Diagnostic accumulators
    expose mean gate weights ``[w_gru, w_retnet]`` and their entropy.

    No external dependency, no Triton, no ``mamba-ssm``, no
    ``causal-conv1d``, no ``torch.compile``, no mixed precision.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        branch_hidden: int = 128,
        fusion_hidden: int = 192,
        gate_hidden_dim: int = 128,
        gate_state_dim: int = 128,
        gate_dt_min: float = 0.001,
        gate_dt_max: float = 0.1,
        gate_dt_init_floor: float = 1e-4,
        gate_residual_scale: float = 0.25,
        gate_min_branch_weight: float = 0.0,
        gate_temperature: float = 1.0,
        retnet_decay: float = 0.95,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if branch_hidden <= 0:
            raise ValueError(f"hybrid_branch_hidden_dim must be > 0, got {branch_hidden!r}")
        if fusion_hidden <= 0:
            raise ValueError(f"hybrid_fusion_hidden_dim must be > 0, got {fusion_hidden!r}")
        if gate_hidden_dim <= 0:
            raise ValueError(f"hybrid_gate_hidden_dim must be > 0, got {gate_hidden_dim!r}")
        if gate_state_dim <= 0:
            raise ValueError(f"hybrid_gate_state_dim must be > 0, got {gate_state_dim!r}")
        if gate_state_dim % gate_hidden_dim != 0:
            raise ValueError(
                "hybrid_gate_state_dim must be a multiple of hybrid_gate_hidden_dim, "
                f"got gate_state_dim={gate_state_dim}, gate_hidden_dim={gate_hidden_dim}"
            )
        if not (0.0 <= gate_residual_scale <= 1.0):
            raise ValueError(
                f"hybrid_gate_residual_scale must be in [0, 1], got {gate_residual_scale!r}"
            )
        if not (0.0 <= gate_min_branch_weight < 0.5):
            raise ValueError(
                "hybrid_gate_min_branch_weight must be in [0, 0.5), "
                f"got {gate_min_branch_weight!r}"
            )
        if gate_temperature <= 0.0:
            raise ValueError(
                f"hybrid_gate_temperature must be > 0, got {gate_temperature!r}"
            )
        if not (0.0 < gate_dt_min < gate_dt_max):
            raise ValueError(
                f"require 0 < gate_dt_min < gate_dt_max, got "
                f"dt_min={gate_dt_min}, dt_max={gate_dt_max}"
            )

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.branch_hidden = int(branch_hidden)
        self.fusion_hidden = int(fusion_hidden)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.gate_state_dim = int(gate_state_dim)
        self.d_state_per_channel = self.gate_state_dim // self.gate_hidden_dim
        self.gate_dt_min = float(gate_dt_min)
        self.gate_dt_max = float(gate_dt_max)
        self.gate_dt_init_floor = float(gate_dt_init_floor)
        self.gate_residual_scale = float(gate_residual_scale)
        self.gate_min_branch_weight = float(gate_min_branch_weight)
        self.gate_temperature = float(gate_temperature)

        # GRU + RetNet branches.
        self.gru_cell = nn.GRUCell(self.input_dim, self.branch_hidden)
        self.retnet = RetNetTinyCore(
            input_dim=self.input_dim,
            hidden_dim=self.branch_hidden,
            dropout=dropout,
            decay=float(retnet_decay),
        )

        # Mamba-inspired selective SSM gate (no conv).
        self.gate_input_proj = nn.Linear(self.input_dim, self.gate_hidden_dim)
        # Fused dt / B / C gate projection. This mirrors the MambaFullLocal
        # fused projection and removes two small Linear launches per collect
        # step without changing the math.
        self.gate_xbc_proj = nn.Linear(
            self.gate_hidden_dim,
            self.gate_hidden_dim + 2 * self.d_state_per_channel,
            bias=False,
        )
        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(self.gate_hidden_dim)
                * (math.log(self.gate_dt_max) - math.log(self.gate_dt_min))
                + math.log(self.gate_dt_min)
            ).clamp(min=self.gate_dt_init_floor)
            inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        self.gate_dt_bias = nn.Parameter(inv_dt)
        a_init = torch.arange(1, self.d_state_per_channel + 1, dtype=torch.float32)
        a_init = a_init.unsqueeze(0).expand(self.gate_hidden_dim, -1).contiguous()
        self.gate_A_log = nn.Parameter(torch.log(a_init))
        self.gate_D = nn.Parameter(torch.ones(self.gate_hidden_dim))

        # Per-branch LayerNorm so the gate scores comparable distributions.
        # Raw recurrent states still feed the next step; only the fusion path
        # uses the normalized branches.
        self.gru_branch_norm = nn.LayerNorm(self.branch_hidden)
        self.retnet_branch_norm = nn.LayerNorm(self.branch_hidden)

        # Gate fusion: 2-way softmax over GRU vs RetNet using gate context.
        self.gate_logits_proj = nn.Linear(
            self.branch_hidden + self.branch_hidden + self.gate_hidden_dim, 2
        )
        self.residual_proj = nn.Linear(self.gate_hidden_dim, self.branch_hidden)
        self.fusion_proj = nn.Linear(self.branch_hidden, self.output_dim)
        self.norm = nn.LayerNorm(self.output_dim)
        self.ff = nn.Sequential(
            nn.Linear(self.output_dim, self.fusion_hidden),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(self.fusion_hidden, self.output_dim),
            _dropout_or_identity(dropout),
        )

        # Diagnostics: accumulate detached gate weights [w_gru, w_retnet].
        # ``float64`` so long horizons do not lose precision.
        self.register_buffer(
            "_diag_gate_weight_accum",
            torch.zeros(2, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_diag_gate_raw_weight_accum",
            torch.zeros(2, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_diag_gate_steps",
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.diagnostics_enabled = False
        self._gate_a_matrix_cache: Tensor | None = None
        self._gate_a_matrix_cache_key: tuple[int, torch.dtype, torch.device] | None = None
        self.last_gate_raw_weights_tensor: Tensor | None = None
        self.last_gate_effective_weights_tensor: Tensor | None = None

    def reset_diagnostics(self, *, enabled: bool = True) -> None:
        self._diag_gate_weight_accum.zero_()
        self._diag_gate_raw_weight_accum.zero_()
        self._diag_gate_steps.zero_()
        self.diagnostics_enabled = bool(enabled)

    def disable_diagnostics(self) -> None:
        self.diagnostics_enabled = False

    @property
    def last_gate_weights_mean(self) -> Tensor | None:
        steps = int(self._diag_gate_steps.item())
        if steps == 0:
            return None
        return self._diag_gate_weight_accum.detach() / float(steps)

    @property
    def last_gate_raw_weights_mean(self) -> Tensor | None:
        steps = int(self._diag_gate_steps.item())
        if steps == 0:
            return None
        return self._diag_gate_raw_weight_accum.detach() / float(steps)

    @property
    def last_gate_weights_entropy(self) -> float | None:
        mean = self.last_gate_weights_mean
        if mean is None:
            return None
        probs = mean.clamp(min=1e-12)
        probs = probs / probs.sum()
        return float(-(probs * torch.log(probs)).sum().item())

    @property
    def last_gate_raw_weights_entropy(self) -> float | None:
        mean = self.last_gate_raw_weights_mean
        if mean is None:
            return None
        probs = mean.clamp(min=1e-12)
        probs = probs / probs.sum()
        return float(-(probs * torch.log(probs)).sum().item())

    @property
    def gru_state_size(self) -> int:
        return self.branch_hidden

    @property
    def retnet_state_size(self) -> int:
        return self.branch_hidden

    @property
    def gate_state_total(self) -> int:
        return self.gate_hidden_dim * self.d_state_per_channel

    @property
    def state_size(self) -> int:
        return self.gru_state_size + self.retnet_state_size + self.gate_state_total

    def zero_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        ref = next(self.parameters())
        device = device or ref.device
        dtype = dtype or ref.dtype
        return torch.zeros(batch_size, self.state_size, device=device, dtype=dtype)

    def split_state(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if state.dim() != 2 or state.shape[-1] != self.state_size:
            raise ValueError(
                f"Hybrid mamba-gate state must have shape (batch, {self.state_size}), "
                f"got {tuple(state.shape)}"
            )
        g = self.gru_state_size
        r = self.retnet_state_size
        batch = state.shape[0]
        gate_flat = state[:, g + r :]
        gate = gate_flat.reshape(batch, self.gate_hidden_dim, self.d_state_per_channel)
        return state[:, :g], state[:, g : g + r], gate

    def merge_state(self, gru: Tensor, retnet: Tensor, gate: Tensor) -> Tensor:
        return torch.cat(
            [gru, retnet, gate.reshape(gate.shape[0], -1)],
            dim=-1,
        )

    def _project_gate_dt_b_c(self, x_proj: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project gate features to dt, B, C with one Linear call."""
        xbc = self.gate_xbc_proj(x_proj)
        dt_raw = xbc[..., : self.gate_hidden_dim] + self.gate_dt_bias
        b_start = self.gate_hidden_dim
        c_start = b_start + self.d_state_per_channel
        dt = F.softplus(dt_raw).clamp(min=self.gate_dt_min, max=self.gate_dt_max)
        b = xbc[..., b_start:c_start]
        c = xbc[..., c_start:]
        return dt, b, c

    def _apply_branch_floor(self, weights: Tensor) -> Tensor:
        floor = float(self.gate_min_branch_weight)
        if floor <= 0.0:
            return weights
        return weights * (1.0 - 2.0 * floor) + floor

    def _negative_gate_a_matrix(self, reference: Tensor) -> Tensor:
        """Return ``-exp(gate_A_log)`` with a no-grad versioned cache."""
        if torch.is_grad_enabled():
            return -_to_dtype_if_needed(torch.exp(self.gate_A_log), reference.dtype)
        cache_key = (self.gate_A_log._version, reference.dtype, reference.device)
        if (
            self._gate_a_matrix_cache is None
            or self._gate_a_matrix_cache_key != cache_key
        ):
            self._gate_a_matrix_cache = -_to_dtype_device_if_needed(
                torch.exp(self.gate_A_log),
                dtype=reference.dtype,
                device=reference.device,
            )
            self._gate_a_matrix_cache_key = cache_key
        return self._gate_a_matrix_cache

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Migrate pre-fusion gate dt/B/C checkpoints if encountered."""
        fused_key = prefix + "gate_xbc_proj.weight"
        dt_bias_key = prefix + "gate_dt_bias"
        old_dt_weight_key = prefix + "gate_dt_proj.weight"
        old_dt_bias_key = prefix + "gate_dt_proj.bias"
        old_b_weight_key = prefix + "gate_b_proj.weight"
        old_c_weight_key = prefix + "gate_c_proj.weight"
        old_keys = (
            old_dt_weight_key,
            old_dt_bias_key,
            old_b_weight_key,
            old_c_weight_key,
        )
        if fused_key not in state_dict and all(key in state_dict for key in old_keys):
            state_dict[fused_key] = torch.cat(
                [
                    state_dict[old_dt_weight_key],
                    state_dict[old_b_weight_key],
                    state_dict[old_c_weight_key],
                ],
                dim=0,
            )
            state_dict[dt_bias_key] = state_dict[old_dt_bias_key]
            for key in old_keys:
                state_dict.pop(key, None)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        if tensor.dim() != 2:
            raise ValueError(
                f"HybridRetNetGruMambaGateCore.step expects (batch, input_dim), got {tuple(tensor.shape)}"
            )
        gru_state, retnet_state, gate_state = self.split_state(state)
        gru_state = _to_dtype_if_needed(gru_state, tensor.dtype)
        retnet_state = _to_dtype_if_needed(retnet_state, tensor.dtype)
        gate_state = _to_dtype_if_needed(gate_state, tensor.dtype)

        new_gru_state = self.gru_cell(tensor, gru_state)
        retnet_out, new_retnet_state = self.retnet.step(tensor, retnet_state)

        # Normalize branches so the gate compares comparable distributions.
        # ``new_state`` keeps the un-normalized recurrent states so the next
        # step's recurrence math is untouched.
        gru_branch = self.gru_branch_norm(new_gru_state)
        retnet_branch = self.retnet_branch_norm(retnet_out)

        # Selective SSM gate (no conv).
        x_proj = self.gate_input_proj(tensor)  # (B, gate_hidden)
        dt, b, c = self._project_gate_dt_b_c(x_proj)
        a_matrix = self._negative_gate_a_matrix(tensor)  # (gate_hidden, d_state)
        dA = torch.exp(dt.unsqueeze(-1) * a_matrix.unsqueeze(0))  # (B, gate_hidden, d_state)
        dB = dt.unsqueeze(-1) * b.unsqueeze(1)  # (B, gate_hidden, d_state)
        new_gate_state = dA * gate_state + dB * x_proj.unsqueeze(-1)
        gate_d = _to_dtype_if_needed(self.gate_D, tensor.dtype)
        gate_context = (new_gate_state * c.unsqueeze(1)).sum(dim=-1) + gate_d * x_proj
        gate_context = torch.nn.functional.silu(gate_context)  # (B, gate_hidden)

        # 2-way fusion weights between GRU and RetNet, scored from normalized
        # branches + gate context.
        gate_logits = self.gate_logits_proj(
            torch.cat([gru_branch, retnet_branch, gate_context], dim=-1)
        )  # (B, 2)
        raw_weights = torch.softmax(gate_logits / self.gate_temperature, dim=-1)
        weights = self._apply_branch_floor(raw_weights)
        self.last_gate_raw_weights_tensor = raw_weights
        self.last_gate_effective_weights_tensor = weights
        if self.diagnostics_enabled:
            with torch.no_grad():
                self._diag_gate_raw_weight_accum += raw_weights.mean(dim=0).to(
                    self._diag_gate_raw_weight_accum.dtype
                )
                self._diag_gate_weight_accum += weights.mean(dim=0).to(
                    self._diag_gate_weight_accum.dtype
                )
                self._diag_gate_steps += 1

        fused = weights[:, 0:1] * gru_branch + weights[:, 1:2] * retnet_branch
        fused = fused + self.gate_residual_scale * self.residual_proj(gate_context)

        projected = self.fusion_proj(fused)
        output = self.norm(projected)
        output = output + self.ff(output)

        new_state = self.merge_state(new_gru_state, new_retnet_state, new_gate_state)
        return output, new_state

    def forward_sequence(self, tensor_seq: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Batched sequence path for a contiguous segment (no resets inside).

        GRU and RetNet branches still iterate per-timestep. The Mamba-gate
        SSM batches its projections in time but keeps the scan sequential.
        Branch norms, gate logits, fusion and FFN run batched.
        """
        if tensor_seq.dim() != 3:
            raise ValueError(
                f"HybridRetNetGruMambaGateCore.forward_sequence expects "
                f"(batch, T, input_dim), got {tuple(tensor_seq.shape)}"
            )
        batch, seq_len, _ = tensor_seq.shape
        if seq_len < 1:
            raise ValueError(f"forward_sequence requires T >= 1, got T={seq_len}")
        gru_state, retnet_state, gate_state = self.split_state(state)
        gru_state = _to_dtype_if_needed(gru_state, tensor_seq.dtype)
        retnet_state = _to_dtype_if_needed(retnet_state, tensor_seq.dtype)
        gate_state = _to_dtype_if_needed(gate_state, tensor_seq.dtype)

        # GRU branch via batched cuDNN sequence path (shares GRUCell weights).
        gru_seq, new_gru_state = _gru_sequence_with_cell(
            self.gru_cell, tensor_seq, gru_state, training=self.training
        )

        # RetNet branch via closed-form scan fast-path.
        retnet_seq, new_retnet_state = self.retnet.forward_sequence(
            tensor_seq, retnet_state
        )

        # Gate SSM with batched projections, sequential scan.
        x_proj_seq = self.gate_input_proj(tensor_seq)  # (B, T, gate_hidden)
        dt_seq, b_seq, c_seq = self._project_gate_dt_b_c(x_proj_seq)

        a_matrix = self._negative_gate_a_matrix(tensor_seq)
        dA_seq = torch.exp(dt_seq.unsqueeze(-1) * a_matrix)
        dB_seq = dt_seq.unsqueeze(-1) * b_seq.unsqueeze(2)
        D_vec = _to_dtype_if_needed(self.gate_D, tensor_seq.dtype)

        s = gate_state
        gate_ctxs = []
        for t in range(seq_len):
            s = dA_seq[:, t] * s + dB_seq[:, t] * x_proj_seq[:, t].unsqueeze(-1)
            ctx_t = (s * c_seq[:, t].unsqueeze(1)).sum(dim=-1) + D_vec * x_proj_seq[:, t]
            gate_ctxs.append(F.silu(ctx_t))
        gate_context_seq = torch.stack(gate_ctxs, dim=1)
        new_gate_state = s

        gru_branch_seq = self.gru_branch_norm(gru_seq)
        retnet_branch_seq = self.retnet_branch_norm(retnet_seq)

        gate_logits_seq = self.gate_logits_proj(
            torch.cat([gru_branch_seq, retnet_branch_seq, gate_context_seq], dim=-1)
        )  # (B, T, 2)
        raw_weights_seq = torch.softmax(gate_logits_seq / self.gate_temperature, dim=-1)
        weights_seq = self._apply_branch_floor(raw_weights_seq)
        self.last_gate_raw_weights_tensor = raw_weights_seq
        self.last_gate_effective_weights_tensor = weights_seq
        if self.diagnostics_enabled:
            with torch.no_grad():
                self._diag_gate_raw_weight_accum += raw_weights_seq.mean(dim=0).sum(dim=0).to(
                    self._diag_gate_raw_weight_accum.dtype
                )
                self._diag_gate_weight_accum += weights_seq.mean(dim=0).sum(dim=0).to(
                    self._diag_gate_weight_accum.dtype
                )
                self._diag_gate_steps += seq_len

        fused_seq = (
            weights_seq[..., 0:1] * gru_branch_seq
            + weights_seq[..., 1:2] * retnet_branch_seq
        )
        fused_seq = fused_seq + self.gate_residual_scale * self.residual_proj(gate_context_seq)

        projected_seq = self.fusion_proj(fused_seq)
        out_seq = self.norm(projected_seq)
        out_seq = out_seq + self.ff(out_seq)

        new_state = self.merge_state(new_gru_state, new_retnet_state, new_gate_state)
        return out_seq, new_state


class GruRetNetConcatCore(nn.Module):
    """Run83 long-context probe: GRU short memory + RetNet long context.

    There is deliberately no competitive gate here. Both branches always update
    recurrent state; dropout masks only the fusion contribution during training,
    not the states. This removes the gate death-spiral where a low RetNet weight
    also kills RetNet gradients.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        branch_hidden: int = 128,
        fusion_hidden: int = 192,
        retnet_decay: float = 0.95,
        dropout: float = 0.0,
        drop_gru_prob: float = 0.0,
        drop_long_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if branch_hidden <= 0:
            raise ValueError(f"branch_hidden must be > 0, got {branch_hidden!r}")
        if fusion_hidden <= 0:
            raise ValueError(f"fusion_hidden must be > 0, got {fusion_hidden!r}")
        if not (0.0 <= drop_gru_prob < 1.0):
            raise ValueError(f"drop_gru_prob must be in [0, 1), got {drop_gru_prob!r}")
        if not (0.0 <= drop_long_prob < 1.0):
            raise ValueError(f"drop_long_prob must be in [0, 1), got {drop_long_prob!r}")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.branch_hidden = int(branch_hidden)
        self.drop_gru_prob = float(drop_gru_prob)
        self.drop_long_prob = float(drop_long_prob)
        self.force_zero_long_branch = False
        self.gru = nn.GRU(self.input_dim, self.branch_hidden, batch_first=True)
        self.retnet = RetNetTinyCore(
            input_dim=self.input_dim,
            hidden_dim=self.branch_hidden,
            dropout=dropout,
            decay=float(retnet_decay),
        )
        self.gru_norm = nn.LayerNorm(self.branch_hidden)
        self.retnet_norm = nn.LayerNorm(self.branch_hidden)
        self.fusion = nn.Sequential(
            nn.Linear(self.branch_hidden * 2, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(fusion_hidden, self.output_dim),
        )
        self.norm = nn.LayerNorm(self.output_dim)
        self.ff = nn.Sequential(
            nn.Linear(self.output_dim, fusion_hidden),
            nn.SiLU(),
            _dropout_or_identity(dropout),
            nn.Linear(fusion_hidden, self.output_dim),
            _dropout_or_identity(dropout),
        )

    @property
    def state_size(self) -> int:
        return self.branch_hidden * 2

    def split_state(self, state: Tensor) -> tuple[Tensor, Tensor]:
        if state.dim() != 2 or state.shape[-1] != self.state_size:
            raise ValueError(
                f"GruRetNetConcatCore state must have shape (batch, {self.state_size}), "
                f"got {tuple(state.shape)}"
            )
        return state[:, : self.branch_hidden], state[:, self.branch_hidden :]

    def merge_state(self, gru: Tensor, retnet: Tensor) -> Tensor:
        return torch.cat([gru, retnet], dim=-1)

    def _apply_branch_dropout(self, gru_branch: Tensor, long_branch: Tensor) -> tuple[Tensor, Tensor]:
        if self.training and self.drop_gru_prob > 0.0:
            keep = torch.rand(
                (*gru_branch.shape[:-1], 1),
                device=gru_branch.device,
                dtype=gru_branch.dtype,
            ) >= self.drop_gru_prob
            gru_branch = gru_branch * keep.to(gru_branch.dtype) / (1.0 - self.drop_gru_prob)
        if self.training and self.drop_long_prob > 0.0:
            keep = torch.rand(
                (*long_branch.shape[:-1], 1),
                device=long_branch.device,
                dtype=long_branch.dtype,
            ) >= self.drop_long_prob
            long_branch = long_branch * keep.to(long_branch.dtype) / (1.0 - self.drop_long_prob)
        if bool(self.force_zero_long_branch):
            long_branch = torch.zeros_like(long_branch)
        return gru_branch, long_branch

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if tensor.dim() != 2:
            raise ValueError(f"GruRetNetConcatCore.step expects (batch, input_dim), got {tuple(tensor.shape)}")
        gru_state, retnet_state = self.split_state(state)
        gru_state = _to_dtype_if_needed(gru_state, tensor.dtype)
        retnet_state = _to_dtype_if_needed(retnet_state, tensor.dtype)
        gru_out_seq, new_gru_state_3d = self.gru(
            tensor.unsqueeze(1),
            gru_state.unsqueeze(0).contiguous(),
        )
        gru_out = gru_out_seq[:, 0]
        new_gru_state = new_gru_state_3d.squeeze(0)
        long_out, new_retnet_state = self.retnet.step(tensor, retnet_state)
        gru_branch = self.gru_norm(gru_out)
        long_branch = self.retnet_norm(long_out)
        fused_gru, fused_long = self._apply_branch_dropout(gru_branch, long_branch)
        fused = self.fusion(torch.cat([fused_gru, fused_long], dim=-1))
        output = self.norm(fused)
        output = output + self.ff(output)
        return output, self.merge_state(new_gru_state, new_retnet_state), long_branch

    def forward_sequence(self, tensor_seq: Tensor, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if tensor_seq.dim() != 3:
            raise ValueError(
                f"GruRetNetConcatCore.forward_sequence expects (batch, T, input_dim), got {tuple(tensor_seq.shape)}"
            )
        gru_state, retnet_state = self.split_state(state)
        gru_state = _to_dtype_if_needed(gru_state, tensor_seq.dtype)
        retnet_state = _to_dtype_if_needed(retnet_state, tensor_seq.dtype)
        gru_seq, new_gru_state = self.gru(tensor_seq, gru_state.unsqueeze(0).contiguous())
        long_seq, new_retnet_state = self.retnet.forward_sequence(tensor_seq, retnet_state)
        gru_branch_seq = self.gru_norm(gru_seq)
        long_branch_seq = self.retnet_norm(long_seq)
        fused_gru_seq, fused_long_seq = self._apply_branch_dropout(gru_branch_seq, long_branch_seq)
        fused_seq = self.fusion(torch.cat([fused_gru_seq, fused_long_seq], dim=-1))
        output_seq = self.norm(fused_seq)
        output_seq = output_seq + self.ff(output_seq)
        new_state = self.merge_state(new_gru_state.squeeze(0), new_retnet_state)
        return output_seq, new_state, long_branch_seq


class XLSTMCore(nn.Module):
    """Legacy CIFG residual LSTM exposed by the ``xlstm`` config alias.

    This local core is not the canonical sLSTM/mLSTM architecture from the
    xLSTM paper. The historical alias is retained for checkpoint compatibility.
    Its implementation uses stacked coupled input/forget gates, residual
    projections and a feed-forward block per layer.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        expansion: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = max(1, int(num_layers))
        self.expansion = max(1, int(expansion))

        layer_input_dims = [self.input_dim] + [self.hidden_dim] * (self.num_layers - 1)
        self.gates = nn.ModuleList(
            nn.Linear(layer_dim + self.hidden_dim, 4 * self.hidden_dim)
            for layer_dim in layer_input_dims
        )
        self.skip_projections = nn.ModuleList(
            nn.Identity() if layer_dim == self.hidden_dim else nn.Linear(layer_dim, self.hidden_dim)
            for layer_dim in layer_input_dims
        )
        self.cell_norms = nn.ModuleList(nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers))
        self.output_norms = nn.ModuleList(nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers))
        self.ff_norms = nn.ModuleList(nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers))
        self.ffs = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.hidden_dim, self.expansion * self.hidden_dim),
                nn.SiLU(),
                _dropout_or_identity(dropout),
                nn.Linear(self.expansion * self.hidden_dim, self.hidden_dim),
            )
            for _ in range(self.num_layers)
        )
        self.dropout = _dropout_or_identity(dropout)
        self._reset_parameters()

    @property
    def state_size(self) -> int:
        return self.num_layers * 2 * self.hidden_dim

    def _reset_parameters(self) -> None:
        for gate in self.gates:
            nn.init.xavier_uniform_(gate.weight)
            nn.init.zeros_(gate.bias)
            # Bias the normalized pair toward memory retention at startup.
            gate.bias.data[self.hidden_dim : 2 * self.hidden_dim].fill_(1.0)

    def split_state(self, state: Tensor) -> tuple[Tensor, Tensor]:
        if state.dim() != 2 or state.shape[-1] != self.state_size:
            raise ValueError(
                f"XLSTMCore state must have shape (batch, {self.state_size}), got {tuple(state.shape)}"
            )
        batch_size = state.shape[0]
        view = state.reshape(batch_size, self.num_layers, 2, self.hidden_dim)
        h = view[:, :, 0, :].transpose(0, 1).contiguous()
        c = view[:, :, 1, :].transpose(0, 1).contiguous()
        return h, c

    def merge_state(self, h: Tensor, c: Tensor) -> Tensor:
        state = torch.stack((h.transpose(0, 1), c.transpose(0, 1)), dim=2)
        return state.reshape(state.shape[0], self.state_size)

    def _step_layers(
        self,
        tensor: Tensor,
        h_layers: list[Tensor],
        c_layers: list[Tensor],
    ) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        x = tensor
        next_h: list[Tensor] = []
        next_c: list[Tensor] = []
        modules = zip(
            self.gates,
            self.skip_projections,
            self.cell_norms,
            self.output_norms,
            self.ff_norms,
            self.ffs,
        )
        for layer_idx, (gate, skip_projection, cell_norm, output_norm, ff_norm, ff) in enumerate(modules):
            h_prev = h_layers[layer_idx]
            c_prev = c_layers[layer_idx]
            gate_logits = gate(torch.cat([x, h_prev], dim=-1))
            input_logit, forget_logit, candidate_logit, output_logit = gate_logits.chunk(4, dim=-1)
            input_gate = torch.sigmoid(input_logit - forget_logit)
            forget_gate = 1.0 - input_gate
            candidate = torch.tanh(candidate_logit)
            output_gate = torch.sigmoid(output_logit)
            c_t = forget_gate * c_prev + input_gate * candidate
            h_t = output_gate * torch.tanh(cell_norm(c_t))
            residual = skip_projection(x)
            x = output_norm(residual + self.dropout(h_t))
            x = x + ff(ff_norm(x))
            next_h.append(h_t)
            next_c.append(c_t)
        return x, next_h, next_c

    def step(self, tensor: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        h_layers_tensor, c_layers_tensor = self.split_state(state)
        h_layers = list(h_layers_tensor.unbind(0))
        c_layers = list(c_layers_tensor.unbind(0))
        x, next_h, next_c = self._step_layers(tensor, h_layers, c_layers)
        h = torch.stack(next_h, dim=0)
        c = torch.stack(next_c, dim=0)
        return x, self.merge_state(h, c)

    def forward_sequence(self, tensor_seq: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        if tensor_seq.dim() != 3:
            raise ValueError(
                f"XLSTMCore.forward_sequence expects (batch, T, input_dim), got {tuple(tensor_seq.shape)}"
            )
        outputs = []
        h_layers_tensor, c_layers_tensor = self.split_state(state)
        h_layers = list(h_layers_tensor.unbind(0))
        c_layers = list(c_layers_tensor.unbind(0))
        gates = self.gates
        skip_projections = self.skip_projections
        cell_norms = self.cell_norms
        output_norms = self.output_norms
        ff_norms = self.ff_norms
        ffs = self.ffs
        for step_idx in range(tensor_seq.shape[1]):
            x = tensor_seq[:, step_idx, :]
            next_h: list[Tensor] = []
            next_c: list[Tensor] = []
            for layer_idx in range(self.num_layers):
                h_prev = h_layers[layer_idx]
                c_prev = c_layers[layer_idx]
                gate_logits = gates[layer_idx](torch.cat([x, h_prev], dim=-1))
                input_logit, forget_logit, candidate_logit, output_logit = gate_logits.chunk(4, dim=-1)
                input_gate = torch.sigmoid(input_logit - forget_logit)
                forget_gate = 1.0 - input_gate
                candidate = torch.tanh(candidate_logit)
                output_gate = torch.sigmoid(output_logit)
                c_t = forget_gate * c_prev + input_gate * candidate
                h_t = output_gate * torch.tanh(cell_norms[layer_idx](c_t))
                residual = skip_projections[layer_idx](x)
                x = output_norms[layer_idx](residual + self.dropout(h_t))
                x = x + ffs[layer_idx](ff_norms[layer_idx](x))
                next_h.append(h_t)
                next_c.append(c_t)
            h_layers = next_h
            c_layers = next_c
            outputs.append(x.unsqueeze(1))
        h = torch.stack(h_layers, dim=0)
        c = torch.stack(c_layers, dim=0)
        return torch.cat(outputs, dim=1), self.merge_state(h, c)


class PolicyV1(nn.Module):
    """Actor-critic policy with shared actor recurrence and a critic-only GRU."""

    def __init__(self, config: PolicyV1Config) -> None:
        super().__init__()
        if config.actor_sequence_core not in {
            "lstm_gru",
            "gru_only",
            "retnet_tiny",
            "retnet_wide",
            "mamba_tiny",
            "mamba_full_local",
            "xlstm",
            "hybrid_mamba_retnet_gru",
            "hybrid_retnet_gru_mambagate",
            "gru_retnet_concat",
        }:
            raise ValueError(
                "actor_sequence_core must be one of "
                "{'lstm_gru', 'gru_only', 'retnet_tiny', 'retnet_wide', 'mamba_tiny', "
                "'mamba_full_local', 'xlstm', 'hybrid_mamba_retnet_gru', "
                "'hybrid_retnet_gru_mambagate', 'gru_retnet_concat'}, "
                f"got {config.actor_sequence_core!r}."
            )
        if bool(config.purpose_action_heads_enabled):
            expected_management_dim = 1 + int(config.management_slot_count)
            if int(config.management_operational_dim) != expected_management_dim:
                raise ValueError(
                    "management_operational_dim must equal 1 + management_slot_count when "
                    "purpose_action_heads_enabled is set, got "
                    f"{config.management_operational_dim} and {config.management_slot_count}."
                )
        self.config = config

        market_reference_dim = int(config.market_implicit_zero_reference_dim)
        if market_reference_dim > 0:
            self.market_norm: nn.Module = ImplicitZeroFeatureLayerNorm(
                config.market_features_dim,
                market_reference_dim,
                config.market_implicit_zero_keep_indices,
            )
            normalized_market_dim = int(config.market_features_dim) + 1
        else:
            if config.market_implicit_zero_keep_indices:
                raise ValueError(
                    "market_implicit_zero_keep_indices requires "
                    "market_implicit_zero_reference_dim > 0."
                )
            self.market_norm = nn.LayerNorm(config.market_features_dim)
            normalized_market_dim = int(config.market_features_dim)
        position_legacy_dim = int(config.position_legacy_dim)
        if position_legacy_dim > 0:
            if position_legacy_dim >= int(config.position_features_dim):
                raise ValueError(
                    "position_legacy_dim must be smaller than position_features_dim, got "
                    f"{position_legacy_dim} and {config.position_features_dim}."
                )
            self.position_norm: nn.Module = SplitBlockLayerNorm(
                position_legacy_dim,
                int(config.position_features_dim) - position_legacy_dim,
            )
        else:
            self.position_norm = nn.LayerNorm(config.position_features_dim)
        self.bypass_norm = nn.LayerNorm(config.bypass_features_dim)

        actor_input_dim = normalized_market_dim + config.position_features_dim
        critic_input_dim = (
            normalized_market_dim + config.position_features_dim + config.bypass_features_dim
        )
        if bool(config.critic_uses_oracle_feature):
            critic_input_dim += ORACLE_FEATURE_DIM

        self.actor_stem = FeedForwardBlock(
            actor_input_dim,
            config.actor_stem_dim,
            config.actor_stem_dim,
            config.dropout,
        )
        self.actor_xlstm: XLSTMCore | None = None
        if config.actor_sequence_core == "lstm_gru":
            self.actor_lstm = nn.LSTM(
                input_size=config.actor_stem_dim,
                hidden_size=config.actor_lstm_hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.actor_gru = nn.GRU(
                input_size=config.actor_lstm_hidden_dim,
                hidden_size=config.actor_gru_hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.actor_retnet = None
            self.actor_mamba = None
            self.actor_mamba_full = None
            self.actor_hybrid = None
            self.actor_mambagate = None
            self.actor_long_context = None
        elif config.actor_sequence_core == "gru_only":
            self.actor_lstm = None
            self.actor_gru = nn.GRU(
                input_size=config.actor_stem_dim,
                hidden_size=config.actor_gru_hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.actor_retnet = None
            self.actor_mamba = None
            self.actor_mamba_full = None
            self.actor_hybrid = None
            self.actor_mambagate = None
            self.actor_long_context = None
        elif config.actor_sequence_core in {"retnet_tiny", "retnet_wide"}:
            self.actor_lstm = None
            self.actor_gru = None
            retnet_cls = RetNetWideCore if config.actor_sequence_core == "retnet_wide" else RetNetTinyCore
            self.actor_retnet = retnet_cls(
                input_dim=config.actor_stem_dim,
                hidden_dim=config.actor_gru_hidden_dim,
                dropout=config.dropout,
                decay=config.actor_retnet_decay,
            )
            self.actor_mamba = None
            self.actor_mamba_full = None
            self.actor_hybrid = None
            self.actor_mambagate = None
            self.actor_long_context = None
        elif config.actor_sequence_core == "mamba_tiny":
            self.actor_lstm = None
            self.actor_gru = None
            self.actor_retnet = None
            self.actor_mamba = MambaTinyCore(
                input_dim=config.actor_stem_dim,
                hidden_dim=config.actor_gru_hidden_dim,
                dropout=config.dropout,
                decay=config.actor_mamba_decay,
            )
            self.actor_mamba_full = None
            self.actor_hybrid = None
            self.actor_mambagate = None
            self.actor_long_context = None
        elif config.actor_sequence_core == "mamba_full_local":
            self.actor_lstm = None
            self.actor_gru = None
            self.actor_retnet = None
            self.actor_mamba = None
            self.actor_mamba_full = MambaFullLocalCore(
                input_dim=config.actor_stem_dim,
                hidden_dim=config.actor_gru_hidden_dim,
                d_state=config.actor_mamba_d_state,
                expand=config.actor_mamba_expand,
                conv_kernel=config.actor_mamba_conv_kernel,
                dt_min=config.actor_mamba_dt_min,
                dt_max=config.actor_mamba_dt_max,
                dt_init_floor=config.actor_mamba_dt_init_floor,
                dropout=config.dropout,
            )
            self.actor_hybrid = None
            self.actor_mambagate = None
            self.actor_long_context = None
        elif config.actor_sequence_core == "xlstm":
            self.actor_lstm = None
            self.actor_gru = None
            self.actor_retnet = None
            self.actor_mamba = None
            self.actor_mamba_full = None
            self.actor_hybrid = None
            self.actor_mambagate = None
            self.actor_long_context = None
            self.actor_xlstm = XLSTMCore(
                input_dim=config.actor_stem_dim,
                hidden_dim=config.actor_gru_hidden_dim,
                num_layers=config.actor_xlstm_layers,
                expansion=config.actor_xlstm_expansion,
                dropout=config.dropout,
            )
        elif config.actor_sequence_core == "hybrid_mamba_retnet_gru":
            self.actor_lstm = None
            self.actor_gru = None
            self.actor_retnet = None
            self.actor_mamba = None
            self.actor_mamba_full = None
            self.actor_hybrid = HybridMambaRetNetGruCore(
                input_dim=config.actor_stem_dim,
                output_dim=config.actor_gru_hidden_dim,
                branch_hidden=config.hybrid_branch_hidden_dim,
                fusion_hidden=config.hybrid_fusion_hidden_dim,
                mamba_d_state=config.hybrid_mamba_d_state,
                mamba_expand=config.hybrid_mamba_expand,
                mamba_conv_kernel=config.hybrid_mamba_conv_kernel,
                retnet_decay=config.hybrid_retnet_decay,
                mamba_dt_min=config.actor_mamba_dt_min,
                mamba_dt_max=config.actor_mamba_dt_max,
                mamba_dt_init_floor=config.actor_mamba_dt_init_floor,
                dropout=config.dropout,
            )
            self.actor_mambagate = None
            self.actor_long_context = None
        elif config.actor_sequence_core == "hybrid_retnet_gru_mambagate":
            self.actor_lstm = None
            self.actor_gru = None
            self.actor_retnet = None
            self.actor_mamba = None
            self.actor_mamba_full = None
            self.actor_hybrid = None
            self.actor_mambagate = HybridRetNetGruMambaGateCore(
                input_dim=config.actor_stem_dim,
                output_dim=config.actor_gru_hidden_dim,
                branch_hidden=config.hybrid_branch_hidden_dim,
                fusion_hidden=config.hybrid_fusion_hidden_dim,
                gate_hidden_dim=config.hybrid_gate_hidden_dim,
                gate_state_dim=config.hybrid_gate_state_dim,
                gate_dt_min=config.hybrid_gate_dt_min,
                gate_dt_max=config.hybrid_gate_dt_max,
                gate_dt_init_floor=config.actor_mamba_dt_init_floor,
                gate_residual_scale=config.hybrid_gate_residual_scale,
                gate_min_branch_weight=config.hybrid_gate_min_branch_weight,
                gate_temperature=config.hybrid_gate_temperature,
                retnet_decay=config.hybrid_retnet_decay,
                dropout=config.dropout,
            )
            self.actor_long_context = None
        else:
            self.actor_lstm = None
            self.actor_gru = None
            self.actor_retnet = None
            self.actor_mamba = None
            self.actor_mamba_full = None
            self.actor_hybrid = None
            self.actor_mambagate = None
            self.actor_long_context = GruRetNetConcatCore(
                input_dim=config.actor_stem_dim,
                output_dim=config.actor_gru_hidden_dim,
                branch_hidden=config.hybrid_branch_hidden_dim,
                fusion_hidden=config.hybrid_fusion_hidden_dim,
                retnet_decay=config.hybrid_retnet_decay,
                dropout=config.dropout,
                drop_gru_prob=config.long_context_drop_gru_prob,
                drop_long_prob=config.long_context_drop_long_prob,
            )

        self.bypass_projector = FeedForwardBlock(
            config.bypass_features_dim,
            config.bypass_hidden_dim,
            config.bypass_hidden_dim,
            config.dropout,
        )
        self.bypass_gate = nn.Sequential(
            nn.Linear(config.actor_gru_hidden_dim + config.bypass_hidden_dim, config.bypass_hidden_dim),
            nn.Sigmoid(),
        )
        self.position_projector = FeedForwardBlock(
            config.position_features_dim,
            config.position_hidden_dim,
            config.position_hidden_dim,
            config.dropout,
        )
        oracle_input_dim = config.actor_gru_hidden_dim + config.bypass_hidden_dim
        actor_fusion_input_dim = oracle_input_dim

        self.actor_fusion = FeedForwardBlock(
            actor_fusion_input_dim,
            config.actor_fusion_dim,
            config.actor_fusion_dim,
            config.dropout,
        )
        self.oracle_actor_adapter = FeedForwardBlock(
            ORACLE_FEATURE_DIM + oracle_input_dim,
            config.oracle_adapter_hidden_dim,
            2,
            config.dropout,
        )
        self.oracle_entry_residual_adapter: FeedForwardBlock | None = (
            FeedForwardBlock(
                ORACLE_FEATURE_DIM,
                config.oracle_entry_residual_hidden_dim,
                config.entry_operational_dim,
                config.dropout,
            )
            if bool(config.oracle_entry_residual_enabled)
            else None
        )

        entry_base_input_dim = config.actor_fusion_dim + (
            config.position_hidden_dim if bool(config.entry_uses_position_embedding) else 0
        )
        entry_input_dim = entry_base_input_dim
        management_input_dim = config.actor_fusion_dim + config.position_hidden_dim
        decision_aux_dim = ORACLE_FEATURE_DIM + 2 + 2 + (2 * ENTRY_OUTCOME_DIM)
        self.decision_aux_dim = decision_aux_dim
        if bool(config.decision_fusion_enabled):
            self.entry_decision_fusion: FeedForwardBlock | None = FeedForwardBlock(
                entry_base_input_dim + decision_aux_dim,
                config.decision_fusion_hidden_dim,
                entry_input_dim,
                config.dropout,
            )
            self.management_decision_fusion: FeedForwardBlock | None = FeedForwardBlock(
                management_input_dim + decision_aux_dim,
                config.decision_fusion_hidden_dim,
                management_input_dim,
                config.dropout,
            )
        else:
            self.entry_decision_fusion = None
            self.management_decision_fusion = None

        self.entry_operational_head = (
            PurposeEntryOperationalHead(
                entry_input_dim,
                config.head_hidden_dim,
                config.dropout,
            )
            if bool(config.purpose_action_heads_enabled)
            else HeadBlock(
                entry_input_dim,
                config.head_hidden_dim,
                config.entry_operational_dim,
                config.dropout,
            )
        )
        self.entry_semantic_head: HeadBlock | None = (
            HeadBlock(
                entry_input_dim,
                config.head_hidden_dim,
                config.entry_semantic_dim,
                config.dropout,
            )
            if bool(config.semantic_action_heads_enabled)
            else None
        )
        self.entry_outcome_long_head = HeadBlock(
            entry_input_dim,
            config.head_hidden_dim,
            config.entry_outcome_dim,
            config.dropout,
        )
        self.entry_outcome_short_head = HeadBlock(
            entry_input_dim,
            config.head_hidden_dim,
            config.entry_outcome_dim,
            config.dropout,
        )
        self.late_continuation_head: HeadBlock | None = (
            HeadBlock(
                config.hybrid_branch_hidden_dim,
                config.head_hidden_dim,
                2,
                config.dropout,
            )
            if config.actor_sequence_core == "gru_retnet_concat"
            else None
        )
        self.management_operational_head = (
            PurposeManagementOperationalHead(
                management_input_dim,
                config.head_hidden_dim,
                config.dropout,
                slot_count=int(config.management_slot_count),
            )
            if bool(config.purpose_action_heads_enabled)
            else HeadBlock(
                management_input_dim,
                config.head_hidden_dim,
                config.management_operational_dim,
                config.dropout,
            )
        )
        self.management_semantic_head: HeadBlock | None = (
            HeadBlock(
                management_input_dim,
                config.head_hidden_dim,
                config.management_semantic_dim,
                config.dropout,
            )
            if bool(config.semantic_action_heads_enabled)
            else None
        )
        self.oracle_fast_head = OracleEncoder(
            config.oracle_fast_context_dim,
            config.oracle_encoder_hidden_dim,
            config.oracle_dim,
            config.dropout,
        )
        self.oracle_mid_head = OracleEncoder(
            config.oracle_mid_context_dim,
            config.oracle_encoder_hidden_dim,
            config.oracle_dim,
            config.dropout,
        )
        self.oracle_slow_head = OracleEncoder(
            config.oracle_slow_context_dim,
            config.oracle_encoder_hidden_dim,
            config.oracle_dim,
            config.dropout,
        )
        # Scalar gate applied to the detached oracle feature fed into the actor.
        # Trainer ramps this 0→1 during warm-up; live runtime leaves it at 1.
        self.register_buffer("oracle_feature_scale", torch.tensor(1.0), persistent=False)
        self.register_buffer("entry_outcome_feature_scale", torch.tensor(1.0), persistent=False)

        self.critic_stem = FeedForwardBlock(
            critic_input_dim,
            config.critic_stem_dim,
            config.critic_stem_dim,
            config.dropout,
        )
        self.critic_gru = nn.GRU(
            input_size=config.critic_stem_dim,
            hidden_size=config.critic_gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.value_head = HeadBlock(
            config.critic_gru_hidden_dim + config.position_hidden_dim,
            config.head_hidden_dim,
            1,
            config.dropout,
        )

        self._mask_fallback = {
            "entry_operational": 1,
            "management_operational": 0,
            "entry_semantic": 6,
            "management_semantic": 6,
        }
        self._initialize_output_biases()
        if not bool(config.oracle_heads_enabled):
            for module in (
                self.oracle_fast_head,
                self.oracle_mid_head,
                self.oracle_slow_head,
                self.oracle_actor_adapter,
            ):
                module.requires_grad_(False)
        if not bool(config.entry_outcome_enabled):
            self.entry_outcome_long_head.requires_grad_(False)
            self.entry_outcome_short_head.requires_grad_(False)

    @property
    def actor_recurrent_state_dim(self) -> int:
        """Last-dim size carried by ``PolicyState.actor_gru_h`` for the active core.

        For ``mamba_full_local`` the core stores a flattened
        ``[ssm_state | conv_buffer]`` vector that is larger than
        ``actor_gru_hidden_dim``. All other cores keep the legacy width so the
        trainer / live runtime plumbing remains unchanged.
        """
        if self.config.actor_sequence_core == "mamba_full_local" and self.actor_mamba_full is not None:
            return int(self.actor_mamba_full.state_size)
        if self.config.actor_sequence_core == "xlstm" and self.actor_xlstm is not None:
            return int(self.actor_xlstm.state_size)
        if (
            self.config.actor_sequence_core == "hybrid_mamba_retnet_gru"
            and self.actor_hybrid is not None
        ):
            return int(self.actor_hybrid.state_size)
        if (
            self.config.actor_sequence_core == "hybrid_retnet_gru_mambagate"
            and self.actor_mambagate is not None
        ):
            return int(self.actor_mambagate.state_size)
        if self.config.actor_sequence_core == "gru_retnet_concat" and self.actor_long_context is not None:
            return int(self.actor_long_context.state_size)
        return int(self.config.actor_gru_hidden_dim)

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> PolicyState:
        device = device or next(self.parameters()).device
        dtype = dtype or next(self.parameters()).dtype
        actor_gru_dim = self.actor_recurrent_state_dim
        return PolicyState(
            actor_lstm_h=torch.zeros(1, batch_size, self.config.actor_lstm_hidden_dim, device=device, dtype=dtype),
            actor_lstm_c=torch.zeros(1, batch_size, self.config.actor_lstm_hidden_dim, device=device, dtype=dtype),
            actor_gru_h=torch.zeros(1, batch_size, actor_gru_dim, device=device, dtype=dtype),
            critic_gru_h=torch.zeros(1, batch_size, self.config.critic_gru_hidden_dim, device=device, dtype=dtype),
        )

    def _initialize_output_biases(self) -> None:
        with torch.no_grad():
            if isinstance(self.entry_operational_head, PurposeEntryOperationalHead):
                self.entry_operational_head.set_initial_biases(
                    float(self.config.entry_initial_short_bias),
                    float(self.config.entry_initial_hold_bias),
                    float(self.config.entry_initial_buy_bias),
                )
            else:
                self.entry_operational_head.net[-1].bias.zero_()
                self.entry_operational_head.net[-1].bias[0] = float(self.config.entry_initial_short_bias)
                self.entry_operational_head.net[-1].bias[1] = float(self.config.entry_initial_hold_bias)
                self.entry_operational_head.net[-1].bias[2] = float(self.config.entry_initial_buy_bias)

            if isinstance(self.management_operational_head, PurposeManagementOperationalHead):
                self.management_operational_head.set_initial_biases(
                    float(self.config.management_initial_hold_bias),
                    float(self.config.management_initial_close1_bias),
                    float(self.config.management_initial_close2_bias),
                )
            else:
                self.management_operational_head.net[-1].bias.zero_()
                self.management_operational_head.net[-1].bias[0] = float(self.config.management_initial_hold_bias)
                self.management_operational_head.net[-1].bias[1] = float(self.config.management_initial_close1_bias)
                self.management_operational_head.net[-1].bias[2] = float(self.config.management_initial_close2_bias)

            if self.entry_semantic_head is not None:
                self.entry_semantic_head.net[-1].bias.zero_()
                self.entry_semantic_head.net[-1].bias[6] = 0.60

            self.entry_outcome_long_head.net[-1].bias.zero_()
            self.entry_outcome_long_head.net[-1].bias[1] = 0.35
            self.entry_outcome_short_head.net[-1].bias.zero_()
            self.entry_outcome_short_head.net[-1].bias[1] = 0.35
            if self.late_continuation_head is not None:
                self.late_continuation_head.net[-1].bias.zero_()

            if self.management_semantic_head is not None:
                self.management_semantic_head.net[-1].bias.zero_()
                self.management_semantic_head.net[-1].bias[6] = 0.35

            self.oracle_actor_adapter.net[-1].weight.zero_()
            self.oracle_actor_adapter.net[-1].bias.zero_()
            self.oracle_actor_adapter.net[-1].bias[0] = 0.35
            self.oracle_actor_adapter.net[-1].bias[1] = 0.75
            if self.oracle_entry_residual_adapter is not None:
                self.oracle_entry_residual_adapter.net[-1].weight.zero_()
                self.oracle_entry_residual_adapter.net[-1].bias.zero_()

    def forward(
        self,
        market_features: Tensor,
        position_features: Tensor,
        bypass_features: Tensor,
        *,
        oracle_context_fast: Tensor | None = None,
        oracle_context_mid: Tensor | None = None,
        oracle_context_slow: Tensor | None = None,
        state: PolicyState | None = None,
        episode_starts: Tensor | None = None,
        action_masks: Mapping[str, Tensor] | None = None,
    ) -> PolicyOutput:
        market_features, squeeze_time = self._ensure_time_axis(market_features)
        position_features, _ = self._ensure_time_axis(position_features)
        bypass_features, _ = self._ensure_time_axis(bypass_features)
        oracle_context_fast = self._ensure_oracle_context_axis(
            oracle_context_fast, self.config.oracle_fast_context_dim, market_features
        )
        oracle_context_mid = self._ensure_oracle_context_axis(
            oracle_context_mid, self.config.oracle_mid_context_dim, market_features
        )
        oracle_context_slow = self._ensure_oracle_context_axis(
            oracle_context_slow, self.config.oracle_slow_context_dim, market_features
        )

        batch_size, seq_len, _ = market_features.shape
        state = state or self.initial_state(
            batch_size,
            device=market_features.device,
            dtype=market_features.dtype,
        )
        episode_starts = self._prepare_episode_starts(
            episode_starts,
            batch_size=batch_size,
            seq_len=seq_len,
            device=market_features.device,
        )

        normalized_market = self.market_norm(market_features)
        normalized_position = self.position_norm(position_features)
        normalized_bypass = self.bypass_norm(bypass_features)

        actor_input = torch.cat([normalized_market, normalized_position], dim=-1)
        actor_stem = self.actor_stem(actor_input)
        sequence_gate_raw_weights: Tensor | None = None
        sequence_gate_effective_weights: Tensor | None = None
        long_context_features: Tensor | None = None
        if self.config.actor_sequence_core in {"retnet_tiny", "retnet_wide"}:
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if seq_len == 1:
                actor_gru_out, actor_gru_h = self._run_single_step_retnet_tiny(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                )
            else:
                actor_gru_out, actor_gru_h = self._run_retnet_tiny(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                )
        elif self.config.actor_sequence_core == "mamba_tiny":
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if seq_len == 1:
                actor_gru_out, actor_gru_h = self._run_single_step_mamba_tiny(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                )
            else:
                actor_gru_out, actor_gru_h = self._run_mamba_tiny(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                )
        elif self.config.actor_sequence_core == "mamba_full_local":
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if seq_len == 1:
                actor_gru_out, actor_gru_h = self._run_single_step_mamba_full_local(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                )
            else:
                actor_gru_out, actor_gru_h = self._run_mamba_full_local(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                )
        elif self.config.actor_sequence_core == "xlstm":
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if seq_len == 1:
                actor_gru_out, actor_gru_h = self._run_single_step_xlstm(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                )
            else:
                actor_gru_out, actor_gru_h = self._run_xlstm(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                )
        elif self.config.actor_sequence_core == "hybrid_mamba_retnet_gru":
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if seq_len == 1:
                actor_gru_out, actor_gru_h = self._run_single_step_hybrid_mamba_retnet_gru(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                )
            else:
                actor_gru_out, actor_gru_h = self._run_hybrid_mamba_retnet_gru(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                )
        elif self.config.actor_sequence_core == "hybrid_retnet_gru_mambagate":
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if seq_len == 1:
                (
                    actor_gru_out,
                    actor_gru_h,
                    sequence_gate_raw_weights,
                    sequence_gate_effective_weights,
                ) = self._run_single_step_hybrid_retnet_gru_mambagate(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                )
            else:
                (
                    actor_gru_out,
                    actor_gru_h,
                    sequence_gate_raw_weights,
                    sequence_gate_effective_weights,
                ) = self._run_hybrid_retnet_gru_mambagate(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                )
        elif self.config.actor_sequence_core == "gru_retnet_concat":
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if seq_len == 1:
                actor_gru_out, actor_gru_h, long_context_features = self._run_single_step_gru_retnet_concat(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                )
            else:
                actor_gru_out, actor_gru_h, long_context_features = self._run_gru_retnet_concat(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                )
        elif self.config.actor_sequence_core == "gru_only":
            actor_lstm_h = state.actor_lstm_h
            actor_lstm_c = state.actor_lstm_c
            if self.actor_gru is None:
                raise RuntimeError("actor_gru is required when actor_sequence_core='gru_only'.")
            if seq_len == 1:
                actor_gru_out, actor_gru_h = self._run_single_step_gru(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                    self.actor_gru,
                )
            else:
                actor_gru_out, actor_gru_h = self._run_gru(
                    actor_stem,
                    state.actor_gru_h,
                    episode_starts,
                    self.actor_gru,
                )
        else:
            if self.actor_gru is None:
                raise RuntimeError("actor_gru is required when actor_sequence_core='lstm_gru'.")
            if seq_len == 1:
                actor_lstm_out, actor_lstm_h, actor_lstm_c = self._run_single_step_lstm(
                    actor_stem,
                    state.actor_lstm_h,
                    state.actor_lstm_c,
                    episode_starts[:, 0],
                )
                actor_gru_out, actor_gru_h = self._run_single_step_gru(
                    actor_lstm_out,
                    state.actor_gru_h,
                    episode_starts[:, 0],
                    self.actor_gru,
                )
            else:
                actor_lstm_out, actor_lstm_h, actor_lstm_c = self._run_lstm(
                    actor_stem,
                    state.actor_lstm_h,
                    state.actor_lstm_c,
                    episode_starts,
                )
                actor_gru_out, actor_gru_h = self._run_gru(
                    actor_lstm_out,
                    state.actor_gru_h,
                    episode_starts,
                    self.actor_gru,
                )

        bypass_embedding = self.bypass_projector(normalized_bypass)
        bypass_gate = self.bypass_gate(torch.cat([actor_gru_out, bypass_embedding], dim=-1))
        gated_bypass = bypass_embedding * bypass_gate
        oracle_input = torch.cat([actor_gru_out, gated_bypass], dim=-1)

        if bool(self.config.oracle_heads_enabled):
            # Oracle encoders consume per-horizon context vectors, fully independent
            # from the shared actor/critic backbone so PPO cannot polarize them.
            # Run62 emits independent [short_edge, long_edge] logits. There is no
            # softmax no_edge class in the training objective.
            oracle_fast_logits = self.oracle_fast_head(oracle_context_fast)
            oracle_mid_logits = self.oracle_mid_head(oracle_context_mid)
            oracle_slow_logits = self.oracle_slow_head(oracle_context_slow)
            with torch.no_grad():
                oracle_fast_probs = oracle_side_probs_from_logits(oracle_fast_logits)
                oracle_mid_probs = oracle_side_probs_from_logits(oracle_mid_logits)
                oracle_slow_probs = oracle_side_probs_from_logits(oracle_slow_logits)
            oracle_feature = self._build_oracle_feature(
                oracle_fast_probs,
                oracle_mid_probs,
                oracle_slow_probs,
            )

            # Run20 M1: oracle disagree veto computed from same horizon weights as
            # the entry prior. Score is detached -- the veto is a hard mask, not a
            # gradient pathway.
            oracle_directional_score, oracle_directional_confidence, oracle_short_prob, oracle_long_prob = (
                self._compute_oracle_directional_signal(
                    oracle_fast_probs, oracle_mid_probs, oracle_slow_probs
                )
            )
            oracle_disagree_veto_short, oracle_disagree_veto_long = self._compute_oracle_veto_flags(
                oracle_directional_score,
                short_prob=oracle_short_prob,
                long_prob=oracle_long_prob,
            )
        else:
            oracle_logits_shape = (*actor_gru_out.shape[:-1], int(self.config.oracle_dim))
            oracle_fast_logits = torch.zeros(
                oracle_logits_shape,
                device=actor_gru_out.device,
                dtype=actor_gru_out.dtype,
            )
            oracle_mid_logits = torch.zeros_like(oracle_fast_logits)
            oracle_slow_logits = torch.zeros_like(oracle_fast_logits)
            oracle_prob_shape = (*actor_gru_out.shape[:-1], 2)
            oracle_fast_probs = torch.full(
                oracle_prob_shape,
                0.5,
                device=actor_gru_out.device,
                dtype=actor_gru_out.dtype,
            )
            oracle_mid_probs = torch.full_like(oracle_fast_probs, 0.5)
            oracle_slow_probs = torch.full_like(oracle_fast_probs, 0.5)
            oracle_feature = torch.zeros(
                (*actor_gru_out.shape[:-1], ORACLE_FEATURE_DIM),
                device=actor_gru_out.device,
                dtype=actor_gru_out.dtype,
            )
            oracle_directional_score = torch.zeros(
                actor_gru_out.shape[:-1],
                device=actor_gru_out.device,
                dtype=actor_gru_out.dtype,
            )
            oracle_directional_confidence = torch.zeros_like(oracle_directional_score)
            oracle_disagree_veto_short = torch.zeros_like(oracle_directional_score, dtype=torch.bool)
            oracle_disagree_veto_long = torch.zeros_like(oracle_directional_score, dtype=torch.bool)

        position_embedding = self.position_projector(normalized_position)
        actor_features = self.actor_fusion(oracle_input)
        if bool(self.config.entry_uses_position_embedding):
            entry_base_input = torch.cat([actor_features, position_embedding], dim=-1)
        else:
            entry_base_input = actor_features
        if self.late_continuation_head is not None and long_context_features is not None:
            late_continuation_logits = self.late_continuation_head(long_context_features)
        else:
            late_continuation_logits = torch.zeros(
                (*actor_features.shape[:-1], 2),
                device=actor_features.device,
                dtype=actor_features.dtype,
            )

        if bool(self.config.entry_outcome_enabled):
            entry_outcome_input = entry_base_input
            entry_outcome_long_logits = self.entry_outcome_long_head(entry_outcome_input)
            entry_outcome_short_logits = self.entry_outcome_short_head(entry_outcome_input)
        else:
            outcome_shape = (*entry_base_input.shape[:-1], int(self.config.entry_outcome_dim))
            entry_outcome_long_logits = torch.zeros(
                outcome_shape,
                device=entry_base_input.device,
                dtype=entry_base_input.dtype,
            )
            entry_outcome_short_logits = torch.zeros_like(entry_outcome_long_logits)
        (
            entry_outcome_long_score,
            entry_outcome_short_score,
            entry_outcome_veto_long,
            entry_outcome_veto_short,
        ) = self._compute_entry_outcome_signal(
            entry_outcome_long_logits,
            entry_outcome_short_logits,
        )

        management_base_input = torch.cat([actor_features, position_embedding], dim=-1)
        if self.entry_decision_fusion is not None and self.management_decision_fusion is not None:
            decision_aux = self._build_decision_aux_feature(
                oracle_feature,
                oracle_directional_score,
                oracle_directional_confidence,
                entry_outcome_long_logits,
                entry_outcome_short_logits,
                entry_outcome_long_score,
                entry_outcome_short_score,
            )
            entry_input = self.entry_decision_fusion(torch.cat([entry_base_input, decision_aux], dim=-1))
            management_input = self.management_decision_fusion(
                torch.cat([management_base_input, decision_aux], dim=-1)
            )
        else:
            entry_input = entry_base_input
            management_input = management_base_input

        frozen_entry_mask = action_masks.get("entry_operational_final") if action_masks else None
        if frozen_entry_mask is not None:
            effective_entry_operational_mask = self._coerce_entry_mask(
                frozen_entry_mask,
                reference=entry_input,
            )
        else:
            base_entry_mask = action_masks.get("entry_operational") if action_masks else None
            effective_entry_operational_mask = self._build_effective_entry_mask(
                base_entry_mask,
                oracle_disagree_veto_short,
                oracle_disagree_veto_long,
                entry_outcome_veto_short,
                entry_outcome_veto_long,
                reference=entry_input,
            )

        if bool(self.config.oracle_heads_enabled):
            oracle_adapter_input = torch.cat([oracle_feature, oracle_input.detach()], dim=-1)
            oracle_entry_bias_logits = self.oracle_actor_adapter(oracle_adapter_input)
            oracle_entry_bias = self._build_oracle_entry_bias(
                oracle_feature,
                oracle_input,
                oracle_fast_probs,
                oracle_mid_probs,
                oracle_slow_probs,
                oracle_entry_bias_logits,
                effective_entry_operational_mask,
            )
            oracle_entry_residual = self._build_oracle_entry_residual(
                oracle_feature,
                effective_entry_operational_mask,
                reference=entry_input,
            )
        else:
            oracle_entry_bias_logits = torch.zeros(
                (*entry_input.shape[:-1], 2),
                device=entry_input.device,
                dtype=entry_input.dtype,
            )
            oracle_entry_bias = torch.zeros(
                (*entry_input.shape[:-1], int(self.config.entry_operational_dim)),
                device=entry_input.device,
                dtype=entry_input.dtype,
            )
            oracle_entry_residual = torch.zeros_like(oracle_entry_bias)
        entry_outcome_entry_bias = self._build_entry_outcome_entry_bias(
            entry_outcome_long_score,
            entry_outcome_short_score,
            effective_entry_operational_mask,
        )
        entry_operational_logits_raw = (
            self.entry_operational_head(entry_input)
            + oracle_entry_bias
            + oracle_entry_residual
            + entry_outcome_entry_bias
        )
        entry_operational_logits = entry_operational_logits_raw
        entry_semantic_logits_raw = (
            self.entry_semantic_head(entry_input)
            if self.entry_semantic_head is not None
            else self._neutral_semantic_logits(entry_input, int(self.config.entry_semantic_dim))
        )
        management_operational_logits_raw = self.management_operational_head(management_input)
        management_semantic_logits_raw = (
            self.management_semantic_head(management_input)
            if self.management_semantic_head is not None
            else self._neutral_semantic_logits(management_input, int(self.config.management_semantic_dim))
        )
        entry_semantic_logits = entry_semantic_logits_raw
        management_operational_logits = management_operational_logits_raw
        management_semantic_logits = management_semantic_logits_raw

        entry_operational_logits = self._apply_mask(
            entry_operational_logits,
            effective_entry_operational_mask,
            self._mask_fallback["entry_operational"],
        )
        management_operational_logits = self._apply_mask(
            management_operational_logits,
            action_masks.get("management_operational") if action_masks else None,
            self._mask_fallback["management_operational"],
        )
        entry_semantic_logits = self._apply_mask(
            entry_semantic_logits,
            action_masks.get("entry_semantic") if action_masks else None,
            self._mask_fallback["entry_semantic"],
        )
        management_semantic_logits = self._apply_mask(
            management_semantic_logits,
            action_masks.get("management_semantic") if action_masks else None,
            self._mask_fallback["management_semantic"],
        )

        critic_parts = [normalized_market, normalized_position, normalized_bypass]
        if bool(self.config.critic_uses_oracle_feature):
            critic_parts.append(oracle_feature.detach())
        critic_input = torch.cat(critic_parts, dim=-1)
        critic_stem = self.critic_stem(critic_input)
        if seq_len == 1:
            critic_gru_out, critic_gru_h = self._run_single_step_gru(
                critic_stem,
                state.critic_gru_h,
                episode_starts[:, 0],
                self.critic_gru,
            )
        else:
            critic_gru_out, critic_gru_h = self._run_gru(
                critic_stem,
                state.critic_gru_h,
                episode_starts,
                self.critic_gru,
            )
        critic_features = torch.cat([critic_gru_out, position_embedding], dim=-1)
        value = self.value_head(critic_features)

        next_state = PolicyState(
            actor_lstm_h=actor_lstm_h,
            actor_lstm_c=actor_lstm_c,
            actor_gru_h=actor_gru_h,
            critic_gru_h=critic_gru_h,
        )
        output = PolicyOutput(
            entry_operational_logits=self._maybe_squeeze_time(entry_operational_logits, squeeze_time),
            entry_operational_logits_raw=self._maybe_squeeze_time(entry_operational_logits_raw, squeeze_time),
            entry_semantic_logits=self._maybe_squeeze_time(entry_semantic_logits, squeeze_time),
            entry_semantic_logits_raw=self._maybe_squeeze_time(entry_semantic_logits_raw, squeeze_time),
            management_operational_logits=self._maybe_squeeze_time(management_operational_logits, squeeze_time),
            management_operational_logits_raw=self._maybe_squeeze_time(
                management_operational_logits_raw, squeeze_time
            ),
            management_semantic_logits=self._maybe_squeeze_time(management_semantic_logits, squeeze_time),
            management_semantic_logits_raw=self._maybe_squeeze_time(management_semantic_logits_raw, squeeze_time),
            oracle_fast_logits=self._maybe_squeeze_time(oracle_fast_logits, squeeze_time),
            oracle_mid_logits=self._maybe_squeeze_time(oracle_mid_logits, squeeze_time),
            oracle_slow_logits=self._maybe_squeeze_time(oracle_slow_logits, squeeze_time),
            oracle_feature=self._maybe_squeeze_time(oracle_feature, squeeze_time),
            oracle_entry_bias_logits=self._maybe_squeeze_time(oracle_entry_bias_logits, squeeze_time),
            oracle_entry_bias=self._maybe_squeeze_time(oracle_entry_bias, squeeze_time),
            oracle_entry_residual=self._maybe_squeeze_time(oracle_entry_residual, squeeze_time),
            oracle_directional_score=self._maybe_squeeze_time(oracle_directional_score, squeeze_time),
            oracle_directional_confidence=self._maybe_squeeze_time(oracle_directional_confidence, squeeze_time),
            oracle_disagree_veto_short=self._maybe_squeeze_time(oracle_disagree_veto_short, squeeze_time),
            oracle_disagree_veto_long=self._maybe_squeeze_time(oracle_disagree_veto_long, squeeze_time),
            entry_outcome_long_logits=self._maybe_squeeze_time(entry_outcome_long_logits, squeeze_time),
            entry_outcome_short_logits=self._maybe_squeeze_time(entry_outcome_short_logits, squeeze_time),
            entry_outcome_long_score=self._maybe_squeeze_time(entry_outcome_long_score, squeeze_time),
            entry_outcome_short_score=self._maybe_squeeze_time(entry_outcome_short_score, squeeze_time),
            entry_outcome_veto_long=self._maybe_squeeze_time(entry_outcome_veto_long, squeeze_time),
            entry_outcome_veto_short=self._maybe_squeeze_time(entry_outcome_veto_short, squeeze_time),
            entry_outcome_entry_bias=self._maybe_squeeze_time(entry_outcome_entry_bias, squeeze_time),
            late_continuation_logits=self._maybe_squeeze_time(late_continuation_logits, squeeze_time),
            long_context_features=(
                self._maybe_squeeze_time(long_context_features, squeeze_time)
                if long_context_features is not None
                else None
            ),
            effective_entry_operational_mask=self._maybe_squeeze_time(
                effective_entry_operational_mask, squeeze_time
            ),
            value=self._maybe_squeeze_time(value, squeeze_time),
            state=next_state,
            actor_features=self._maybe_squeeze_time(actor_features, squeeze_time),
            critic_features=self._maybe_squeeze_time(critic_features, squeeze_time),
            bypass_embedding=self._maybe_squeeze_time(gated_bypass, squeeze_time),
            position_embedding=self._maybe_squeeze_time(position_embedding, squeeze_time),
            sequence_gate_raw_weights=(
                self._maybe_squeeze_time(sequence_gate_raw_weights, squeeze_time)
                if sequence_gate_raw_weights is not None
                else None
            ),
            sequence_gate_effective_weights=(
                self._maybe_squeeze_time(sequence_gate_effective_weights, squeeze_time)
                if sequence_gate_effective_weights is not None
                else None
            ),
        )
        return output

    @staticmethod
    def _neutral_semantic_logits(reference: Tensor, dim: int) -> Tensor:
        """Select the final no-edge/no-exit class when semantic heads are absent."""
        logits = reference.new_full(
            (*reference.shape[:-1], int(dim)),
            -1.0e4,
        )
        logits[..., -1] = 0.0
        return logits

    def _compute_oracle_directional_signal(
        self,
        fast_probs: Tensor,
        mid_probs: Tensor,
        slow_probs: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (edge_score, confidence, short_prob, long_prob) detached.

        Score is the weighted ``p_long_edge - p_short_edge`` across horizons,
        using the same weights as the entry prior so policy/trainer/context
        agree on what "the oracle thinks" at this step.
        """
        with torch.no_grad():
            weight_fast = float(self.config.oracle_prior_fast_weight)
            weight_mid = float(self.config.oracle_prior_mid_weight)
            weight_slow = float(self.config.oracle_prior_slow_weight)
            denom = max(weight_fast + weight_mid + weight_slow, 1e-8)
            score = (
                weight_fast * (fast_probs[..., 1] - fast_probs[..., 0])
                + weight_mid * (mid_probs[..., 1] - mid_probs[..., 0])
                + weight_slow * (slow_probs[..., 1] - slow_probs[..., 0])
            ) / denom
            short_prob = (
                weight_fast * fast_probs[..., 0]
                + weight_mid * mid_probs[..., 0]
                + weight_slow * slow_probs[..., 0]
            ) / denom
            long_prob = (
                weight_fast * fast_probs[..., 1]
                + weight_mid * mid_probs[..., 1]
                + weight_slow * slow_probs[..., 1]
            ) / denom
            confidence = (
                weight_fast * fast_probs.max(dim=-1).values
                + weight_mid * mid_probs.max(dim=-1).values
                + weight_slow * slow_probs.max(dim=-1).values
            ) / denom
        return score, confidence, short_prob, long_prob

    def _build_decision_aux_feature(
        self,
        oracle_feature: Tensor,
        oracle_directional_score: Tensor,
        oracle_directional_confidence: Tensor,
        entry_outcome_long_logits: Tensor,
        entry_outcome_short_logits: Tensor,
        entry_outcome_long_score: Tensor,
        entry_outcome_short_score: Tensor,
    ) -> Tensor:
        """Detached oracle/outcome context consumed by Run38 decision fusion."""
        with torch.no_grad():
            dtype = oracle_feature.dtype
            oracle_scale = self.oracle_feature_scale.to(dtype)
            decision_oracle_scale = float(self.config.decision_oracle_feature_scale)
            outcome_scale = self.entry_outcome_feature_scale.to(dtype)
            long_probs = torch.softmax(entry_outcome_long_logits.detach(), dim=-1)
            short_probs = torch.softmax(entry_outcome_short_logits.detach(), dim=-1)
            long_centered = long_probs - (1.0 / float(ENTRY_OUTCOME_DIM))
            short_centered = short_probs - (1.0 / float(ENTRY_OUTCOME_DIM))
            long_score = entry_outcome_long_score.detach().unsqueeze(-1)
            short_score = entry_outcome_short_score.detach().unsqueeze(-1)
            if not bool(self.config.entry_outcome_enabled):
                long_centered = torch.zeros_like(long_centered)
                short_centered = torch.zeros_like(short_centered)
                long_score = torch.zeros_like(long_score)
                short_score = torch.zeros_like(short_score)
            parts = [
                oracle_feature.detach() * decision_oracle_scale,
                oracle_directional_score.detach().unsqueeze(-1) * oracle_scale * decision_oracle_scale,
                oracle_directional_confidence.detach().unsqueeze(-1) * oracle_scale * decision_oracle_scale,
                long_score * outcome_scale,
                short_score * outcome_scale,
                long_centered * outcome_scale,
                short_centered * outcome_scale,
            ]
            feature = torch.cat(parts, dim=-1)
        return feature

    def _compute_oracle_veto_flags(
        self,
        score: Tensor,
        *,
        short_prob: Tensor | None = None,
        long_prob: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return (veto_short, veto_long) bool tensors for the disagree veto.

        Disabled (all-False) when ``oracle_disagree_veto_enabled`` is False so
        Run19/earlier rollouts stay bit-identical.
        """
        if not bool(self.config.oracle_disagree_veto_enabled):
            zeros = torch.zeros_like(score, dtype=torch.bool)
            return zeros, zeros
        threshold_short = float(self.config.oracle_disagree_veto_threshold_short)
        threshold_long = float(self.config.oracle_disagree_veto_threshold_long)
        legacy_threshold = float(self.config.oracle_disagree_veto_threshold)
        # Run21 M1: per-side thresholds. The sentinel ``-1.0`` means "fall
        # back to the legacy symmetric threshold" so PolicyV1 instances that
        # only set ``oracle_disagree_veto_threshold`` keep working unchanged.
        if threshold_short <= -0.999:
            threshold_short = legacy_threshold
        if threshold_long <= -0.999:
            threshold_long = legacy_threshold
        with torch.no_grad():
            veto_short = score >= threshold_short
            veto_long = score <= -threshold_long
            if bool(self.config.oracle_short_confirmation_required):
                veto_short = veto_short | (score > float(self.config.oracle_short_confirmation_max_score))
                min_prob = float(self.config.oracle_short_confirmation_min_prob)
                if short_prob is not None and min_prob > 0.0:
                    veto_short = veto_short | (short_prob < min_prob)
            if bool(self.config.oracle_long_confirmation_required):
                veto_long = veto_long | (score < float(self.config.oracle_long_confirmation_min_score))
                min_prob = float(self.config.oracle_long_confirmation_min_prob)
                if long_prob is not None and min_prob > 0.0:
                    veto_long = veto_long | (long_prob < min_prob)
        return veto_short, veto_long

    def _compute_entry_outcome_signal(
        self,
        long_logits: Tensor,
        short_logits: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return detached (long_score, short_score, veto_long, veto_short).

        Outcome class order is [bad, neutral, good]. Scores are good-bad.
        """
        with torch.no_grad():
            long_probs = torch.softmax(long_logits, dim=-1)
            short_probs = torch.softmax(short_logits, dim=-1)
            long_score = long_probs[..., 2] - long_probs[..., 0]
            short_score = short_probs[..., 2] - short_probs[..., 0]
            scale_value = float(self.entry_outcome_feature_scale.detach().item())
            veto_ready = scale_value >= float(self.config.entry_outcome_veto_min_scale)
            if bool(self.config.entry_outcome_enabled) and bool(self.config.entry_outcome_veto_enabled) and veto_ready:
                bad_threshold = float(self.config.entry_outcome_veto_bad_prob)
                good_threshold = float(self.config.entry_outcome_veto_good_prob)
                long_bad_threshold = (
                    float(self.config.entry_outcome_veto_bad_prob_long)
                    if float(self.config.entry_outcome_veto_bad_prob_long) >= 0.0
                    else bad_threshold
                )
                long_good_threshold = (
                    float(self.config.entry_outcome_veto_good_prob_long)
                    if float(self.config.entry_outcome_veto_good_prob_long) >= 0.0
                    else good_threshold
                )
                short_bad_threshold = (
                    float(self.config.entry_outcome_veto_bad_prob_short)
                    if float(self.config.entry_outcome_veto_bad_prob_short) >= 0.0
                    else bad_threshold
                )
                short_good_threshold = (
                    float(self.config.entry_outcome_veto_good_prob_short)
                    if float(self.config.entry_outcome_veto_good_prob_short) >= 0.0
                    else good_threshold
                )
                veto_long = (long_probs[..., 0] >= long_bad_threshold) & (
                    long_probs[..., 2] <= long_good_threshold
                )
                veto_short = (short_probs[..., 0] >= short_bad_threshold) & (
                    short_probs[..., 2] <= short_good_threshold
                )
            else:
                veto_long = torch.zeros_like(long_score, dtype=torch.bool)
                veto_short = torch.zeros_like(short_score, dtype=torch.bool)
            if not bool(self.config.entry_outcome_enabled):
                long_score = torch.zeros_like(long_score)
                short_score = torch.zeros_like(short_score)
        return long_score, short_score, veto_long, veto_short

    def _build_effective_entry_mask(
        self,
        base_mask: Tensor | None,
        veto_short: Tensor,
        veto_long: Tensor,
        outcome_veto_short: Tensor | None = None,
        outcome_veto_long: Tensor | None = None,
        *,
        reference: Tensor,
    ) -> Tensor:
        """Combine the env-supplied entry mask with the oracle disagree veto.

        Returns a bool mask with shape (B, T, 3). When ``base_mask`` is None we
        synthesise a fully-permissive mask shaped from ``reference`` so the
        downstream code can treat the result uniformly.
        """
        batch_size, seq_len = reference.shape[0], reference.shape[1]
        if base_mask is None:
            mask = torch.ones(
                (batch_size, seq_len, ENTRY_OPERATIONAL_DIM),
                dtype=torch.bool,
                device=reference.device,
            )
        else:
            mask = base_mask
            if mask.dim() == 2:
                mask = mask.unsqueeze(1)
            if mask.dtype != torch.bool:
                mask = mask > 0
            if mask.shape[1] != seq_len:
                if mask.shape[1] == 1:
                    mask = mask.expand(batch_size, seq_len, ENTRY_OPERATIONAL_DIM)
                else:
                    raise ValueError(
                        f"entry mask seq_len {mask.shape[1]} does not match logits seq_len {seq_len}"
                    )
            mask = mask.clone()
        use_oracle_veto = bool(self.config.oracle_disagree_veto_enabled)
        use_outcome_veto = bool(self.config.entry_outcome_enabled) and bool(self.config.entry_outcome_veto_enabled)
        if not use_oracle_veto and not use_outcome_veto:
            return mask
        # Mask is (B, T, 3). Veto tensors are (B, T). Broadcast to gate the
        # short (idx 0) and buy (idx 2) columns. ``hold`` (idx 1) stays open.
        if use_outcome_veto and outcome_veto_short is not None and outcome_veto_long is not None:
            veto_short = veto_short | outcome_veto_short
            veto_long = veto_long | outcome_veto_long
        veto_short_b = veto_short.unsqueeze(-1) if veto_short.dim() == reference.dim() - 1 else veto_short
        veto_long_b = veto_long.unsqueeze(-1) if veto_long.dim() == reference.dim() - 1 else veto_long
        if veto_short_b.dim() < mask.dim():
            veto_short_b = veto_short_b.unsqueeze(-1)
            veto_long_b = veto_long_b.unsqueeze(-1)
        mask[..., 0:1] = mask[..., 0:1] & ~veto_short_b
        mask[..., 2:3] = mask[..., 2:3] & ~veto_long_b
        return mask

    def _coerce_entry_mask(self, mask: Tensor, *, reference: Tensor) -> Tensor:
        """Return a bool entry mask with shape (B, T, 3) matching reference."""
        batch_size, seq_len = reference.shape[0], reference.shape[1]
        if mask.dim() == 2:
            mask = mask.unsqueeze(1)
        if mask.dtype != torch.bool:
            mask = mask > 0
        if mask.shape[0] != batch_size:
            raise ValueError(f"entry mask batch {mask.shape[0]} does not match logits batch {batch_size}")
        if mask.shape[1] != seq_len:
            if mask.shape[1] == 1:
                mask = mask.expand(batch_size, seq_len, ENTRY_OPERATIONAL_DIM)
            else:
                raise ValueError(
                    f"entry mask seq_len {mask.shape[1]} does not match logits seq_len {seq_len}"
                )
        return mask.clone()

    def _build_oracle_feature(
        self,
        fast_probs: Tensor,
        mid_probs: Tensor,
        slow_probs: Tensor,
    ) -> Tensor:
        # Build a detached 9-d feature from independent side probabilities.
        # Per horizon: [long-short score, edge confidence, binary uncertainty].
        with torch.no_grad():
            parts: list[Tensor] = []
            for probs in (fast_probs, mid_probs, slow_probs):
                signed_score = probs[..., 1:2] - probs[..., 0:1]
                confidence = probs.max(dim=-1, keepdim=True).values
                binary_entropy = -(
                    probs * torch.log(probs.clamp_min(1e-9))
                    + (1.0 - probs) * torch.log((1.0 - probs).clamp_min(1e-9))
                )
                entropy = binary_entropy.mean(dim=-1, keepdim=True) / max(math.log(2.0), 1e-9)
                parts.append(torch.cat([signed_score, confidence, entropy], dim=-1))
            feature = torch.cat(parts, dim=-1)
            feature = feature * self.oracle_feature_scale.to(feature.dtype)
        return feature

    def _build_oracle_entry_bias(
        self,
        oracle_feature: Tensor,
        oracle_input: Tensor,
        fast_probs: Tensor,
        mid_probs: Tensor,
        slow_probs: Tensor,
        adapter_logits: Tensor,
        entry_operational_mask: Tensor | None,
    ) -> Tensor:
        with torch.no_grad():
            fast_score = fast_probs[..., 1] - fast_probs[..., 0]
            mid_score = mid_probs[..., 1] - mid_probs[..., 0]
            slow_score = slow_probs[..., 1] - slow_probs[..., 0]

            weight_fast = float(self.config.oracle_prior_fast_weight)
            weight_mid = float(self.config.oracle_prior_mid_weight)
            weight_slow = float(self.config.oracle_prior_slow_weight)
            denom = max(weight_fast + weight_mid + weight_slow, 1e-8)
            directional_score = (
                weight_fast * fast_score
                + weight_mid * mid_score
                + weight_slow * slow_score
            ) / denom

            confidence_gate = (
                weight_fast * fast_probs.max(dim=-1).values
                + weight_mid * mid_probs.max(dim=-1).values
                + weight_slow * slow_probs.max(dim=-1).values
            ) / denom
            raw_prior = directional_score * confidence_gate
            threshold = float(self.config.oracle_prior_activation_threshold)
            if threshold > 0.0:
                prior_signal = torch.sign(raw_prior) * torch.relu(raw_prior.abs() - threshold)
            else:
                prior_signal = raw_prior
            prior_signal = torch.tanh(float(self.config.oracle_prior_signal_gain) * prior_signal)
            signal_abs = prior_signal.abs().unsqueeze(-1)
            positive_direction = (prior_signal > 0.0).to(prior_signal.dtype).unsqueeze(-1)
            negative_direction = (prior_signal < 0.0).to(prior_signal.dtype).unsqueeze(-1)

            if entry_operational_mask is not None:
                if entry_operational_mask.dim() == prior_signal.dim():
                    entry_operational_mask = entry_operational_mask.unsqueeze(1)
                if entry_operational_mask.dtype != torch.bool:
                    entry_operational_mask = entry_operational_mask > 0
                short_enabled = entry_operational_mask[..., 0].to(prior_signal.dtype).unsqueeze(-1)
                buy_enabled = entry_operational_mask[..., 2].to(prior_signal.dtype).unsqueeze(-1)
            else:
                short_enabled = torch.ones_like(signal_abs)
                buy_enabled = torch.ones_like(signal_abs)
            long_align = positive_direction * buy_enabled
            short_align = negative_direction * short_enabled
            buy_conflict = negative_direction * buy_enabled
            short_conflict = positive_direction * short_enabled
            aligned = torch.clamp(long_align + short_align, max=1.0)
            conflict = torch.clamp(buy_conflict + short_conflict, max=1.0)

        strength_logits = adapter_logits[..., 0:1]
        activeness_logits = adapter_logits[..., 1:2]
        min_strength = float(self.config.oracle_prior_min_strength)
        min_activeness = float(self.config.oracle_prior_min_activeness)
        strength = min_strength + (1.0 - min_strength) * torch.sigmoid(strength_logits)
        activeness = min_activeness + (1.0 - min_activeness) * torch.sigmoid(activeness_logits)

        magnitude = float(self.config.oracle_prior_strength) * strength * signal_abs
        hold_magnitude = float(self.config.oracle_prior_hold_strength) * activeness * signal_abs
        opposite_penalty = float(self.config.oracle_prior_opposite_penalty) * magnitude

        short_bias = magnitude * short_align - opposite_penalty * short_conflict
        buy_bias = magnitude * long_align - opposite_penalty * buy_conflict
        hold_bias = (-hold_magnitude * aligned) + (opposite_penalty * conflict)
        if bool(self.config.oracle_weak_long_penalty_enabled):
            floor_score = float(self.config.oracle_weak_long_penalty_floor_score)
            target_score = float(self.config.oracle_weak_long_penalty_target_score)
            width = max(target_score - floor_score, 1e-6)
            weak_long = torch.clamp((target_score - directional_score) / width, 0.0, 1.0).unsqueeze(-1)
            weak_long = weak_long * buy_enabled
            buy_bias = buy_bias - float(self.config.oracle_weak_long_buy_penalty) * weak_long
            hold_bias = hold_bias + float(self.config.oracle_weak_long_hold_bonus) * weak_long
        if bool(self.config.oracle_mid_long_penalty_enabled):
            min_score = float(self.config.oracle_mid_long_penalty_min_score)
            max_score = float(self.config.oracle_mid_long_penalty_max_score)
            if min_score < max_score:
                mid_long = ((directional_score >= min_score) & (directional_score < max_score)).to(buy_bias.dtype).unsqueeze(-1)
                mid_long = mid_long * buy_enabled
                buy_bias = buy_bias - float(self.config.oracle_mid_long_buy_penalty) * mid_long
                hold_bias = hold_bias + float(self.config.oracle_mid_long_hold_bonus) * mid_long
        bias = torch.cat([short_bias, hold_bias, buy_bias], dim=-1)
        bias = bias * self.oracle_feature_scale.to(bias.dtype)
        return bias

    def _build_oracle_entry_residual(
        self,
        oracle_feature: Tensor,
        entry_operational_mask: Tensor | None,
        *,
        reference: Tensor,
    ) -> Tensor:
        shape = (*reference.shape[:-1], int(self.config.entry_operational_dim))
        if self.oracle_entry_residual_adapter is None:
            return torch.zeros(shape, device=reference.device, dtype=reference.dtype)
        cap = max(float(self.config.oracle_entry_residual_cap), 0.0)
        if cap <= 0.0:
            return torch.zeros(shape, device=reference.device, dtype=reference.dtype)
        residual = torch.tanh(self.oracle_entry_residual_adapter(oracle_feature.detach())) * cap
        residual = residual * self.oracle_feature_scale.to(residual.dtype)
        if entry_operational_mask is not None:
            mask = entry_operational_mask
            if mask.dim() == residual.dim() - 1:
                mask = mask.unsqueeze(1)
            if mask.dtype != torch.bool:
                mask = mask > 0
            side_mask = mask.to(residual.dtype)
            residual = residual * side_mask
        return residual.to(dtype=reference.dtype)

    def _build_entry_outcome_entry_bias(
        self,
        long_score: Tensor,
        short_score: Tensor,
        entry_operational_mask: Tensor | None,
    ) -> Tensor:
        with torch.no_grad():
            long_score = torch.tanh(long_score)
            short_score = torch.tanh(short_score)
            long_good = torch.relu(long_score).unsqueeze(-1)
            short_good = torch.relu(short_score).unsqueeze(-1)
            long_bad = torch.relu(-long_score).unsqueeze(-1)
            short_bad = torch.relu(-short_score).unsqueeze(-1)
            if entry_operational_mask is not None:
                if entry_operational_mask.dim() == long_score.dim():
                    entry_operational_mask = entry_operational_mask.unsqueeze(1)
                if entry_operational_mask.dtype != torch.bool:
                    entry_operational_mask = entry_operational_mask > 0
                short_enabled = entry_operational_mask[..., 0].to(long_score.dtype).unsqueeze(-1)
                buy_enabled = entry_operational_mask[..., 2].to(long_score.dtype).unsqueeze(-1)
            else:
                short_enabled = torch.ones_like(short_good)
                buy_enabled = torch.ones_like(long_good)
            strength = float(self.config.entry_outcome_prior_strength)
            hold_strength = float(self.config.entry_outcome_hold_strength)
            short_bias = strength * (short_good - short_bad) * short_enabled
            buy_bias = strength * (long_good - long_bad) * buy_enabled
            hold_bias = hold_strength * torch.maximum(long_bad * buy_enabled, short_bad * short_enabled)
            bias = torch.cat([short_bias, hold_bias, buy_bias], dim=-1)
            bias = bias * self.entry_outcome_feature_scale.to(bias.dtype)
        return bias

    def sample_actions(
        self,
        output: PolicyOutput,
        *,
        deterministic: bool = False,
        compute_entropy: bool = True,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        actions: dict[str, Tensor] = {}
        log_probs: dict[str, Tensor] = {}
        entropies: dict[str, Tensor] = {}
        logits_by_name = {
            "entry_operational": output.entry_operational_logits,
            "entry_semantic": output.entry_semantic_logits,
            "management_operational": output.management_operational_logits,
            "management_semantic": output.management_semantic_logits,
        }
        for name, logits in logits_by_name.items():
            log_softmax = torch.log_softmax(logits, dim=-1)
            probs = torch.exp(log_softmax)
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                flat_probs = probs.reshape(-1, probs.shape[-1])
                action = torch.multinomial(flat_probs, 1).reshape(logits.shape[:-1])
            actions[name] = action
            log_probs[name] = log_softmax.gather(-1, action.unsqueeze(-1)).squeeze(-1)
            if compute_entropy:
                entropies[name] = -(probs * log_softmax).sum(dim=-1)
        return actions, log_probs, entropies

    def build_distributions(self, output: PolicyOutput) -> dict[str, Categorical]:
        return {
            "entry_operational": Categorical(logits=output.entry_operational_logits),
            "entry_semantic": Categorical(logits=output.entry_semantic_logits),
            "management_operational": Categorical(logits=output.management_operational_logits),
            "management_semantic": Categorical(logits=output.management_semantic_logits),
        }

    def evaluate_actions(
        self,
        output: PolicyOutput,
        actions: Mapping[str, Tensor],
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        distributions = self.build_distributions(output)
        log_probs: dict[str, Tensor] = {}
        entropies: dict[str, Tensor] = {}
        for name, distribution in distributions.items():
            action = actions[name]
            log_probs[name] = distribution.log_prob(action)
            entropies[name] = distribution.entropy()
        return log_probs, entropies

    def _run_lstm(
        self,
        inputs: Tensor,
        hidden_h: Tensor,
        hidden_c: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.actor_lstm is None:
            raise RuntimeError("actor_lstm is not available when actor_sequence_core='retnet_tiny'.")
        outputs = []
        h_t = hidden_h
        c_t = hidden_c
        for start, end in self._recurrent_segments(episode_starts):
            reset_mask = (~episode_starts[:, start]).to(inputs.dtype).view(1, -1, 1)
            h_t = h_t * reset_mask
            c_t = c_t * reset_mask
            out_t, (h_t, c_t) = self.actor_lstm(inputs[:, start:end, :], (h_t, c_t))
            outputs.append(out_t)
        return torch.cat(outputs, dim=1), h_t, c_t

    def _run_single_step_lstm(
        self,
        inputs: Tensor,
        hidden_h: Tensor,
        hidden_c: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.actor_lstm is None:
            raise RuntimeError("actor_lstm is not available when actor_sequence_core='retnet_tiny'.")
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(1, -1, 1)
        hidden_h = hidden_h * reset_mask
        hidden_c = hidden_c * reset_mask
        outputs, (hidden_h, hidden_c) = self.actor_lstm(inputs, (hidden_h, hidden_c))
        return outputs, hidden_h, hidden_c

    def _run_retnet_tiny(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_retnet is None:
            raise RuntimeError("actor_retnet is required when actor_sequence_core='retnet_tiny'.")
        outputs = []
        h_t = hidden.squeeze(0)
        for step in range(inputs.shape[1]):
            reset_mask = (~episode_starts[:, step]).to(inputs.dtype).view(-1, 1)
            h_t = h_t * reset_mask
            out_t, h_t = self.actor_retnet.step(inputs[:, step, :], h_t)
            outputs.append(out_t.unsqueeze(1))
        return torch.cat(outputs, dim=1), h_t.unsqueeze(0)

    def _run_single_step_retnet_tiny(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_retnet is None:
            raise RuntimeError("actor_retnet is required when actor_sequence_core='retnet_tiny'.")
        h_t = hidden.squeeze(0)
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(-1, 1)
        h_t = h_t * reset_mask
        out_t, h_t = self.actor_retnet.step(inputs[:, 0, :], h_t)
        return out_t.unsqueeze(1), h_t.unsqueeze(0)

    def _run_mamba_tiny(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_mamba is None:
            raise RuntimeError("actor_mamba is required when actor_sequence_core='mamba_tiny'.")
        outputs = []
        h_t = hidden.squeeze(0)
        for step in range(inputs.shape[1]):
            reset_mask = (~episode_starts[:, step]).to(inputs.dtype).view(-1, 1)
            h_t = h_t * reset_mask
            out_t, h_t = self.actor_mamba.step(inputs[:, step, :], h_t)
            outputs.append(out_t.unsqueeze(1))
        return torch.cat(outputs, dim=1), h_t.unsqueeze(0)

    def _run_single_step_mamba_tiny(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_mamba is None:
            raise RuntimeError("actor_mamba is required when actor_sequence_core='mamba_tiny'.")
        h_t = hidden.squeeze(0)
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(-1, 1)
        h_t = h_t * reset_mask
        out_t, h_t = self.actor_mamba.step(inputs[:, 0, :], h_t)
        return out_t.unsqueeze(1), h_t.unsqueeze(0)

    def _run_mamba_full_local(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_mamba_full is None:
            raise RuntimeError(
                "actor_mamba_full is required when actor_sequence_core='mamba_full_local'."
            )
        h_t = hidden.squeeze(0)
        outputs = []
        for start, end in self._recurrent_segments(episode_starts):
            reset_mask = (~episode_starts[:, start]).to(inputs.dtype).view(-1, 1)
            h_t = h_t * reset_mask
            seg_out, h_t = self.actor_mamba_full.forward_sequence(
                inputs[:, start:end, :], h_t
            )
            outputs.append(seg_out)
        return torch.cat(outputs, dim=1), h_t.unsqueeze(0)

    def _run_single_step_mamba_full_local(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_mamba_full is None:
            raise RuntimeError(
                "actor_mamba_full is required when actor_sequence_core='mamba_full_local'."
            )
        h_t = hidden.squeeze(0)
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(-1, 1)
        h_t = h_t * reset_mask
        out_t, h_t = self.actor_mamba_full.step(inputs[:, 0, :], h_t)
        return out_t.unsqueeze(1), h_t.unsqueeze(0)

    def _run_xlstm(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_xlstm is None:
            raise RuntimeError("actor_xlstm is required when actor_sequence_core='xlstm'.")
        h_t = hidden.squeeze(0)
        outputs = []
        for start, end in self._recurrent_segments(episode_starts):
            reset_mask = (~episode_starts[:, start]).to(inputs.dtype).view(-1, 1)
            h_t = _to_dtype_if_needed(h_t, inputs.dtype) * reset_mask
            seg_out, h_t = self.actor_xlstm.forward_sequence(inputs[:, start:end, :], h_t)
            outputs.append(seg_out)
        return torch.cat(outputs, dim=1), h_t.unsqueeze(0)

    def _run_single_step_xlstm(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_xlstm is None:
            raise RuntimeError("actor_xlstm is required when actor_sequence_core='xlstm'.")
        h_t = hidden.squeeze(0)
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(-1, 1)
        h_t = _to_dtype_if_needed(h_t, inputs.dtype) * reset_mask
        out_t, h_t = self.actor_xlstm.step(inputs[:, 0, :], h_t)
        return out_t.unsqueeze(1), h_t.unsqueeze(0)

    def _run_hybrid_mamba_retnet_gru(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_hybrid is None:
            raise RuntimeError(
                "actor_hybrid is required when actor_sequence_core='hybrid_mamba_retnet_gru'."
            )
        h_t = hidden.squeeze(0)
        outputs = []
        for start, end in self._recurrent_segments(episode_starts):
            reset_mask = (~episode_starts[:, start]).to(inputs.dtype).view(-1, 1)
            h_t = h_t * reset_mask
            seg_out, h_t = self.actor_hybrid.forward_sequence(
                inputs[:, start:end, :], h_t
            )
            outputs.append(seg_out)
        return torch.cat(outputs, dim=1), h_t.unsqueeze(0)

    def _run_single_step_hybrid_mamba_retnet_gru(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.actor_hybrid is None:
            raise RuntimeError(
                "actor_hybrid is required when actor_sequence_core='hybrid_mamba_retnet_gru'."
            )
        h_t = hidden.squeeze(0)
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(-1, 1)
        h_t = h_t * reset_mask
        out_t, h_t = self.actor_hybrid.step(inputs[:, 0, :], h_t)
        return out_t.unsqueeze(1), h_t.unsqueeze(0)

    def _run_hybrid_retnet_gru_mambagate(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        if self.actor_mambagate is None:
            raise RuntimeError(
                "actor_mambagate is required when actor_sequence_core='hybrid_retnet_gru_mambagate'."
            )
        h_t = hidden.squeeze(0)
        outputs = []
        raw_weight_segments: list[Tensor] = []
        effective_weight_segments: list[Tensor] = []
        for start, end in self._recurrent_segments(episode_starts):
            reset_mask = (~episode_starts[:, start]).to(inputs.dtype).view(-1, 1)
            h_t = h_t * reset_mask
            seg_out, h_t = self.actor_mambagate.forward_sequence(
                inputs[:, start:end, :], h_t
            )
            outputs.append(seg_out)
            if self.actor_mambagate.last_gate_raw_weights_tensor is not None:
                raw_weight_segments.append(self.actor_mambagate.last_gate_raw_weights_tensor)
            if self.actor_mambagate.last_gate_effective_weights_tensor is not None:
                effective_weight_segments.append(self.actor_mambagate.last_gate_effective_weights_tensor)
        raw_weights = torch.cat(raw_weight_segments, dim=1) if raw_weight_segments else None
        effective_weights = (
            torch.cat(effective_weight_segments, dim=1) if effective_weight_segments else None
        )
        self.actor_mambagate.last_gate_raw_weights_tensor = None
        self.actor_mambagate.last_gate_effective_weights_tensor = None
        return torch.cat(outputs, dim=1), h_t.unsqueeze(0), raw_weights, effective_weights

    def _run_single_step_hybrid_retnet_gru_mambagate(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        if self.actor_mambagate is None:
            raise RuntimeError(
                "actor_mambagate is required when actor_sequence_core='hybrid_retnet_gru_mambagate'."
            )
        h_t = hidden.squeeze(0)
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(-1, 1)
        h_t = h_t * reset_mask
        out_t, h_t = self.actor_mambagate.step(inputs[:, 0, :], h_t)
        raw_weights = self.actor_mambagate.last_gate_raw_weights_tensor
        effective_weights = self.actor_mambagate.last_gate_effective_weights_tensor
        raw_weights = raw_weights.unsqueeze(1) if raw_weights is not None else None
        effective_weights = effective_weights.unsqueeze(1) if effective_weights is not None else None
        self.actor_mambagate.last_gate_raw_weights_tensor = None
        self.actor_mambagate.last_gate_effective_weights_tensor = None
        return out_t.unsqueeze(1), h_t.unsqueeze(0), raw_weights, effective_weights

    def _run_gru_retnet_concat(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.actor_long_context is None:
            raise RuntimeError(
                "actor_long_context is required when actor_sequence_core='gru_retnet_concat'."
            )
        h_t = hidden.squeeze(0)
        outputs = []
        long_contexts = []
        for start, end in self._recurrent_segments(episode_starts):
            reset_mask = (~episode_starts[:, start]).to(inputs.dtype).view(-1, 1)
            h_t = h_t * reset_mask
            seg_out, h_t, seg_long = self.actor_long_context.forward_sequence(
                inputs[:, start:end, :], h_t
            )
            outputs.append(seg_out)
            long_contexts.append(seg_long)
        return torch.cat(outputs, dim=1), h_t.unsqueeze(0), torch.cat(long_contexts, dim=1)

    def _run_single_step_gru_retnet_concat(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.actor_long_context is None:
            raise RuntimeError(
                "actor_long_context is required when actor_sequence_core='gru_retnet_concat'."
            )
        h_t = hidden.squeeze(0)
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(-1, 1)
        h_t = h_t * reset_mask
        out_t, h_t, long_context = self.actor_long_context.step(inputs[:, 0, :], h_t)
        return out_t.unsqueeze(1), h_t.unsqueeze(0), long_context.unsqueeze(1)

    def _run_gru(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts: Tensor,
        gru: nn.GRU,
    ) -> tuple[Tensor, Tensor]:
        outputs = []
        h_t = hidden
        for start, end in self._recurrent_segments(episode_starts):
            reset_mask = (~episode_starts[:, start]).to(inputs.dtype).view(1, -1, 1)
            h_t = h_t * reset_mask
            out_t, h_t = gru(inputs[:, start:end, :], h_t)
            outputs.append(out_t)
        return torch.cat(outputs, dim=1), h_t

    def _run_single_step_gru(
        self,
        inputs: Tensor,
        hidden: Tensor,
        episode_starts_step: Tensor,
        gru: nn.GRU,
    ) -> tuple[Tensor, Tensor]:
        reset_mask = (~episode_starts_step).to(inputs.dtype).view(1, -1, 1)
        hidden = hidden * reset_mask
        outputs, hidden = gru(inputs, hidden)
        return outputs, hidden

    def _apply_mask(self, logits: Tensor, mask: Tensor | None, fallback_index: int) -> Tensor:
        if mask is None:
            return logits
        if mask.dim() == logits.dim() - 1:
            mask = mask.unsqueeze(1)
        if mask.dtype != torch.bool:
            mask = mask > 0
        mask = mask.to(logits.device)
        invalid_logit = HALF_INVALID_LOGIT if logits.dtype in (torch.float16, torch.bfloat16) else INVALID_LOGIT
        masked = logits.masked_fill(~mask, invalid_logit)
        all_invalid = ~mask.any(dim=-1, keepdim=True)
        fallback = torch.full_like(masked, invalid_logit)
        fallback[..., fallback_index] = 0.0
        masked = torch.where(all_invalid, fallback, masked)
        return masked

    @staticmethod
    def _recurrent_segments(episode_starts: Tensor) -> list[tuple[int, int]]:
        seq_len = int(episode_starts.shape[1])
        if seq_len <= 1:
            return [(0, seq_len)]
        boundary_steps = torch.nonzero(torch.any(episode_starts[:, 1:], dim=0), as_tuple=False).flatten()
        starts = [0]
        if boundary_steps.numel() > 0:
            starts.extend(int(step) + 1 for step in boundary_steps.cpu().tolist())
        return [(start, starts[idx + 1] if idx + 1 < len(starts) else seq_len) for idx, start in enumerate(starts)]

    @staticmethod
    def _ensure_time_axis(tensor: Tensor) -> tuple[Tensor, bool]:
        if tensor.dim() == 2:
            return tensor.unsqueeze(1), True
        if tensor.dim() != 3:
            raise ValueError("Expected tensor with shape [batch, features] or [batch, time, features].")
        return tensor, False

    @staticmethod
    def _ensure_oracle_context_axis(
        context: Tensor | None,
        expected_dim: int,
        reference: Tensor,
    ) -> Tensor:
        if context is None:
            batch = reference.shape[0]
            seq_len = reference.shape[1]
            return torch.zeros(
                batch, seq_len, expected_dim, device=reference.device, dtype=reference.dtype
            )
        if context.dim() == 2:
            context = context.unsqueeze(1)
        if context.dim() != 3:
            raise ValueError(
                f"Oracle context must have shape [batch, features] or [batch, time, features], "
                f"got {tuple(context.shape)}"
            )
        if context.shape[-1] != expected_dim:
            raise ValueError(
                f"Oracle context last dim {context.shape[-1]} != expected {expected_dim}"
            )
        return context.to(dtype=reference.dtype, device=reference.device)

    @staticmethod
    def _maybe_squeeze_time(tensor: Tensor, squeeze: bool) -> Tensor:
        return tensor.squeeze(1) if squeeze else tensor

    @staticmethod
    def _prepare_episode_starts(
        episode_starts: Tensor | None,
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Tensor:
        if episode_starts is None:
            return torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        if episode_starts.dim() == 1:
            episode_starts = episode_starts.unsqueeze(1)
        if episode_starts.shape != (batch_size, seq_len):
            raise ValueError(
                f"episode_starts must have shape {(batch_size, seq_len)}, got {tuple(episode_starts.shape)}"
            )
        return episode_starts.to(device=device, dtype=torch.bool)
