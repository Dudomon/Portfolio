"""Run131-only environment fixes; importing this module changes no other env."""
from __future__ import annotations

import numpy as np

from gold_rl.revival import RevivalEnv


class Run131Env(RevivalEnv):
    def _split_indicator_median(self, name):
        references = self.metadata.get("run131_reference_medians", {})
        if name in references:
            return float(references[name])
        return super()._split_indicator_median(name)

    def _training_boundary_guard(self):
        return self.config.split == "train" and self.metadata.get("run131", {}).get("training_boundary_guard", False)

    def _action_masks(self):
        masks = super()._action_masks()
        if self._training_boundary_guard() and self.current_index >= self.decision_end - self.max_hold_bars - 1:
            # No new position without its complete lifetime inside train.
            for key in ("entry_operational", "entry_opportunity"):
                masks[key] = np.array([False, True, False], dtype=bool)
            masks["entry_semantic"][:] = False
            masks["entry_semantic"][-1] = True
        return masks

    def supervision_targets(self, index=None):
        targets = super().supervision_targets(index)
        target_index = self.current_index if index is None else int(index)
        if self._training_boundary_guard() and target_index >= self.decision_end - self.max_hold_bars - 1:
            # A data boundary is not a market HOLD lesson; exclude entry loss.
            targets = dict(targets, entry_operational_target=-1, entry_opportunity_target=-1)
        return targets

    def step(self, *args, **kwargs):
        action = args[0] if args else kwargs.get("action", {})
        if (self._training_boundary_guard()
                and self.current_index >= self.decision_end - self.max_hold_bars - 1
                and int(action.get("entry_operational", 1)) in (0, 2)):
            raise RuntimeError("Run131 entry without a complete train lifetime")
        result = super().step(*args, **kwargs)
        if self._training_boundary_guard() and (result[2] or result[3]) and any(s.is_open for s in self.positions):
            raise RuntimeError("Run131 refuses an episode reset with open positions")
        return result
