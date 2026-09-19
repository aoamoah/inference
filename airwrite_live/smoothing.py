"""Live temporal smoothing — the streaming form of the trainer's stage.

Measured in training: hysteresis plus minimum durations roughly halves the
number of fragments a writing episode is broken into (Random Forest 3.53 ->
1.90 predicted fragments per true episode) at no cost to frame accuracy.
That fragmentation is what a user experiences as the detector "cutting out"
mid-stroke.

It is deliberately NOT applied to the recurrent models. Their overlapping
windows already smooth the output, and the same settings measurably hurt
them — episode F1 fell from 29.9 to 17.0 for GRU w30, with fragments per
episode dropping below 1.0, meaning genuine short episodes were being
deleted outright. (Measured on runs with majority-vote window labels; worth
re-measuring on last-frame-labelled runs, whose output is less smeared.)

Parameters come from the spec. From spec v3 min_on is 3 frames, the
shortest pause the evaluation scores, so smoothing cannot erase a pause the
model was asked to find.

`min_off` cannot be honoured exactly in a live stream: filling a gap
requires knowing the gap ended, which means waiting. Rather than delay the
output, this holds the writing state through short dips via the hysteresis
band, which achieves the same thing causally.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LiveSmoother:
    threshold: float
    band: float = 0.2
    min_on: int = 3
    enabled: bool = True

    _state: int = 0
    _pending: int = 0
    _run: int = 0

    @property
    def low(self) -> float:
        return max(0.01, self.threshold - self.band / 2)

    @property
    def high(self) -> float:
        return min(0.99, self.threshold + self.band / 2)

    def reset(self) -> None:
        self._state = self._pending = self._run = 0

    def update(self, probability: float) -> bool:
        """Feed one probability, get the smoothed writing decision."""
        if not self.enabled:
            self._state = int(probability >= self.threshold)
            return bool(self._state)

        target = self._state
        if self._state == 0 and probability >= self.high:
            target = 1
        elif self._state == 1 and probability < self.low:
            target = 0

        if target != self._pending:
            self._pending, self._run = target, 1
        else:
            self._run += 1

        # A state change has to persist before it is believed; a single
        # frame over the line is noise, not the user starting to write
        required = self.min_on if self._pending == 1 else max(1, self.min_on // 2)
        if self._pending != self._state and self._run >= required:
            self._state = self._pending
        return bool(self._state)
