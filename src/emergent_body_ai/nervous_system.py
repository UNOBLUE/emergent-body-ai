"""Continuous-Time Recurrent Neural Network (CTRNN) controller."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from emergent_body_ai.genome import Genome


def _sigmoid(x: float) -> float:
    x_clamped = min(20.0, max(-20.0, x))
    return 1.0 / (1.0 + math.exp(-x_clamped))


@dataclass
class CTRNN:
    """Continuous-time recurrent neural network driven by genome parameters.

    Dynamics: tau_i * dx_i/dt = -x_i + sum_j w_ij * sigma(x_j + bias_j) + I_i
    """

    genome: Genome
    states: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.states) != self.genome.num_neurons:
            self.states = [0.0] * self.genome.num_neurons

    def step(self, inputs: Sequence[float], dt: float = 0.1) -> list[float]:
        """Integrate neural dynamics for one tick and return firing rates."""
        n = self.genome.num_neurons
        activations = [
            _sigmoid(self.states[j] + self.genome.biases[j])
            for j in range(n)
        ]

        next_states: list[float] = [0.0] * n
        for i in range(n):
            rec_sum = 0.0
            w_row = self.genome.weights[i]
            for j in range(n):
                rec_sum += w_row[j] * activations[j]

            ext_input = 0.0
            in_row = self.genome.input_weights[i]
            for k in range(min(len(inputs), len(in_row))):
                ext_input += in_row[k] * inputs[k]

            tau = max(0.05, self.genome.taus[i])
            dxdt = (-self.states[i] + rec_sum + ext_input) / tau
            next_states[i] = min(15.0, max(-15.0, self.states[i] + dt * dxdt))

        self.states = next_states
        return [
            _sigmoid(self.states[i] + self.genome.biases[i])
            for i in range(n)
        ]

    def motor_outputs(self, num_segments: int) -> tuple[list[float], list[float]]:
        """Decode neural activations into antagonistic (left, right) muscle signals."""
        num_joints = max(1, num_segments - 1)
        activations = [
            _sigmoid(self.states[j] + self.genome.biases[j])
            for j in range(self.genome.num_neurons)
        ]

        left: list[float] = []
        right: list[float] = []
        for joint_idx in range(num_joints):
            l_idx = joint_idx * 2
            r_idx = joint_idx * 2 + 1
            l_val = 0.5
            r_val = 0.5
            if l_idx < len(self.genome.output_weights):
                l_raw = sum(
                    self.genome.output_weights[l_idx][j] * activations[j]
                    for j in range(self.genome.num_neurons)
                )
                l_val = _sigmoid(l_raw)
            if r_idx < len(self.genome.output_weights):
                r_raw = sum(
                    self.genome.output_weights[r_idx][j] * activations[j]
                    for j in range(self.genome.num_neurons)
                )
                r_val = _sigmoid(r_raw)
            left.append(l_val)
            right.append(r_val)

        return left, right
