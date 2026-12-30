"""Continuous-Time Recurrent Neural Network (CTRNN) with evolvable synaptic plasticity."""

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
    """Continuous-time recurrent neural network with lifetime synaptic plasticity.

    Dynamics: tau_i * dx_i/dt = -x_i + sum_j w_ij(t) * sigma(x_j + bias_j) + I_i
    Note: genome.weights remain immutable across an organism's lifetime so that
    lifetime learning and evolutionary inheritance stay cleanly separated.
    """

    genome: Genome
    states: list[float] = field(default_factory=list)
    recovery_states: list[float] = field(default_factory=list)
    plastic_weights: list[list[float]] = field(default_factory=list)
    eligibility_traces: list[list[float]] = field(default_factory=list)
    plastic_input_weights: list[list[float]] = field(default_factory=list)
    plastic_output_weights: list[list[float]] = field(default_factory=list)
    _last_inputs: list[float] = field(default_factory=list, repr=False)
    _last_mean_firing: float = field(default=0.5, repr=False)
    _synapse_density: float = field(default=1.0, repr=False)

    def __post_init__(self) -> None:
        n = self.genome.num_neurons
        if len(self.states) != n:
            self.states = [0.0] * n
        if len(self.recovery_states) != n:
            self.recovery_states = [0.0] * n
        if len(self.plastic_weights) != n:
            self.plastic_weights = [list(row) for row in self.genome.weights]
        if len(self.eligibility_traces) != n:
            self.eligibility_traces = [[0.0] * n for _ in range(n)]
        if len(self.plastic_input_weights) != n:
            self.plastic_input_weights = [list(row) for row in self.genome.input_weights]
        if len(self.plastic_output_weights) != len(self.genome.output_weights):
            self.plastic_output_weights = [list(row) for row in self.genome.output_weights]
        if len(self._last_inputs) != self.genome.num_inputs:
            self._last_inputs = [0.0] * self.genome.num_inputs
        self._synapse_density = self._compute_synapse_density()

    def _compute_synapse_density(self) -> float:
        n = self.genome.num_neurons
        if n <= 0:
            return 0.0
        total = 0.0
        count = 0
        for row in self.plastic_weights:
            for w in row:
                total += abs(w)
                count += 1
        return min(2.0, (total / max(1, count)) / 1.5)

    def dynamic_energy_cost(self) -> float:
        """Compute per-tick neural signaling cost from neuron count, firing rate, and synaptic density.

        Uses quadratic synaptic-density scaling anchored at 1.0 for mean |w| = 1.5 so
        sparse circuits stay inexpensive while bloated weights incur super-linear upkeep.
        """
        extra_neurons = max(0, self.genome.num_neurons - 10)
        if extra_neurons <= 0:
            return 0.0
        return (
            0.000018
            * extra_neurons
            * (0.4 + 0.6 * self._last_mean_firing)
            * (0.3 + 0.7 * (self._synapse_density ** 2))
        )

    def step(
        self,
        inputs: Sequence[float],
        dt: float = 0.1,
        neuromod_state: float = 0.0,
    ) -> list[float]:
        """Integrate neural dynamics for one tick and return firing rates.

        neuromod_state in [-1, 1] models serotonin/octopamine-like state switching
        (e.g., dwelling vs roaming) by modulating neural gain.
        """
        n = self.genome.num_neurons
        self._last_inputs = [
            float(inputs[k]) if k < len(inputs) else 0.0
            for k in range(self.genome.num_inputs)
        ]
        gain = min(2.0, max(0.4, 1.0 + 0.35 * self.genome.neuromod_gain * neuromod_state))
        activations = [
            _sigmoid(gain * (self.states[j] + self.genome.biases[j]))
            for j in range(n)
        ]

        adapt_gain = max(0.0, self.genome.adaptation_current_gain)
        next_states: list[float] = [0.0] * n
        next_recovery: list[float] = [0.0] * n
        for i in range(n):
            rec_sum = 0.0
            w_row = self.plastic_weights[i]
            for j in range(n):
                rec_sum += w_row[j] * activations[j]

            ext_input = 0.0
            in_row = self.plastic_input_weights[i]
            for k in range(min(len(inputs), len(in_row))):
                ext_input += in_row[k] * inputs[k]

            tau = max(0.05, self.genome.taus[i])
            xi = self.states[i]
            wi = self.recovery_states[i]
            if adapt_gain > 0.0:
                dxdt = (-xi + rec_sum + ext_input - adapt_gain * wi) / tau
                dwdt = (xi - 0.45 * wi) / (tau * 6.0)
                next_recovery[i] = min(10.0, max(-10.0, wi + dt * dwdt))
            else:
                dxdt = (-xi + rec_sum + ext_input) / tau
            next_states[i] = min(15.0, max(-15.0, xi + dt * dxdt))

        self.states = next_states
        self.recovery_states = next_recovery
        out_acts = [
            _sigmoid(self.states[i] + self.genome.biases[i])
            for i in range(n)
        ]
        self._last_mean_firing = sum(out_acts) / max(1, n)
        return out_acts

    def apply_plasticity(self, modulator: float = 0.0, dt: float = 0.1) -> float:
        """Update lifetime synaptic weights using modulated Hebbian-Oja plasticity.

        Returns the mean absolute weight shift from the inherited genome weights.
        """
        if not self.genome.plasticity_enabled or self.genome.learning_rate <= 0.0:
            return 0.0

        n = self.genome.num_neurons
        activations = [
            _sigmoid(self.states[i] + self.genome.biases[i])
            for i in range(n)
        ]
        lam = min(0.99, max(0.5, self.genome.memory_decay))
        mod_factor = max(0.0, 1.0 + self.genome.homeostatic_mod_gain * modulator)
        eta = self.genome.learning_rate
        hebb = self.genome.hebbian_coeff
        oja = self.genome.oja_decay

        for i in range(n):
            post = activations[i] - 0.5
            for j in range(n):
                pre = activations[j] - 0.5
                trace = lam * self.eligibility_traces[i][j] + (1.0 - lam) * (post * pre)
                self.eligibility_traces[i][j] = trace

                learned_delta = self.plastic_weights[i][j] - self.genome.weights[i][j]
                dw = dt * eta * mod_factor * (hebb * trace - oja * (post * post) * learned_delta)
                updated = self.plastic_weights[i][j] + dw
                self.plastic_weights[i][j] = min(5.0, max(-5.0, updated))

        # Mild homeostatic Hebbian-Oja plasticity on sensory->interneuron and interneuron->motor synapses
        io_eta = eta * 0.12
        for i in range(n):
            post = activations[i] - 0.5
            in_row = self.plastic_input_weights[i]
            g_in_row = self.genome.input_weights[i]
            for k in range(min(len(in_row), len(self._last_inputs))):
                pre_in = max(-2.0, min(2.0, self._last_inputs[k]))
                learned_in = in_row[k] - g_in_row[k]
                dw_in = dt * io_eta * mod_factor * (hebb * post * pre_in - oja * (post * post) * learned_in)
                in_row[k] = min(4.0, max(-4.0, in_row[k] + dw_in))

        for m_idx in range(len(self.plastic_output_weights)):
            out_row = self.plastic_output_weights[m_idx]
            g_out_row = self.genome.output_weights[m_idx]
            m_act = _sigmoid(sum(out_row[j] * activations[j] for j in range(min(n, len(out_row)))))
            post_m = m_act - 0.5
            for j in range(min(n, len(out_row))):
                pre_j = activations[j] - 0.5
                learned_out = out_row[j] - g_out_row[j]
                dw_out = dt * io_eta * mod_factor * (hebb * post_m * pre_j - oja * (post_m * post_m) * learned_out)
                out_row[j] = min(4.0, max(-4.0, out_row[j] + dw_out))

        self._synapse_density = self._compute_synapse_density()
        return self.plasticity_magnitude()

    def plasticity_magnitude(self) -> float:
        """Return mean absolute weight deviation from inherited genome weights."""
        n = self.genome.num_neurons
        if n == 0:
            return 0.0
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(n):
                total += abs(self.plastic_weights[i][j] - self.genome.weights[i][j])
                count += 1
            for k in range(len(self.plastic_input_weights[i])):
                total += abs(self.plastic_input_weights[i][k] - self.genome.input_weights[i][k])
                count += 1
        for m_idx in range(len(self.plastic_output_weights)):
            for j in range(len(self.plastic_output_weights[m_idx])):
                total += abs(self.plastic_output_weights[m_idx][j] - self.genome.output_weights[m_idx][j])
                count += 1
        return total / max(1, count)

    def reset_memory(self) -> None:
        """Reset lifetime learned weights, eligibility traces, and neural states."""
        n = self.genome.num_neurons
        self.states = [0.0] * n
        self.recovery_states = [0.0] * n
        self.plastic_weights = [list(row) for row in self.genome.weights]
        self.eligibility_traces = [[0.0] * n for _ in range(n)]
        self.plastic_input_weights = [list(row) for row in self.genome.input_weights]
        self.plastic_output_weights = [list(row) for row in self.genome.output_weights]
        self._last_inputs = [0.0] * self.genome.num_inputs
        self._last_mean_firing = 0.5
        self._synapse_density = self._compute_synapse_density()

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
            if l_idx < len(self.plastic_output_weights):
                l_raw = sum(
                    self.plastic_output_weights[l_idx][j] * activations[j]
                    for j in range(self.genome.num_neurons)
                )
                l_val = _sigmoid(l_raw)
            if r_idx < len(self.plastic_output_weights):
                r_raw = sum(
                    self.plastic_output_weights[r_idx][j] * activations[j]
                    for j in range(self.genome.num_neurons)
                )
                r_val = _sigmoid(r_raw)
            left.append(l_val)
            right.append(r_val)

        return left, right

    def appendage_outputs(self) -> tuple[float, float]:
        """Decode paired left/right appendage drive signals in [0, 1] from neural states."""
        n = self.genome.num_neurons
        if n == 0:
            return 0.5, 0.5
        activations = [
            _sigmoid(self.states[j] + self.genome.biases[j])
            for j in range(n)
        ]
        # Use dedicated output rows if available, otherwise derive from tail-end interneurons
        if len(self.plastic_output_weights) >= 2:
            l_row = self.plastic_output_weights[-2]
            r_row = self.plastic_output_weights[-1]
            l_val = _sigmoid(sum(l_row[j] * activations[j] for j in range(min(n, len(l_row)))))
            r_val = _sigmoid(sum(r_row[j] * activations[j] for j in range(min(n, len(r_row)))))
            return l_val, r_val
        return activations[0], activations[-1]
