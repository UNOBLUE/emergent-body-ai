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

    def apply_plasticity(
        self,
        modulator: float = 0.0,
        dt: float = 0.1,
        return_magnitude: bool = True,
    ) -> float:
        """Update lifetime synaptic weights using modulated Hebbian-Oja plasticity.

        Returns the mean absolute weight shift from the inherited genome weights
        (or 0.0 when return_magnitude is False to avoid unused per-tick overhead).
        """
        if not self.genome.plasticity_enabled or self.genome.learning_rate <= 0.0:
            return 0.0

        n = self.genome.num_neurons
        states = self.states
        biases = self.genome.biases
        activations = [_sigmoid(states[i] + biases[i]) for i in range(n)]
        centered = [a - 0.5 for a in activations]

        lam = self.genome.memory_decay
        if lam < 0.5:
            lam = 0.5
        elif lam > 0.99:
            lam = 0.99
        one_minus_lam = 1.0 - lam

        if modulator >= 0.0:
            mod_factor = min(3.5, 1.0 + self.genome.homeostatic_mod_gain * modulator)
        elif modulator >= -0.12:
            mod_factor = 1.0 + (modulator / 0.12)
        else:
            mod_factor = max(-0.5, 0.4 * self.genome.homeostatic_mod_gain * (modulator + 0.12))
        eta = self.genome.learning_rate
        hebb = self.genome.hebbian_coeff
        oja = self.genome.oja_decay
        dt_eta_mod = dt * eta * mod_factor

        pw = self.plastic_weights
        gw = self.genome.weights
        et = self.eligibility_traces
        abs_w_sum = 0.0

        for i in range(n):
            post = centered[i]
            oja_post2 = oja * post * post
            pw_row = pw[i]
            gw_row = gw[i]
            et_row = et[i]
            for j in range(n):
                trace = lam * et_row[j] + one_minus_lam * (post * centered[j])
                et_row[j] = trace
                w_val = pw_row[j]
                updated = w_val + dt_eta_mod * (hebb * trace - oja_post2 * (w_val - gw_row[j]))
                if updated > 5.0:
                    updated = 5.0
                elif updated < -5.0:
                    updated = -5.0
                pw_row[j] = updated
                abs_w_sum += updated if updated >= 0.0 else -updated

        # Mild homeostatic Hebbian-Oja plasticity on sensory->interneuron and interneuron->motor synapses
        dt_io_mod = dt * (eta * 0.18) * mod_factor
        last_in = self._last_inputs
        n_last_in = len(last_in)
        clamped_in = [
            2.0 if v > 2.0 else (-2.0 if v < -2.0 else v)
            for v in last_in
        ]
        p_in = self.plastic_input_weights
        g_in = self.genome.input_weights
        for i in range(n):
            post = centered[i]
            oja_post2 = oja * post * post
            hebb_post = hebb * post
            in_row = p_in[i]
            g_in_row = g_in[i]
            limit_k = len(in_row) if len(in_row) < n_last_in else n_last_in
            for k in range(limit_k):
                val = in_row[k]
                updated_in = val + dt_io_mod * (hebb_post * clamped_in[k] - oja_post2 * (val - g_in_row[k]))
                if updated_in > 4.0:
                    updated_in = 4.0
                elif updated_in < -4.0:
                    updated_in = -4.0
                in_row[k] = updated_in

        p_out = self.plastic_output_weights
        g_out = self.genome.output_weights
        for m_idx in range(len(p_out)):
            out_row = p_out[m_idx]
            g_out_row = g_out[m_idx]
            limit_j = n if n < len(out_row) else len(out_row)
            dot = 0.0
            for j in range(limit_j):
                dot += out_row[j] * activations[j]
            post_m = _sigmoid(dot) - 0.5
            oja_pm2 = oja * post_m * post_m
            hebb_pm = hebb * post_m
            for j in range(limit_j):
                val = out_row[j]
                updated_out = val + dt_io_mod * (hebb_pm * centered[j] - oja_pm2 * (val - g_out_row[j]))
                if updated_out > 4.0:
                    updated_out = 4.0
                elif updated_out < -4.0:
                    updated_out = -4.0
                out_row[j] = updated_out

        if n > 0:
            dens = (abs_w_sum / (n * n)) / 1.5
            self._synapse_density = 2.0 if dens > 2.0 else dens
        else:
            self._synapse_density = 0.0
        return self.plasticity_magnitude() if return_magnitude else 0.0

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

    def signal_output(self) -> float:
        """Continuous meaning-agnostic physical emission signal (e.g. pulse/bioluminescence) in [0, 1]."""
        if self.genome.num_neurons == 0 or not self.states:
            return 0.0
        return _sigmoid(self.states[-1] + self.genome.biases[-1])

    def signal_quality(self) -> float:
        """Continuous meaning-agnostic signal attribute (e.g. pitch / color hue) in [-1, 1]."""
        if self.genome.num_neurons < 2 or len(self.states) < 2:
            return 0.0
        return _sigmoid(self.states[-2] + self.genome.biases[-2]) * 2.0 - 1.0
