# Emergent Body AI: biologically plausible body-brain co-evolution.

from emergent_body_ai.environment import Environment2D, FoodSource
from emergent_body_ai.physiology import HomeostaticState, PhysiologyConfig
from emergent_body_ai.visualizer import render_trajectory_svg
from emergent_body_ai.body import WormBody, Segment, AntagonistMuscle
from emergent_body_ai.sensors import ChemicalSensor, TemperatureSensor, TouchSensor
from emergent_body_ai.controller import SimpleNeuralController

__all__ = [
    "HomeostaticState",
    "PhysiologyConfig",
    "Environment2D",
    "FoodSource",
    "render_trajectory_svg",
    "WormBody",
    "Segment",
    "AntagonistMuscle",
    "ChemicalSensor",
    "TemperatureSensor",
    "TouchSensor",
    "SimpleNeuralController",
]
