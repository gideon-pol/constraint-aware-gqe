from dataclasses import dataclass
from typing import List
import torch
import torch.optim

from core.topology import QuantumDevice

@dataclass
class TrainingConfig:
    name: str
    train_size: int
    seq_len: int
    device: QuantumDevice
    model_type: str
    generator: torch.nn.Module = None
    opt: torch.optim.Optimizer = None
    losses: List[float] = None
    predicted_energies: List[float] = None
    true_energies: List[float] = None
    sampling_size: int = 0

    def __post_init__(self):
        if self.losses is None:
            self.losses = []
        if self.predicted_energies is None:
            self.predicted_energies = []
        if self.true_energies is None:
            self.true_energies = [] 