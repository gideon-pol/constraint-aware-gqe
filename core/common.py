import pennylane as qml
from abc import ABC, abstractmethod
import torch
from typing import List, Tuple

RESULTS_DIR = "results"
LOADING_DIR = "safe_results"

class CircuitGenerator(ABC):
    """Abstract base class for circuit generators."""
    
    @abstractmethod
    def generate(self, n_sequences: int, max_new_tokens: int, temperature: float = 1.0, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate circuit representations and their predicted energies.
        
        Args:
            n_sequences: Number of sequences to generate
            max_new_tokens: Maximum number of new tokens to generate per sequence
            temperature: Temperature for sampling (higher = more random)
            device: Device to generate on ("cpu" or "cuda")
            
        Returns:
            Tuple containing:
                - token_sequences: Tensor containing operator indices
                - predicted_energies: Tensor of shape (n_sequences, 1) containing predicted energies
        """
        pass
    
    @abstractmethod
    def convert_to_quantum_circuit(self, token_sequence: torch.Tensor) -> List[qml.operation.Operator]:
        """Convert a token sequence to a list of PennyLane operators.
        
        Args:
            token_sequence: Tensor containing abstract operator representation
            
        Returns:
            List of PennyLane operators
        """
        pass
    
    @abstractmethod
    def calculate_loss(self, tokens: torch.Tensor, energies: torch.Tensor) -> torch.Tensor:
        """Calculate loss for training.
        
        Args:
            tokens: Tensor containing abstract operator representations
            energies: Tensor containing energies
            
        Returns:
            Loss tensor
        """
        pass

    @abstractmethod
    def generate_random_circuits(self, n_sequences: int, seq_len: int, device: str = "cpu") -> torch.Tensor:
        """Generate random circuit token sequences.
        
        Args:
            n_sequences: Number of sequences to generate
            seq_len: Length of each sequence
            device: Device to generate on ("cpu" or "cuda")
            
        Returns:
            Tensor containing abstract operator representations
        """
        pass