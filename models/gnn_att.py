import inspect
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_networkx
from typing import List, Tuple
import numpy as np

from core.topology import Operator
from core.common import CircuitGenerator

class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Arguments:
            x: Tensor, shape ``[batch_size, seq_len, embedding_dim]``
        """
        encodings = self.pe[:x.size(1)].squeeze(1)  # [seq_len, embedding_dim]
        encodings = encodings.repeat(x.size(0), 1, 1)  # [batch_size, seq_len, embedding_dim]
        x = x + encodings
        return self.dropout(x)

class GNN(nn.Module, CircuitGenerator):
    def __init__(self, device, node_feat_dim, edge_feat_dim, hidden_dim):
        super().__init__()
        self.device = device
        self.hidden_dim = hidden_dim

        # Group operators by their base type (ignoring parameters and placement)
        self.operators = self.device.get_operators()
        self.operator_groups = {}
        for i, op in enumerate(self.operators):
            if op.gate_type_discriminator not in self.operator_groups:
                self.operator_groups[op.gate_type_discriminator] = []
            self.operator_groups[op.gate_type_discriminator].append(i)

        self.single_gates = [op for op in self.operators if op.type == Operator.Type.SINGLE]
        self.two_gates = [op for op in self.operators if op.type == Operator.Type.DOUBLE]
        self.operators = self.single_gates + self.two_gates

        G = self.device.topology.create_graph()
        self.data = from_networkx(G).to("cuda")

        # Calculate dimensions
        self.num_single_gates = len(self.single_gates)
        self.num_two_gates = len(self.two_gates)
        self.num_gates = len(self.operators)
        self.num_nodes = len(self.device.topology.qubits)
        self.num_edges = self.data.edge_index.size(1)

        self.gcn1 = GCNConv(self.hidden_dim, self.hidden_dim, normalize=True, add_self_loops=True, cached=True)
        self.gcn2 = GCNConv(self.hidden_dim, self.hidden_dim, normalize=True, add_self_loops=True, cached=True)

        self.gate_type_head = nn.Linear(self.num_nodes * self.hidden_dim, self.num_gates + 1)

        self.node_placement_head = nn.Linear(self.num_nodes * self.hidden_dim, self.num_nodes)
        self.edge_placement_head = nn.Linear(self.num_nodes * self.hidden_dim, self.num_edges)

        self.gate_embedding = nn.Embedding(self.num_gates + 1, self.hidden_dim)
        self.node_embedding = nn.Embedding(self.num_nodes, self.hidden_dim)
        self.edge_embedding = nn.Embedding(self.num_edges, self.hidden_dim)
        self.positional_encoding = PositionalEncoding(self.hidden_dim, max_len=100)

        self.control_embedding = nn.Embedding(1, self.hidden_dim)  # Learned embedding for control role
        self.target_embedding = nn.Embedding(1, self.hidden_dim)   # Learned embedding for target role
        
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_dim,
                nhead=4,
                dim_feedforward=self.hidden_dim * 4,
                batch_first=True,
                dropout=0.1
            ),
            num_layers=2
        )

        self.to("cuda")

    def encode_sequence_context(self, gate_sequence):
        """Encode the current circuit state into node-specific context."""
        if gate_sequence.size(1) == 0:
            return torch.zeros(1, self.num_nodes, self.gate_embedding.embedding_dim, device=self.device)

        B, T, D = gate_embeddings.shape
        M = self.num_nodes
        
        gate_types = gate_sequence[:, :, 0]  # (B, T)
        placement_indices = gate_sequence[:, :, 1]  # (B, T)
        
        single_gate_mask = (gate_types > 0) & (gate_types <= self.num_single_gates)  # (B, T)
        two_gate_mask = gate_types > self.num_single_gates  # (B, T)
        
        gate_embeddings = self.positional_encoding(self.gate_embedding(gate_types)) # (B, T, D)
        gate_embeddings = self.transformer(gate_embeddings)

        # Build attention queries: one per node
        # (M, D) → (B, M, D)
        node_queries = self.node_embedding.weight.unsqueeze(0).expand(B, M, D)
        node_mask = torch.zeros(B, T, M, device=gate_embeddings.device, dtype=torch.bool)

        placement_indices = gate_sequence[:, :, 1]  # (B, T)
        gate_types = gate_sequence[:, :, 0]  # (B, T)

        single_gate_mask = (gate_types > 0) & (gate_types <= self.num_single_gates)
        two_gate_mask = gate_types > self.num_single_gates

        if single_gate_mask.any():
            batch_indices, token_indices = torch.nonzero(single_gate_mask, as_tuple=True)
            node_ids = placement_indices[batch_indices, token_indices]
            node_mask[batch_indices, token_indices, node_ids] = True

        is_control = torch.zeros_like(node_mask)
        is_target = torch.zeros_like(node_mask)

        if two_gate_mask.any():
            batch_indices, token_indices = torch.nonzero(two_gate_mask, as_tuple=True)
            edge_ids = placement_indices[batch_indices, token_indices]

            u = self.data.edge_index[0, edge_ids]
            v = self.data.edge_index[1, edge_ids]

            is_control[batch_indices, token_indices, u] = True
            is_target[batch_indices, token_indices, v] = True

            node_mask = node_mask | is_control | is_target

        # Masked attention
        # Reshape for attention:
        # gate_embeddings: (B, T, D) -> (B, M, T, D)
        expanded_gate_embeddings = gate_embeddings.unsqueeze(1).expand(-1, M, -1, -1)
        expanded_node_queries = node_queries.unsqueeze(2)  # (B, M, 1, D)

        # Attention scores: dot(q, k)
        attn_scores = (expanded_node_queries * expanded_gate_embeddings).sum(-1)  # (B, M, T)

        fully_masked = torch.all(~node_mask.transpose(1, 2), dim=-1)

        # Mask out irrelevant tokens
        attn_scores[~node_mask.transpose(1, 2)] = float("-inf")  # (B, M, T)

        attn_weights = torch.zeros_like(attn_scores)
        attn_weights[~fully_masked] = torch.softmax(attn_scores[~fully_masked], dim=-1)  # (B, M, T)

        base = gate_embeddings.unsqueeze(1).expand(-1, M, -1, -1)  # (B, M, T, D)

        control = self.control_embedding.weight.expand(B, M, T, -1)  # (B, M, T, D)
        target = self.target_embedding.weight.expand(B, M, T, -1)    # (B, M, T, D)

        # Role masks: (B, T, M) → (B, M, T, 1)
        control_mask = is_control.transpose(1, 2).unsqueeze(-1)
        target_mask = is_target.transpose(1, 2).unsqueeze(-1)

        role_adjusted = base + control_mask * control + target_mask * target

        # Weighted sum of gate embeddings
        # (B, M, T, 1) * (B, 1, T, D) → (B, M, T, D)
        weighted_gates = attn_weights.unsqueeze(-1) * role_adjusted
        node_contexts = weighted_gates.sum(dim=2)  # (B, M, D)

        return node_contexts

    def forward(self, data, seq_context):
        x = self.gcn1(seq_context, data.edge_index)
        x = self.gcn2(x, data.edge_index)  # (batch_size, num_nodes, hidden_dim)

        global_node_features = x.view(x.size(0), -1)  # (batch_size, num_nodes * hidden_dim)
        gate_logits = self.gate_type_head(global_node_features)  # (batch_size, num_gates + 1)
        node_logits = self.node_placement_head(global_node_features)  # (batch_size, num_nodes)
        edge_logits = self.edge_placement_head(global_node_features)  # (batch_size, num_edges)
        
        return gate_logits, (node_logits, edge_logits)

    @torch.no_grad()
    def generate(self, n_sequences: int, max_new_tokens: int, temperature: float = 1.0, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate circuit representations and their predicted energies."""
        all_sequences = torch.zeros((n_sequences, 1, 2), dtype=torch.long, device=device)
        total_logits = torch.zeros(size=(n_sequences, 1), device=device)
        
        for _ in range(max_new_tokens):
            context = self.encode_sequence_context(all_sequences) # (batch_size, num_nodes, hidden_dim)
            new_tokens = []
            gate_logits, (node_logits, edge_logits) = self(self.data, context)

            gate_logits[:, 0] = float("inf")
            gate_probs = F.softmax(-gate_logits / temperature, dim=-1) # (batch_size, num_gates + 1)
            gate_type = torch.multinomial(gate_probs, 1)

            for i in range(n_sequences):
                if gate_type[i].item() <= self.num_single_gates:
                    node_probs = F.softmax(-node_logits[i] / temperature, dim=-1) # (batch_size, num_nodes)
                    node_idx = torch.multinomial(node_probs, 1).item()
                    new_token = torch.tensor([[gate_type[i], node_idx]], device=device)

                    total_logits[i] += gate_logits[i, gate_type[i]] + node_logits[i, node_idx]
                else:
                    edge_probs = F.softmax(-edge_logits[i] / temperature, dim=-1) # (batch_size, num_edges)
                    edge_idx = torch.multinomial(edge_probs, 1).item()
                    new_token = torch.tensor([[gate_type[i], edge_idx]], device=device)

                    total_logits[i] += gate_logits[i, gate_type[i]] + edge_logits[i, edge_idx]
                
                new_tokens.append(new_token)
            
            all_sequences = torch.cat([all_sequences, torch.stack(new_tokens)], dim=1)

        return all_sequences, total_logits

    @torch.no_grad()
    def generate_random_circuits(self, n_sequences: int, seq_len: int, device: str = "cuda") -> torch.Tensor:
        """Generate random circuit token sequences with balanced operator distribution."""
        all_sequences = []
        
        for _ in range(n_sequences):
            sequence = [(0, 0)]
            
            for _ in range(seq_len):
                op_type = random.choice(list(self.operator_groups.keys()))
                op_idx = random.choice(self.operator_groups[op_type])
                placement_idx = random.randrange(self.num_nodes if self.operators[op_idx].type == Operator.Type.SINGLE else self.num_edges)
                sequence.append((int(op_idx + 1), placement_idx))
            
            all_sequences.append(sequence)
        
        return torch.tensor(all_sequences, device=device, dtype=torch.long)

    def calculate_loss(self, tokens: torch.Tensor, energies: torch.Tensor) -> torch.Tensor:
        batch_size = tokens.size(0)
        seq_len = tokens.size(1)
        
        current_sequences = torch.zeros((batch_size, 1, 2), dtype=tokens.dtype, device=tokens.device)
        
        gate_logits_list = []
        placement_logits_list = []

        for t in range(0, seq_len - 1):
            context = self.encode_sequence_context(current_sequences)
            gate_logits, (node_logits, edge_logits) = self(self.data, context)

            next_gate_types = tokens[:, t + 1, 0]  # (batch_size)
            next_placement_idxs = tokens[:, t + 1, 1]  # (batch_size)
            
            gate_type_mask = torch.nn.functional.one_hot(
                next_gate_types, num_classes=self.num_gates + 1
            )  # (batch_size, num_gates + 1)
            gate_type_logits = (gate_logits * gate_type_mask).sum(dim=1)  # (batch_size)

            # Create placement masks
            total_positions = self.num_nodes + self.num_edges
            is_single = next_gate_types <= self.num_single_gates
            
            # Handle single and two-qubit gates separately
            placement_mask = torch.zeros((batch_size, total_positions), device=tokens.device)
            placement_mask[is_single, next_placement_idxs[is_single]] = 1
            placement_mask[~is_single, next_placement_idxs[~is_single] + self.num_nodes] = 1
            
            all_placement_logits = torch.cat([
                node_logits,
                edge_logits
            ], dim=1)  # (batch_size, num_nodes + num_edges)
            placement_logits = (all_placement_logits * placement_mask).sum(dim=1)  # (batch_size)
            
            gate_logits_list.append(gate_type_logits)
            placement_logits_list.append(placement_logits)
            
            current_sequences = torch.cat([
                current_sequences,
                tokens[:, t + 1].unsqueeze(1)
            ], dim=1)
            
        all_gate_logits = torch.stack(gate_logits_list, dim=1)  # (batch_size, seq_len)
        all_placement_logits = torch.stack(placement_logits_list, dim=1)  # (batch_size, seq_len)
        
        total_logits = all_gate_logits + all_placement_logits # (batch_size, seq_len)
        cumsum_logits = torch.cumsum(total_logits, dim=1) # (batch_size, seq_len)

        loss = torch.mean(torch.square(cumsum_logits - energies))
        return loss

    @torch.no_grad()
    def convert_to_quantum_circuit(self, token_sequences: torch.Tensor) -> List[qml.operation.Operator]:
        """Convert a token sequence to a list of PennyLane operators."""
        circuits = []
        for token_sequence in token_sequences:
            operators = []
            for token in token_sequence.tolist():
                gate_type, placement_idx = token
                if gate_type > 0:  # Skip padding token
                    gate_idx = gate_type - 1  # -1 because 0 is padding
                    if gate_idx < self.num_single_gates:  # Single-qubit gate
                        op = self.single_gates[gate_idx]
                        operators.append(op.instantiate([placement_idx]))
                    else:  # Two-qubit gate
                        gate_idx = gate_idx - self.num_single_gates
                        op = self.two_gates[gate_idx]
                        u = self.data.edge_index[0, placement_idx].item()
                        v = self.data.edge_index[1, placement_idx].item()
                        operators.append(op.instantiate([u, v]))
            circuits.append(operators)
        return circuits 
    

    @torch.no_grad()
    def generate_random_circuits(self, n_sequences: int, seq_len: int, device: str = "cuda") -> torch.Tensor:
        all_sequences = []
        
        for _ in range(n_sequences):
            sequence = [(0, 0)]
            
            for _ in range(seq_len):
                op_type = random.choice(list(self.operator_groups.keys()))
                op_idx = random.choice(self.operator_groups[op_type])
                placement_idx = np.random.randint(self.num_nodes if self.operators[op_idx].type == Operator.Type.SINGLE else self.num_edges)
                sequence.append((op_idx + 1, placement_idx))
            
            all_sequences.append(sequence)
        
        return torch.tensor(all_sequences, device=device, dtype=torch.long)


    @torch.no_grad()
    def convert_to_quantum_circuit(self, token_sequences: torch.Tensor) -> List[qml.operation.Operator]:
        """Convert a token sequence to a list of PennyLane operators."""
        circuits = []
        for token_sequence in token_sequences:
            operators = []
            for token in token_sequence.tolist():
                gate_type, placement_idx = token
                if gate_type > 0:  # Skip padding token
                    gate_idx = gate_type - 1  # -1 because 0 is padding
                    op = self.operators[gate_idx]

                    if op.type == Operator.Type.SINGLE:
                        operators.append(op.instantiate([placement_idx]))
                    else:
                        u = self.data.edge_index[0, placement_idx].item()
                        v = self.data.edge_index[1, placement_idx].item()
                        operators.append(op.instantiate([u, v]))
            circuits.append(operators)
        return circuits 
  
  
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer