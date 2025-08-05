from matplotlib import pyplot as plt
import pennylane as qml
import numpy as np
import networkx as nx

class Problem:
    def __init__(self):
        self.name = None
        self.data = None
        self.hamiltonian = None
        self.init_state = None
        self.op_pool = None
        self.num_qubits = None
        self.expected_ground_state_E = None
        self.seed = 42

    def load(self):
        pass

class MoleculeProblem(Problem):
  def __init__(self, molecules="H2", num_qubits=4, name=None):
      super().__init__()
      self.molecules = molecules
      self.name = name
      self.num_qubits = num_qubits

  def load(self):
    datasets = qml.data.load("qchem", molname=self.molecules,)
    
    op_times = np.sort(np.array([-2**k for k in range(1, 5)] + [2**k for k in range(1, 5)]) / 160)

    molecule_data = dict()
    for dataset in datasets:
        molecule = dataset.molecule
        num_electrons, num_qubits = molecule.n_electrons, 2 * molecule.n_orbitals
        if num_qubits != self.num_qubits:
            continue

        singles, doubles = qml.qchem.excitations(num_electrons, num_qubits)
        double_excs = [qml.DoubleExcitation(time, wires=double) for double in doubles for time in op_times]
        single_excs = [qml.SingleExcitation(time, wires=single) for single in singles for time in op_times]
        identity_ops = [qml.exp(qml.I(range(num_qubits)), 1j*time) for time in op_times] # For Identity
        operator_pool = double_excs + single_excs + identity_ops

        print(operator_pool)
        print(singles)
        print(doubles)

        molecule_data[dataset.molname] = {
            "op_pool": np.array(operator_pool),
            "num_qubits": num_qubits,
            "hf_state": dataset.hf_state,
            "hamiltonian": dataset.hamiltonian,
            "expected_ground_state_E": dataset.fci_energy
        }

        break
    else:
        raise ValueError(f"No dataset found for {self.molecules} with {self.num_qubits} qubits")
    
    self.hamiltonian = molecule_data[self.molecules]["hamiltonian"]
    self.init_state = molecule_data[self.molecules]["hf_state"]
    self.op_pool = molecule_data[self.molecules]["op_pool"]
    self.num_qubits = molecule_data[self.molecules]["num_qubits"]
    self.expected_ground_state_E = molecule_data[self.molecules]["expected_ground_state_E"]
    
class MaxCutProblem(Problem):
    def __init__(self, num_qubits=4, seed=42, name=None):
        super().__init__()
        self.num_qubits = num_qubits
        self.seed = seed
        self.G = None
        self.name = name

    def get_cut_value(self, bitstring):
        """Calculate the actual cut value for a given bitstring"""
        cut_value = 0
        for edge in self.G.edges():
            # If vertices are in different partitions (different bits), add 1 to cut value
            if bitstring[edge[0]] != bitstring[edge[1]]:
                cut_value += 1

class SmallMaxCutProblem(MaxCutProblem):
    def __init__(self):
        super().__init__(num_qubits=4, name="maxcut_4")

    def load(self):
        self.G = nx.cycle_graph(self.num_qubits)
        self.G.add_edge(0, 2)
        
        coeffs = []
        ops = []
        for edge in self.G.edges():
            coeffs.append(1.0)  # Weight of 1 for each edge
            ops.append(qml.PauliZ(edge[0]) @ qml.PauliZ(edge[1]))
        
        self.hamiltonian = qml.Hamiltonian(coeffs, ops)
        
        init_state = np.zeros(self.num_qubits, dtype=int)

        self.init_state = init_state
        self.num_qubits = self.num_qubits
        
        # Calculate expected energies
        num_edges = len(self.G.edges())
        self.expected_ground_state_E = -3

class RandomMaxCutProblem(MaxCutProblem):
    def __init__(self, num_qubits=6, seed=42, name=None):
        super().__init__(num_qubits=num_qubits, seed=seed, name=f"maxcut_{num_qubits}_{seed}")

    def load(self):
        np.random.seed(self.seed)

        # Generate a random graph with 6 nodes and random edges
        self.G = nx.gnp_random_graph(self.num_qubits, p=0.5, seed=self.seed)

        # Draw the graph for visualization
        pos = nx.spring_layout(self.G, seed=self.seed)
        plt.figure(figsize=(8, 6))
        nx.draw(self.G, pos, with_labels=True, 
                node_size=500, font_size=16, font_weight='bold',
                edge_color='black', width=2)
        plt.savefig(f"maxcut_{self.num_qubits}_{self.seed}.png", bbox_inches='tight')
        plt.close()
        
        # Create the MaxCut Hamiltonian with weight 1 for each edge
        coeffs = []
        ops = []
        for edge in self.G.edges():
            coeffs.append(1.0)  # Weight of 1 for each edge
            ops.append(qml.PauliZ(edge[0]) @ qml.PauliZ(edge[1]))
        
        self.hamiltonian = qml.Hamiltonian(coeffs, ops)
        
        # Initialize all qubits to |0⟩ state
        init_state = np.zeros(self.num_qubits, dtype=int)
        self.init_state = init_state
        self.num_qubits = self.num_qubits
        
        # Calculate expected ground state energy
        # For MaxCut, this is -num_edges since each edge contributes -1 when vertices are in different partitions
        num_edges = len(self.G.edges())
        self.expected_ground_state_E = -num_edges