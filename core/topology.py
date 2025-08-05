import networkx as nx
import pennylane as qml

class Qubit:
    def __init__(self, id):
        self.id = id
        self.connected_qubits = []

    def connect(self, other_qubit):
        if other_qubit not in self.connected_qubits:
            self.connected_qubits.append(other_qubit)
            other_qubit.connect(self)

class Operator:
    class Type:
        SINGLE = 1
        DOUBLE = 2
        TRIPLE = 3
        QUADRUPLE = 4

    def __init__(self, ctor, type: Type, symmetric: bool = True, **kwargs):
        self.ctor = ctor
        self.type = type
        self.kwargs = kwargs
        self.symmetric = symmetric

    def get_connectivity_requirements(self):
        if self.type == self.Type.SINGLE:
            return []
        elif self.type == self.Type.DOUBLE:
            return [(0, 1)]
        elif self.type == self.Type.TRIPLE:
            return [(0, 1), (1, 2), (0, 2)]
        elif self.type == self.Type.QUADRUPLE:
            return [(i, j) for i in range(4) for j in range(i+1, 4)]
        return []
    
    def check_connectivity(self, qubits):
        """
        Default implementation of connectivity check (checks if the qubits are fully connected).
        """

        if self.type == Operator.Type.SINGLE:
            return True  # Single qubit operations always satisfy connectivity
        
        # Create a temporary subgraph representing just these qubits
        subgraph = nx.Graph()
        qubit_indices = {qubit.id: i for i, qubit in enumerate(qubits)}
        
        # Add all nodes
        for i, qubit in enumerate(qubits):
            subgraph.add_node(i)
        
        # Add edges for connected qubits
        for i, qubit in enumerate(qubits):
            for connected in qubit.connected_qubits:
                if connected.id in qubit_indices:
                    j = qubit_indices[connected.id]
                    subgraph.add_edge(i, j)
        
        return is_clique(subgraph)

    def instantiate(self, qubits: list[int]):
        return self.ctor(wires=qubits, **self.kwargs)


class Topology:
    def __init__(self, nr_qubits):
        if nr_qubits:
            self.qubits = {i: Qubit(i) for i in range(nr_qubits)}

    def create_graph(self):
        self.graph = nx.Graph()
        for qubit_id, qubit in self.qubits.items():
            self.graph.add_node(qubit_id)
            for connected_qubit in qubit.connected_qubits:
                self.graph.add_edge(qubit_id, connected_qubit.id)

        return self.graph

    def add_qubit(self, qubit_id):
        if qubit_id not in self.qubits:
            self.qubits[qubit_id] = Qubit(qubit_id)

    def connect_qubits(self, qubit_id1, qubit_id2):
        if qubit_id1 in self.qubits and qubit_id2 in self.qubits:
            self.qubits[qubit_id1].connect(self.qubits[qubit_id2])

    def get_connections(self):
        connections = {}
        for qubit_id, qubit in self.qubits.items():
            connections[qubit_id] = [q.id for q in qubit.connected_qubits]

    def get_valid_placements(self, operator: Operator):
        requirements = operator.get_connectivity_requirements()
        valid_placements = set()

        # Single-qubit operators can be applied to any qubit
        if operator.type == Operator.Type.SINGLE:
            for qubit_id in self.qubits:
                valid_placements.add((qubit_id,))
        
        else:
            requirements = operator.get_connectivity_requirements()

            template = nx.Graph()
            
            for i in range(operator.type):
                template.add_node(i)

            for i, j in requirements:
                template.add_edge(i, j)

            for mapping in self.find_compatible_subgraphs(template, operator.type):
                assert len(mapping) == operator.type

                qubits = [mapping[i] for i in range(operator.type)]
                
                # Sort the qubit IDs to ensure equivalent configurations map to the same tuple
                # ASSUMPTION: The order of qubits does not matter to the operator
                if operator.symmetric:
                    config = tuple(sorted(qubits))
                else:
                    config = tuple(qubits)

                if config not in valid_placements:
                    valid_placements.add(config)
            
        return list(valid_placements)
    
    def find_compatible_subgraphs(self, template_graph, size):
        G = self.create_graph()
        mappings = []
        
        # Create a custom node match function that always returns True
        # since any device node can match any template node
        def node_match(n1, n2):
            return True
        
        # Create a custom edge match function that allows additional edges in device_graph
        def edge_match(e1, e2):
            return True

        matcher = nx.algorithms.isomorphism.GraphMatcher(
            G, template_graph,
            node_match=node_match,
            edge_match=edge_match
        )
        
        # Find all possible mappings
        for mapping in matcher.subgraph_monomorphisms_iter():
            # Convert to the format we need (template node -> device node)
            inverted_mapping = {v: k for k, v in mapping.items()}
            if len(inverted_mapping) == size:
                mappings.append(inverted_mapping)
            else:
                assert False

        return mappings

def create_line_topology(nr_qubits: int) -> Topology:
    topology = Topology(nr_qubits)

    for i in range(1, nr_qubits - 1):
        topology.connect_qubits(i - 1, i)
        topology.connect_qubits(i, i + 1)

    return topology


def create_full_topology(nr_qubits: int) -> Topology:
    topology = Topology(nr_qubits)

    for i in range(nr_qubits):
        for j in range(i + 1, nr_qubits):
            topology.connect_qubits(i, j)

    return topology


def create_grid_topology(nr_rows: int, nr_columns: int) -> Topology:
    topology = Topology(nr_rows * nr_columns)

    for i in range(nr_rows):
        for j in range(nr_columns):
            if i > 0:
                topology.connect_qubits(i * nr_columns + j, (i - 1) * nr_columns + j)
            if j > 0:
                topology.connect_qubits(i * nr_columns + j, i * nr_columns + j - 1)
            if i < nr_rows - 1:
                topology.connect_qubits(i * nr_columns + j, (i + 1) * nr_columns + j)
            if j < nr_columns - 1:
                topology.connect_qubits(i * nr_columns + j, i * nr_columns + j + 1)

    return topology

def is_clique(G):
    """Check if the graph G is a clique (fully connected)."""
    n = G.number_of_nodes()
    if n <= 1:
        return True
    return G.number_of_edges() == (n * (n - 1)) // 2


class CompositeGate(qml.operation.Operation):
    def __init__(self, wires, gate_specs, kwargs=None):
        self.gate_specs = gate_specs
        self.kwargs = kwargs or {}
        # Extract parameter values for the parent class
        params = list(self.kwargs.values())
        super().__init__(*params, wires=wires)

    @property
    def num_wires(self):
        return len(self.wires)

    @property
    def num_params(self):
        return len(self.kwargs)

    @property
    def par_domain(self):
        return "R"

    def decomposition(self):
        operations = []
        for gate, wire_mapping, param_mapping in self.gate_specs:
            gate_wires = [self.wires[idx] for idx in wire_mapping]
            
            # Map parameters with support for expressions
            gate_params = {}
            for gate_param, expr in param_mapping.items():
                if isinstance(expr, str):
                    if expr.startswith('-'):
                        base_param = expr[1:].split('/')[0]
                        divisor = float(expr.split('/')[1]) if '/' in expr else 1
                        gate_params[gate_param] = -self.kwargs[base_param] / divisor
                    else:
                        base_param = expr.split('/')[0]
                        divisor = float(expr.split('/')[1]) if '/' in expr else 1
                        gate_params[gate_param] = self.kwargs[base_param] / divisor
                else:
                    gate_params[gate_param] = expr
            
            operations.append(gate(wires=gate_wires, **gate_params))
        return operations
        
class CompositeOperator(Operator):
    def __init__(self, gate_specs, type, symmetric, **kwargs):
        self.gate_specs = gate_specs
        self.type = type
        self.symmetric = symmetric
        self.kwargs = kwargs

    def get_connectivity_requirements(self):
        """
        Return the minimal set of connectivity requirements based on gate operations.
        """
        requirements = set()
        
        # Add edges based on multi-qubit gates
        for _, wire_mapping, _ in self.gate_specs:
            if isinstance(wire_mapping, (list, tuple)) and len(wire_mapping) > 1:
                for i in range(len(wire_mapping)):
                    for j in range(i+1, len(wire_mapping)):
                        # Sort the qubits to ensure the same edge is not added twice
                        # ASSUMPTION: qubit entanglement is symmetric
                        requirements.add(tuple(sorted([wire_mapping[i], wire_mapping[j]])))

        return list(requirements)

    def instantiate(self, qubits: list[int]):
        return CompositeGate(
            wires=qubits,
            gate_specs=self.gate_specs,
            kwargs=self.kwargs
        )
    
class QuantumDevice:
    def __init__(self, name: str, topology: Topology, operators: list[Operator]):
        self.name = name
        self.topology = topology
        self.topology.create_graph()
        self.operators = operators

    def get_qubit_count(self):
        return len(self.topology.qubits)
    
    def get_operators(self):
        gate_type_discriminator = 0
        op_pool = []

        for operator in self.operators:
            gate_type_discriminator += 1

            if isinstance(operator, ParameterGroup):
                target_operators = operator.operators
            else:
                target_operators = [operator]

            for target_operator in target_operators:
                target_operator.gate_type_discriminator = gate_type_discriminator
                op_pool.append(target_operator)

        return op_pool

    def get_concretized_operators(self):
        op_pool = []

        gate_type_discriminator = 0

        for operator in self.operators:
            gate_type_discriminator += 1

            if isinstance(operator, ParameterGroup):
                target_operators = operator.operators
            else:
                target_operators = [operator]

            for target_operator in target_operators:
                valid_placements = self.topology.get_valid_placements(target_operator)
                for placement in valid_placements:
                    instantiated_operator = target_operator.instantiate(placement)
                    instantiated_operator.gate_type_discriminator = gate_type_discriminator
                    op_pool.append(instantiated_operator)
        
        return op_pool

    def to_dict(self):
        return {
            "name": self.name,
            "qubits": len(self.topology.qubits),
            "operators": [f"{op.__class__.__name__}({', '.join([f'{k}={v}' for k, v in op.kwargs.items()])})" for op in self.get_operators()]
        }

class ParameterGroup:
    def __init__(self, operators: list[Operator]):
        self.operators = operators