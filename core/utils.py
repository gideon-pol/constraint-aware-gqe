import pennylane as qml

from core.topology import *

def circuit_respects_topology(circuit: list[qml.operation.Operator], topology: Topology):
    graph = topology.create_graph()

    for op in decompose_sequence(circuit):
        wires = op.wires
        if len(wires) == 1:
            if wires[0] not in graph.nodes:
                return False
        else:
            if wires[0] not in graph.nodes or wires[1] not in graph.nodes or not graph.has_edge(wires[0], wires[1]):
                return False
    return True
    
def decompose_sequence(circuit: list[qml.operation.Operator]):
    decomposed_circuit = []

    for op in circuit:
        if isinstance(op, CompositeGate):
            op_ = op.decomposition()
            if len(op_) > 0:
                decomposed_circuit = decomposed_circuit + op_
                continue
            
        decomposed_circuit.append(op)

    return decomposed_circuit