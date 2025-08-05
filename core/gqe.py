import json
import random
import time
import numpy as np
import pennylane as qml
import torch
import os
import tqdm

from core.topology import *
from core.common import *
from core.config import *
from core.problem import *
from core.utils import circuit_respects_topology, decompose_sequence

def gqe_train(problem: Problem, config: TrainingConfig):
    dev = qml.device("default.qubit", wires=config.device.get_qubit_count())

    # np.random.seed()
    # torch.random_seed()

    seed = random.randint(0, 1000000)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"===== GQE TRAINING =====\nUsing seed: {seed}\nUsing device: {config.device.name}\nUsing model: {config.model_type}\nUsing problem: {problem.name}\nUsing config: {config.name}\n")

    folder = f"./{RESULTS_DIR}/{problem.name}/{config.model_type}/{config.name}"
    if not os.path.exists(folder):
        os.makedirs(folder)

    # Store training metadata
    run_info = {
        "seed": seed,
        "problem": problem.name,
        "train_size": config.train_size,
        "seq_len": config.seq_len,
        "timestamp": time.strftime("%Y%m%d-%H%M%S"),
        "config": config.to_dict()
    }

    with open(f"{folder}/run_info.json", "w") as f:
        json.dump(run_info, f, indent=4)

    @qml.qnode(dev)
    def energy_circuit(gqe_ops):
        qml.BasisState(problem.init_state, wires=range(config.device.get_qubit_count()))
        for op in gqe_ops:
            qml.Snapshot(measurement=qml.expval(problem.hamiltonian))
            qml.apply(op)
        return qml.expval(problem.hamiltonian)

    energy_circuit = qml.snapshots(energy_circuit)

    def get_subsequence_energies(op_seq):
        energies = []
        for ops in op_seq:
            es = energy_circuit(ops)
            energies.append([es[k].item() for k in list(range(1, len(ops))) + ["execution_results"]])
        return np.array(energies)

    train_abstract_token_seq = config.generator.generate_random_circuits(config.train_size, config.seq_len)
    train_token_seq = config.generator.convert_to_quantum_circuit(train_abstract_token_seq)
    train_sub_seq_en = get_subsequence_energies(train_token_seq)

    # Sort and print best energies from training sequences
    sorted_energies = np.sort(train_sub_seq_en[:,-1])
    print("\nBest training sequence energies:")
    for i, energy in enumerate(sorted_energies[:100]):
        print(f"{i+1}. {energy:.6f}")

    # Count single and double qubit gates in training sequences
    single_qubit_count = 0
    double_qubit_count = 0
    total_circuits = len(train_token_seq)

    for circuit in train_token_seq:
        decomposed = decompose_sequence(circuit)
        single_qubit_count += sum([1 for op in decomposed if len(op.wires) == 1 and not isinstance(op, qml.Identity)])
        double_qubit_count += sum([1 for op in decomposed if len(op.wires) == 2])

    print(f"\nAverage gate counts per circuit:")
    print(f"Single qubit gates: {single_qubit_count/total_circuits:.2f}")
    print(f"Double qubit gates: {double_qubit_count/total_circuits:.2f}")

    energies = torch.from_numpy(train_sub_seq_en).to("cuda")

    n_batches = 8

    pbar = tqdm.tqdm(total=10000, desc="Training Progress")
    pbar.set_postfix({"loss": 0.0, "mae": 0.0, "ave E": 0.0, "E std": 0.0, "ave depth": 0.0})
    pbar.update(len(config.losses))

    mae = 0
    ave_E = 0
    E_std = 0
    ave_depth = 0

    while len(config.losses) < 10000:
        i = len(config.losses)
        pbar.update(1)
        
        temperature = 0.5*(1.0/(1.0+0.001*i))

        if config.sampling_size > 0:
            config.generator.eval()
            sampled_tokens, _ = config.generator.generate(
                n_sequences=config.sampling_size,
                max_new_tokens=config.seq_len,
                temperature=temperature,  # Higher temperature for diversity
                device="cuda"
            )

            sampled_op_seq = config.generator.convert_to_quantum_circuit(sampled_tokens)
            sampled_energies = get_subsequence_energies(sampled_op_seq)
            sampled_energies = torch.from_numpy(sampled_energies).to("cuda")

            combined_tokens = torch.cat([train_abstract_token_seq, sampled_tokens], dim=0)
            combined_energies = torch.cat([energies, sampled_energies], dim=0)
        else:
            combined_tokens = train_abstract_token_seq
            combined_energies = energies

        config.generator.train()

        train_inds = np.random.permutation(combined_tokens.shape[0])

        token_batches = torch.tensor_split(combined_tokens[train_inds], n_batches)
        energy_batches = torch.tensor_split(combined_energies[train_inds], n_batches)

        # SGD on random minibatches
        loss_record = 0
        for token_batch, energy_batch in zip(token_batches, energy_batches):
            config.opt.zero_grad()
            total_loss = config.generator.calculate_loss(token_batch, energy_batch)
            total_loss.backward()
            config.opt.step()
            loss_record += total_loss.item() / n_batches

        config.losses.append(loss_record)
        pbar.set_postfix({
            "loss": f"{config.losses[-1]:.4f}",
            "mae": f"{mae:.4f}",
            "ave E": f"{ave_E:.4f}",
            "E std": f"{E_std:.4f}",
            "ave depth": f"{ave_depth:.4f}"
        })

        if (i + 1) % 100 == 0:
            n_sequences = 100

            # Generate and measure new circuits
            config.generator.eval()
            gen_token_seq, pred_Es = config.generator.generate(
                n_sequences=n_sequences,
                max_new_tokens=config.seq_len,
                temperature=config.eval_temperature,
                device="cuda"
            )
            pred_Es = pred_Es.cpu().detach().numpy()

            gen_op_seq = config.generator.convert_to_quantum_circuit(gen_token_seq)
            true_Es = get_subsequence_energies(gen_op_seq)[:, -1].reshape(-1, 1)

            depths = [
                sum(1 for op in ops if not isinstance(op, qml.Identity)) for ops in decompose_sequence(gen_op_seq)
            ]

            mae = np.mean(np.abs(pred_Es - true_Es))
            ave_E = np.mean(true_Es)
            E_std = np.std(true_Es)
            ave_depth = np.mean(depths)

            config.predicted_energies.append(pred_Es)
            config.true_energies.append(true_Es)
            config.circuit_depths.append(depths)

            print(f"Iteration: {i+1}, Loss: {config.losses[-1]}, MAE: {mae}, Ave E: {ave_E}, E std: {np.std(true_Es)}, Ave Depth: {np.mean(depths)}")
        
            np.save(f"{folder}/losses.npy", np.array(config.losses))
            np.save(f"{folder}/predicted_energies.npy", np.array(config.predicted_energies))
            np.save(f"{folder}/true_energies.npy", np.array(config.true_energies))
            np.save(f"{folder}/circuit_depths.npy", np.array(config.circuit_depths))
            
            torch.save(config.generator, f"{folder}/model.pt")
            torch.save(config.opt, f"{folder}/opt.pt")


def gqe_extract(problem: Problem, config: TrainingConfig):
    dev = qml.device("default.qubit", wires=config.device.get_qubit_count())

    folder = f"./{RESULTS_DIR}/{problem.name}/{config.model_type}/{config.name}"

    @qml.qnode(dev)
    def energy_circuit(gqe_ops):
        qml.BasisState(problem.init_state, wires=range(config.device.get_qubit_count()))
        for op in gqe_ops:
            qml.Snapshot(measurement=qml.expval(problem.hamiltonian))
            qml.apply(op)
        return qml.expval(problem.hamiltonian)

    energy_circuit = qml.snapshots(energy_circuit)

    def get_subsequence_energies(op_seq):
        energies = []
        for ops in op_seq:
            es = energy_circuit(ops)
            energies.append(
                [es[k].item() for k in list(range(1, len(ops))) + ["execution_results"]]
            )
        return np.array(energies)
    
    config.generator.eval()
    gen_token_seq, pred_Es = config.generator.generate(
        n_sequences=100,
        max_new_tokens=config.seq_len,
        temperature=config.eval_temperature,
        device="cuda"
    )
    pred_Es = pred_Es.cpu().numpy()

    token_seq = config.generator.convert_to_quantum_circuit(gen_token_seq)
    
    for circuit in token_seq:
        if not circuit_respects_topology(circuit, config.device.topology):
            print("Circuit does not respect topology")
            print(circuit)

    true_Es = get_subsequence_energies(token_seq)[:, -1].reshape(-1, 1)

    depth = np.mean([sum([1 for op in ops if not isinstance(op, qml.Identity)]) for ops in decompose_sequence(token_seq)])

    mae = np.mean(np.abs(pred_Es - true_Es))
    ave_E = np.mean(true_Es)

    print(f"MAE: {mae}, Ave E: {ave_E}, E std: {np.std(true_Es)}, Ave Depth: {depth}")
    # print(gen_op_seq)
    # print(true_Es)
    min_pred_energy_idx = np.argmin(pred_Es)
    min_true_energy_idx = np.argmin(true_Es)

    min_pred_energy_circuit = token_seq[min_pred_energy_idx]
    min_true_energy_circuit = token_seq[min_true_energy_idx]

    print("Circuit with lowest predicted energy:")
    @qml.qnode(dev)
    def draw_circuit(circuit):
        qml.BasisState(problem.init_state, wires=range(config.device.get_qubit_count()))
        for op in circuit:
            qml.apply(op)
        return qml.expval(problem.hamiltonian)


    # Draw the minimal energy circuit using matplotlib
    print("Circuit diagram:")
    print(qml.draw(draw_circuit)(min_true_energy_circuit))
    print(f"Energy: {draw_circuit(min_true_energy_circuit)}")
    print(qml.draw(draw_circuit)(min_pred_energy_circuit))
    print(f"Energy: {draw_circuit(min_pred_energy_circuit)} and predicted energy: {pred_Es[min_pred_energy_idx]}")

    # Find 10 circuits with predicted energies closest to problem.expected_ground_state_E
    sorted_indices = np.argsort(np.abs(pred_Es - problem.expected_ground_state_E).flatten())
    top_10_indices = sorted_indices[:20]

    print("\nTop 10 circuits with predicted energies closest to ground state:")
    print(f"Expected ground state energy: {problem.expected_ground_state_E}")
    print("\nSorted by gate count (excluding identities):")

    circuits_with_info = []
    for idx in top_10_indices:
        circuit = token_seq[idx]
        # Count non-identity gates
        gate_count = sum([1 for op in decompose_sequence(circuit) if not isinstance(op, qml.Identity)])
        true_energy = draw_circuit(circuit)
        pred_energy = pred_Es[idx][0]
        circuits_with_info.append((circuit, gate_count, true_energy, pred_energy))

    # Sort by gate count
    circuits_with_info.sort(key=lambda x: x[1])

    for i, (circuit, gate_count, true_energy, pred_energy) in enumerate(circuits_with_info, 1):
        print(f"\nCircuit {i}:")
        print(f"Gate count (excluding identities): {gate_count}")
        print(f"True energy: {true_energy:.6f}")
        print(f"Predicted energy: {pred_energy:.6f}")
        print("Circuit diagram:")
        print(qml.draw(draw_circuit)(circuit))

        # Save circuit diagram to PNG
        fig, ax = qml.draw_mpl(draw_circuit, decimals=2)(circuit)
        
        # Add energy information to the plot
        ax.text(0.02, 0, f'Expected Energy: {problem.expected_ground_state_E:.6f}', 
                transform=ax.transAxes, fontsize=8)
        ax.text(0.02, -0.025, f'True Energy: {true_energy:.6f}',
                transform=ax.transAxes, fontsize=8)
        ax.text(0.02, -0.05, f'Predicted Energy: {pred_energy:.6f}',
                transform=ax.transAxes, fontsize=8)
        

        # Count single and double qubit gates
        single_qubit_count = sum([1 for op in decompose_sequence(circuit) if len(op.wires) == 1 and not isinstance(op, qml.Identity)])
        double_qubit_count = sum([1 for op in decompose_sequence(circuit) if len(op.wires) == 2])
        
        # Add gate count information to the plot
        ax.text(0.02, -0.075, f'Single-qubit gates: {single_qubit_count}',
                transform=ax.transAxes, fontsize=8)
        ax.text(0.02, -0.1, f'Two-qubit gates: {double_qubit_count}',
                transform=ax.transAxes, fontsize=8)
        
        fig.savefig(f"{folder}/circuit_{i}.png", 
                   bbox_inches='tight', dpi=300)
        plt.close(fig)

        @qml.qnode(dev)
        def get_state(circuit):
            qml.BasisState(problem.init_state, wires=range(config.device.get_qubit_count()))
            for op in circuit:
                qml.apply(op)
            return qml.probs()
        
        probs = get_state(circuit)
        most_probable_state = np.argmax(probs)
        bitstring = format(most_probable_state, f'0{config.device.get_qubit_count()}b')
        print(f"\nCircuit {i} most probable bitstring: {bitstring}")

    print("Circuit with actual lowest energy:")
    print(min_true_energy_circuit)
    print("Actual energy:", true_Es[min_true_energy_idx])
    print("Actual energy:", energy_circuit(min_true_energy_circuit))
