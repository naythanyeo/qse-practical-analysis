"""Generate exact and finite-shot QSE matrices with CNOT depolarising noise."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from qibo import Circuit, gates
from qibo.noise import DepolarizingError, NoiseModel
from qibochem.measurement.protocol import HardwareExactProtocol, HardwareShotsProtocol
from qibochem.measurement.rotation import build_expectations_cache
from qibochem.selected_ci.qse import QSE_Computable

from script_utils import (
    DATA_DIR, FERM_QUBIT_MAP, MAP_THRESHOLD, MOLECULE_NAMES, QSE_EXPANSIONS,
    SHOTS_CACHE_DIR, get_vqe_circuit, load_qibo_mol, save_npz,
)

ACTIVE_SPACE = "6e6o"
BASIS = "sto-3g"
ANSATZ = "UCCSD"
GATE_INFIDELITY_LADDER = ("1e-8", "1e-6", "1e-4", "1e-2")
SHOT_LADDER = (100_000, 1_000_000, 10_000_000, 100_000_000)
N_REPEATS = 10
MAX_WORKERS = 1
OUTPUT_DIR = DATA_DIR / "raw_matrices" / "hardware_hamiltonian"
EXPECTATIONS_DIR = DATA_DIR / "cache" / "hardware_expectations"


def load_or_build_expectation_tensor(cache_path, circuit, noise_model):
    """
    Check the cache path to see if it exist 
    If not build the expectations cache and store it in the cache 
    """
    if cache_path.exists():
        print(f"Pauli tensor cache found")
        return np.load(cache_path, mmap_mode="r", allow_pickle=False)

    print(f"Preparing noisy density matrix for {cache_path}", flush=True)
    rho = noise_model.apply(circuit)().state()
    tensor = build_expectations_cache(rho, progress=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, tensor, allow_pickle=False)
    return tensor


def run_molecule_expansion(molecule_name, expansion, excitation_generator, spin_projection):
    pending = []
    for infidelity_label in GATE_INFIDELITY_LADDER:
        exact_path = OUTPUT_DIR / "sv" / BASIS / ACTIVE_SPACE / expansion / infidelity_label / f"{molecule_name}.npz"
        shots_path = OUTPUT_DIR / "shots" / BASIS / ACTIVE_SPACE / expansion / infidelity_label / f"{molecule_name}.npz"
        if not exact_path.exists() or not shots_path.exists():
            pending.append((infidelity_label, exact_path, shots_path))
    if not pending:
        print(f"{molecule_name} {expansion}: complete, skipping")
        return

    molecule = load_qibo_mol(molecule_name, ACTIVE_SPACE, BASIS)
    # Get a reference VQE circuit first
    reference = get_vqe_circuit(molecule, molecule_name, ACTIVE_SPACE, ANSATZ, BASIS)
    # Re build noisy circiut form the reference with density matrix
    circuit = Circuit(reference.nqubits, density_matrix=True)
    circuit.add(reference.queue)
    tensor_dir = EXPECTATIONS_DIR / BASIS / ACTIVE_SPACE / ANSATZ / molecule_name / "cnot_depolarising"
    observable_cache_dir = SHOTS_CACHE_DIR / BASIS / ACTIVE_SPACE / expansion / molecule_name
    qse = QSE_Computable(
        molecule=molecule, 
        excitation_generator=excitation_generator, 
        spin_projection=spin_projection,
        ferm_qubit_map=FERM_QUBIT_MAP, 
        map_threshold=MAP_THRESHOLD,
        h_cache_path=str(observable_cache_dir / "H.pkl"),
        s_cache_path=str(observable_cache_dir / "S.pkl"),
    )

    for infidelity_label, exact_path, shots_path in pending:
        print(f"{molecule_name} {expansion}: average CNOT infidelity {infidelity_label}", flush=True)
        infidelity = float(infidelity_label)
        noise_model = NoiseModel()
        # Two-qubit depolarisation has average gate infidelity 3 * lambda / 4.
        lam = 4 * infidelity / 3
        noise_model.add(DepolarizingError(lam), gates.CNOT)
        tensor_path = tensor_dir / infidelity_label / "expectations.npy"
        # Build the cache / load it first before the runs
        # SV and shots hardware mode can use the tensor
        tensor = load_or_build_expectation_tensor(tensor_path, circuit, noise_model)
        metadata = dict(molecule=molecule_name, basis=BASIS, active_space=ACTIVE_SPACE, ansatz=ANSATZ,
                        expansion=expansion, average_gate_infidelity=infidelity,
                        depolarising_lambda=lam, target_gate="CNOT")
        # Run the statevector noisy hardware simulations
        if not exact_path.exists():
            H, S = qse.run_qse(circuit, HardwareExactProtocol(noise_model, expectation_tensor=tensor))
            save_npz(exact_path, **metadata, H=H, S=S)

        # Run the shots + noisy harware simulations
        if not shots_path.exists():
            protocol = HardwareShotsProtocol(noise_model, sample_sizes=SHOT_LADDER,
                                             n_repeats=N_REPEATS, expectation_tensor=tensor)
            H_results, S_results = qse.run_qse(circuit, protocol)
            H_data = {f"H_{key}": matrix for key, matrix in H_results.items()}
            S_data = {f"S_{key}": matrix for key, matrix in S_results.items()}
            save_npz(shots_path, **metadata, n_shots=SHOT_LADDER, n_repeats=N_REPEATS,
                     num_commuting_groups=len(protocol.groups), **H_data, **S_data)
            del protocol, H_results, S_results, H_data, S_data


def main():
    for expansion, (generator, projection) in QSE_EXPANSIONS.items():
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(run_molecule_expansion, name, expansion, generator, projection)
                       for name in MOLECULE_NAMES]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
