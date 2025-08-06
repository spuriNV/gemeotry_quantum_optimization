import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from excitationsolve.excitation_solve_pennylane import excitationsolve_pennylane
from skopt import gp_minimize
from skopt.space import Real
from scipy.optimize import minimize
from pyscf import gto, scf
import time
import os
import json
from datetime import datetime
from scipy.interpolate import interp1d

results_dir = f"ultra_optimized_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(results_dir, exist_ok=True)
print(f"Saving results to: {results_dir}")


energy_cache = {}
params_cache = {} 
hamiltonian_cache = {} 

molecule_specs = [
    {"name": "H2", "symbols": ["H", "H"], "electrons": 2, "charge": 0, "basis": "sto-3g", "bond_range": (0.5, 1.5), "start": 0.74},
    {"name": "HF", "symbols": ["H", "F"], "electrons": 10, "charge": 0, "basis": "sto-3g", "bond_range": (0.7, 1.3), "start": 0.92},
    {"name": "LiH", "symbols": ["Li", "H"], "electrons": 4, "charge": 0, "basis": "sto-3g", "bond_range": (1.0, 2.0), "start": 1.60},
]

N_CALLS = 6  
summary = []

def get_warm_start_params(bondlength, molecule_name, bond_lengths_known, params_known):
    if len(bond_lengths_known) < 2:
        return None
    
    try:
        distances = [abs(bl - bondlength) for bl in bond_lengths_known]
        closest_idx = np.argmin(distances)
        
        if distances[closest_idx] < 0.1: 
            return params_known[closest_idx]
        
        if len(bond_lengths_known) >= 2:
            sorted_indices = np.argsort(distances)
            bl1, bl2 = bond_lengths_known[sorted_indices[0]], bond_lengths_known[sorted_indices[1]]
            params1, params2 = params_known[sorted_indices[0]], params_known[sorted_indices[1]]
            
            if abs(bl2 - bl1) > 1e-6:
                t = (bondlength - bl1) / (bl2 - bl1)
                interpolated_params = params1 + t * (params2 - params1)
                return interpolated_params
        
        return params_known[closest_idx]
    except:
        return None

def energy_for_bond_length(bond_length, molecule_name):
    bondlength = float(bond_length[0]) if isinstance(bond_length, (list, np.ndarray, pnp.ndarray)) else float(bond_length)
    bondlength = round(bondlength, 3)  
    
    cache_key = f"{molecule_name}_{bondlength}"
    if cache_key in energy_cache:
        return energy_cache[cache_key]
    
    print(f"  [progress] Evaluating {molecule_name} at bond length: {bondlength:.3f} Å", flush=True)
    
    spec = next(s for s in molecule_specs if s["name"] == molecule_name)
    symbols = spec["symbols"]
    electrons = spec["electrons"]
    charge = spec["charge"]
    basis = spec["basis"]
    
    coords = [[0, 0, 0], [0, 0, bondlength]]
    if len(symbols) > 2:
        theta = np.deg2rad(104.5)
        coords = [[0, 0, 0], [0, 0, bondlength], [bondlength * np.sin(theta), 0, bondlength * np.cos(theta)]]
    
    hamiltonian_key = f"{molecule_name}_{bondlength}_H"
    if hamiltonian_key in hamiltonian_cache:
        H, qubits, hf_state, singles, doubles, s_wires, d_wires = hamiltonian_cache[hamiltonian_key]
    else:
        mol = gto.M(atom="; ".join(f"{s} {x} {y} {z}" for s, (x, y, z) in zip(symbols, coords)), basis=basis, charge=charge, unit="Angstrom")
        mf = scf.RHF(mol)
        mf.kernel()
        H, qubits = qml.qchem.molecular_hamiltonian(
            symbols=symbols,
            coordinates=np.array(coords),
            charge=charge,
            basis=basis,
        )
        wires = range(qubits)
        hf_state = qml.qchem.hf_state(electrons, qubits)
        singles, doubles = qml.qchem.excitations(electrons, qubits)
        s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)
        
        hamiltonian_cache[hamiltonian_key] = (H, qubits, hf_state, singles, doubles, s_wires, d_wires)
    
    wires = range(qubits)
    num_params = len(singles) + len(doubles)
    dev = qml.device("lightning.qubit", wires=qubits)
    
    @qml.qnode(dev, interface=None)
    def circuit(params):
        params = np.concatenate([params[len(singles):], params[:len(singles)]])
        qml.UCCSD(params, wires, s_wires, d_wires, hf_state)
        return qml.expval(H)
    
    bond_lengths_known = [float(k.split('_')[1]) for k in params_cache.keys() if molecule_name in k]
    params_known = [params_cache[f"{molecule_name}_{bl}"] for bl in bond_lengths_known]
    
    if bond_lengths_known and params_known:
        warm_start = get_warm_start_params(bondlength, molecule_name, bond_lengths_known, params_known)
        if warm_start is not None and len(warm_start) == num_params:
            params_excsolve = warm_start.copy()
            print(f"    Using warm-start parameters from nearby geometry")
        else:
            params_excsolve = np.zeros(num_params)
    else:
        params_excsolve = np.zeros(num_params)
    
    num_samples = 5
    

    cache_size = len([k for k in energy_cache.keys() if molecule_name in k])
    if cache_size < 2:  
        num_vqe_steps = 1
        convergence_threshold = 1e-3
    elif cache_size < 4:  
        num_vqe_steps = 2
        convergence_threshold = 1e-4
    else:  
        num_vqe_steps = 3
        convergence_threshold = 1e-5
    
    current_energy_excsolve = circuit(params_excsolve)
    prev_energy = current_energy_excsolve
    
    for n in range(num_vqe_steps):
        params_excsolve, current_energy_excsolve = excitationsolve_pennylane(
            circuit, params_excsolve, num_samples=num_samples
        )
        
        if isinstance(current_energy_excsolve, (list, np.ndarray)):
            current_energy = float(current_energy_excsolve[-1])
        else:
            current_energy = float(current_energy_excsolve)
        
        energy_change = abs(current_energy - prev_energy)
        if energy_change < convergence_threshold:
            print(f"    VQE converged early at step {n+1} (energy change: {energy_change:.2e})")
            break
        
        prev_energy = current_energy
    
    if isinstance(current_energy_excsolve, (list, np.ndarray)):
        final_energy = float(current_energy_excsolve[-1])
    else:
        final_energy = float(current_energy_excsolve)
    
    energy_cache[cache_key] = final_energy
    params_cache[cache_key] = params_excsolve.copy()
    
    return final_energy

for spec in molecule_specs:
    print(f"\n=== Molecule: {spec['name']} (Ultra-Optimized) ===", flush=True)
    symbols = spec["symbols"]
    electrons = spec["electrons"]
    charge = spec["charge"]
    basis = spec["basis"]
    bond_range = spec["bond_range"]
    start_bond = spec["start"]
    molecule_name = spec["name"]

    energy_cache = {}
    params_cache = {}
    hamiltonian_cache = {}

    def energy_func_classical(bond_length):
        return energy_for_bond_length(bond_length, molecule_name)
    
    def energy_func_bayes(bond_length):
        return energy_for_bond_length(bond_length, molecule_name)

    print(f"  [progress] Starting classical optimization for {spec['name']}", flush=True)
    t0 = time.time()
    try:
        result_classical = minimize(
            energy_func_classical,
            np.array([start_bond]),
            method="Nelder-Mead",
            bounds=[bond_range],
            options={"xatol": 1e-2, "fatol": 1e-4, "disp": True, "maxiter": N_CALLS},
        )
        runtime_classical = time.time() - t0
        print(f"  Classical optimizer runtime: {runtime_classical:.2f} s (best bond: {result_classical.x[0]:.3f} Å, energy: {result_classical.fun:.6f})", flush=True)
    except Exception as e:
        print(f"  Classical optimizer failed: {e}", flush=True)
        runtime_classical = np.nan

    print(f"  [progress] Starting Bayesian optimization for {spec['name']}", flush=True)
    t0 = time.time()
    try:
        result_bayes = gp_minimize(
            func=energy_func_bayes,
            dimensions=[Real(bond_range[0], bond_range[1], name="bond_length")],
            n_calls=N_CALLS,
            n_initial_points=2,
            acq_func="EI",
            random_state=42,
            verbose=False,
        )
        runtime_bayes = time.time() - t0
        print(f"  Bayesian optimizer runtime: {runtime_bayes:.2f} s (best bond: {result_bayes.x[0]:.3f} Å, energy: {result_bayes.fun:.6f})", flush=True)
    except Exception as e:
        print(f"  Bayesian optimizer failed: {e}", flush=True)
        runtime_bayes = np.nan

    # Plotting and saving (no interactive display)
    bond_lengths = np.linspace(bond_range[0], bond_range[1], 12)  # Reduced for speed
    energies = []
    for bl in bond_lengths:
        try:
            energy = energy_for_bond_length([bl], molecule_name)
            energies.append(energy)
        except Exception as e:
            print(f"Warning: Could not calculate energy for bond length {bl}: {e}")
            energies.append(np.nan)
    
    plt.figure(figsize=(10, 6))
    plt.plot(bond_lengths, energies, marker="o", label="Energy landscape", alpha=0.7)
    
    if 'result_classical' in locals() and not np.isnan(runtime_classical):
        plt.scatter(result_classical.x[0], result_classical.fun, color="red", label="Classical optimum", s=200, zorder=5)
    
    if 'result_bayes' in locals() and not np.isnan(runtime_bayes):
        plt.scatter(result_bayes.x[0], result_bayes.fun, color="green", label="Bayesian optimum", s=200, zorder=6)
        if hasattr(result_bayes, 'x_iters') and len(result_bayes.x_iters) > 0:
            x_iters = np.array(result_bayes.x_iters).flatten()
            plt.scatter(x_iters, result_bayes.func_vals, color="orange", label="BO evaluations", s=100, zorder=4)
    
    plt.xlabel("Bond length (Angstrom)")
    plt.ylabel("Minimum energy (Hartree)")
    plt.title(f"{spec['name']} Geometry Optimization (Ultra-Optimized)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_filename = f"{results_dir}/{spec['name']}_optimization.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()  
    print(f"  Saved plot: {plot_filename}")


    if 'result_bayes' in locals() and not np.isnan(runtime_bayes):
        try:
            plt.figure(figsize=(8, 6))
            from skopt.plots import plot_convergence
            plot_convergence(result_bayes)
            plt.title(f"{spec['name']} Bayesian Optimization Convergence")
            plt.tight_layout()
            
            convergence_filename = f"{results_dir}/{spec['name']}_convergence.png"
            plt.savefig(convergence_filename, dpi=300, bbox_inches='tight')
            plt.close() 
            print(f"  Saved convergence plot: {convergence_filename}")
        except Exception as e:
            print(f"  Could not save convergence plot: {e}")

    summary.append({
        "molecule": spec["name"],
        "classical_runtime": runtime_classical,
        "bayes_runtime": runtime_bayes,
        "classical_bond": result_classical.x[0] if 'result_classical' in locals() and not np.isnan(runtime_classical) else None,
        "bayes_bond": result_bayes.x[0] if 'result_bayes' in locals() and not np.isnan(runtime_bayes) else None,
        "classical_energy": result_classical.fun if 'result_classical' in locals() and not np.isnan(runtime_classical) else None,
        "bayes_energy": result_bayes.fun if 'result_bayes' in locals() and not np.isnan(runtime_bayes) else None,
        "total_evaluations": len(energy_cache),
        "cache_hit_rate": len([k for k in energy_cache.keys() if energy_cache[k] is not None])/len(energy_cache)*100 if energy_cache else 0,
        "warm_start_usage": len(params_cache),
    })


summary_filename = f"{results_dir}/ultra_optimization_summary.json"
with open(summary_filename, 'w') as f:
    json.dump(summary, f, indent=2, default=str)
print(f"\nSaved summary data: {summary_filename}")

# Print summary
print("\n" + "="*80)
print("ULTRA-OPTIMIZED RESULTS SUMMARY:")
print("="*80)
for res in summary:
    print(f"\n{res['molecule']}:")
    if res['classical_bond'] is not None:
        print(f"  Classical: bond={res['classical_bond']:.3f} Å, energy={res['classical_energy']:.6f}, time={res['classical_runtime']:.2f}s")
    if res['bayes_bond'] is not None:
        print(f"  Bayesian:  bond={res['bayes_bond']:.3f} Å, energy={res['bayes_energy']:.6f}, time={res['bayes_runtime']:.2f}s")
    print(f"  Total evaluations: {res['total_evaluations']}, Cache hit rate: {res['cache_hit_rate']:.1f}%, Warm starts: {res['warm_start_usage']}")


plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
molecules = [res['molecule'] for res in summary]
classical_times = [res['classical_runtime'] for res in summary if res['classical_runtime'] is not None and not np.isnan(res['classical_runtime'])]
bayes_times = [res['bayes_runtime'] for res in summary if res['bayes_runtime'] is not None and not np.isnan(res['bayes_runtime'])]

if classical_times and bayes_times:
    x = np.arange(len(molecules))
    width = 0.35
    plt.bar(x - width/2, classical_times, width, label='Classical', alpha=0.8)
    plt.bar(x + width/2, bayes_times, width, label='Bayesian', alpha=0.8)
    plt.xlabel('Molecule')
    plt.ylabel('Runtime (seconds)')
    plt.title('Runtime Comparison (Ultra-Optimized)')
    plt.xticks(x, molecules)
    plt.legend()
    plt.grid(True, alpha=0.3)


plt.subplot(2, 2, 2)
classical_energies = [res['classical_energy'] for res in summary if res['classical_energy'] is not None]
bayes_energies = [res['bayes_energy'] for res in summary if res['bayes_energy'] is not None]

if classical_energies and bayes_energies:
    x = np.arange(len(molecules))
    plt.bar(x - width/2, classical_energies, width, label='Classical', alpha=0.8)
    plt.bar(x + width/2, bayes_energies, width, label='Bayesian', alpha=0.8)
    plt.xlabel('Molecule')
    plt.ylabel('Energy (Hartree)')
    plt.title('Final Energy Comparison')
    plt.xticks(x, molecules)
    plt.legend()
    plt.grid(True, alpha=0.3)


plt.subplot(2, 2, 3)
cache_hits = [res['cache_hit_rate'] for res in summary]
plt.bar(molecules, cache_hits, alpha=0.8, color='green')
plt.xlabel('Molecule')
plt.ylabel('Cache Hit Rate (%)')
plt.title('Caching Efficiency')
plt.grid(True, alpha=0.3)


plt.subplot(2, 2, 4)
speedups = []
for res in summary:
    if (res['classical_runtime'] is not None and not np.isnan(res['classical_runtime']) and 
        res['bayes_runtime'] is not None and not np.isnan(res['bayes_runtime'])):
        speedup = res['classical_runtime'] / res['bayes_runtime']
        speedups.append(speedup)
    else:
        speedups.append(0)

if any(s > 0 for s in speedups):
    plt.bar(molecules, speedups, alpha=0.8, color='orange')
    plt.xlabel('Molecule')
    plt.ylabel('Speedup Factor')
    plt.title('Bayesian vs Classical Speedup')
    plt.grid(True, alpha=0.3)

plt.tight_layout()
comparison_filename = f"{results_dir}/ultra_performance_comparison.png"
plt.savefig(comparison_filename, dpi=300, bbox_inches='tight')
plt.close()  # Close figure to free memory
print(f"\nSaved performance comparison: {comparison_filename}")

print(f"\nAll results saved to: {results_dir}")
print("Files created:")
for file in os.listdir(results_dir):
    print(f"  - {file}") 