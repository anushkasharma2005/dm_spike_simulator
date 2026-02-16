#!/usr/bin/env python3
"""
Main Runner Script for DM Spike Simulation
Author: Anushka Sharma

This script runs the complete workflow:
1. Generate initial conditions
2. Run N-body simulation
3. Analyze results (density profiles, spike detection)
4. Compute gravitational lensing
5. Create visualizations
"""

import sys
import os
sys.path.append('src')

import numpy as np
from config import *
from src.initial_conditions import InitialConditions
from src.nbody_integrator import NBodyIntegrator
from src.analysis import SpikeAnalyzer
from src.lensing import GravitationalLens
from src.visualization import Visualizer
import glob

def print_banner():
    """Print project banner"""
    print("="*70)
    print("  Dark Matter Density Spikes Around Supermassive Black Holes")
    print("  N-body Simulation with Gravitational Lensing")
    print("  Author: Anushka Sharma")
    print("="*70)
    print()

def setup_directories():
    """Create necessary directories"""
    os.makedirs('data', exist_ok=True)
    os.makedirs('output', exist_ok=True)
    print("✓ Directories created")

def step1_generate_initial_conditions():
    """Step 1: Generate initial conditions"""
    print("\n" + "="*70)
    print("STEP 1: Generating Initial Conditions")
    print("="*70)
    
    ic = InitialConditions(N_dm=N_dm, N_stars=N_stars)
    ic_data = ic.save_initial_conditions('data/initial_conditions.npz')
    
    print("✓ Initial conditions generated successfully")
    return ic_data

def step2_run_simulation():
    """Step 2: Run N-body simulation"""
    print("\n" + "="*70)
    print("STEP 2: Running N-body Simulation")
    print("="*70)
    print(f"This will take a while (~{N_dm//1000} minutes estimated)...")
    print("Tip: For faster testing, reduce N_dm in config.py")
    print()
    
    # Load initial conditions
    data = np.load('data/initial_conditions.npz')
    initial_data = {
        'positions': data['positions'],
        'velocities': data['velocities'],
        'masses': data['masses'],
        'types': data['particle_type']
    }
    
    # Run simulation
    sim = NBodyIntegrator(initial_data)
    snapshots = sim.run(t_end=t_final, save_every=output_interval)
    
    print("✓ Simulation completed successfully")
    return snapshots

def step3_analyze_results():
    """Step 3: Analyze simulation results"""
    print("\n" + "="*70)
    print("STEP 3: Analyzing Results")
    print("="*70)
    
    snapshots = sorted(glob.glob('data/snapshot_*.npz'))
    
    if len(snapshots) == 0:
        print("✗ No snapshots found. Run simulation first.")
        return
    
    print(f"Found {len(snapshots)} snapshots")
    
    # Analyze final snapshot
    print("\nAnalyzing final snapshot...")
    analyzer = SpikeAnalyzer(snapshots[-1])
    
    # Detect spike
    spike_params = analyzer.detect_spike()
    
    # Generate plots
    analyzer.plot_density_profile('output/density_profile_final.png')
    analyzer.plot_velocity_dispersion('output/velocity_dispersion.png')
    analyzer.plot_phase_space('output/phase_space.png')
    
    # Analyze intermediate snapshots for comparison
    if len(snapshots) > 5:
        mid_idx = len(snapshots) // 2
        print(f"\nAnalyzing intermediate snapshot ({mid_idx})...")
        analyzer_mid = SpikeAnalyzer(snapshots[mid_idx])
        analyzer_mid.plot_density_profile('output/density_profile_mid.png')
    
    print("✓ Analysis completed")
    return spike_params

def step4_compute_lensing():
    """Step 4: Compute gravitational lensing"""
    print("\n" + "="*70)
    print("STEP 4: Computing Gravitational Lensing")
    print("="*70)
    
    snapshots = sorted(glob.glob('data/snapshot_*.npz'))
    
    if len(snapshots) == 0:
        print("✗ No snapshots found.")
        return
    
    # Compute lensing for final snapshot
    lens = GravitationalLens(snapshots[-1], distance=8*kpc)
    
    einstein_params = lens.compute_einstein_ring_radius()
    lens.plot_surface_density('output/surface_density.png')
    lens.plot_magnification_map('output/lensing_maps.png')
    
    print("✓ Lensing analysis completed")
    return einstein_params

def step5_create_visualizations():
    """Step 5: Create comprehensive visualizations"""
    print("\n" + "="*70)
    print("STEP 5: Creating Visualizations")
    print("="*70)
    
    snapshots = sorted(glob.glob('data/snapshot_*.npz'))
    
    if len(snapshots) == 0:
        print("✗ No snapshots found.")
        return
    
    vis = Visualizer(snapshots)
    
    # Evolution plots
    times, gammas, M_BHs = vis.plot_evolution('output/spike_evolution.png')
    
    # Observables comparison
    vis.plot_comparison_observables('output/observables.png')
    
    # Particle distribution
    vis.create_particle_distribution_plot(snapshot_idx=-1, 
                                          savefile='output/particle_distribution_final.png')
    
    if len(snapshots) > 1:
        vis.create_particle_distribution_plot(snapshot_idx=0, 
                                              savefile='output/particle_distribution_initial.png')
    
    print("✓ Visualizations created")

def generate_summary_report():
    """Generate a summary report of results"""
    print("\n" + "="*70)
    print("SUMMARY REPORT")
    print("="*70)
    
    snapshots = sorted(glob.glob('data/snapshot_*.npz'))
    
    if len(snapshots) > 0:
        # Load final snapshot
        data = np.load(snapshots[-1])
        M_BH_final_actual = data['M_BH']
        t_final_actual = data['time']
        
        print(f"\nSimulation Parameters:")
        print(f"  Initial BH mass: {M_BH_initial/M_sun:.2e} M_sun")
        print(f"  Final BH mass: {M_BH_final_actual/M_sun:.2e} M_sun")
        print(f"  Simulation time: {t_final_actual/Myr:.0f} Myr")
        print(f"  Number of DM particles: {N_dm}")
        print(f"  Number of stellar particles: {N_stars}")
        print(f"  Number of snapshots: {len(snapshots)}")
        
        # Analyze final state
        analyzer = SpikeAnalyzer(snapshots[-1])
        spike = analyzer.detect_spike()
        
        print(f"\nKey Results:")
        print(f"  Inner density slope: γ = {spike['gamma']:.2f}")
        print(f"  Expected adiabatic spike: γ ~ 2.25-2.5")
        print(f"  Density enhancement: {spike['enhancement']:.1f}x")
        
        # Lensing
        lens = GravitationalLens(snapshots[-1])
        theta_E, theta_E_mas = lens.compute_einstein_ring_radius()
        print(f"  Einstein radius: {theta_E/pc:.4f} pc ({theta_E_mas:.2f} mas)")
        
        print(f"\nOutput Files Generated:")
        output_files = sorted(glob.glob('output/*.png'))
        for f in output_files:
            print(f"  - {f}")
    
    print("\n" + "="*70)
    print("Simulation Complete!")
    print("="*70)

def main():
    """Main workflow"""
    print_banner()
    
    # Check if user wants to run all steps or specific ones
    print("Workflow Options:")
    print("  1. Run complete workflow (all steps)")
    print("  2. Generate initial conditions only")
    print("  3. Run simulation only (requires initial conditions)")
    print("  4. Analyze existing data only")
    print()
    
    choice = input("Enter choice (1-4) [default: 1]: ").strip() or "1"
    
    setup_directories()
    
    if choice == "1":
        # Complete workflow
        step1_generate_initial_conditions()
        step2_run_simulation()
        step3_analyze_results()
        step4_compute_lensing()
        step5_create_visualizations()
        generate_summary_report()
        
    elif choice == "2":
        step1_generate_initial_conditions()
        
    elif choice == "3":
        if not os.path.exists('data/initial_conditions.npz'):
            print("✗ Initial conditions not found. Run step 1 first.")
            return
        step2_run_simulation()
        
    elif choice == "4":
        step3_analyze_results()
        step4_compute_lensing()
        step5_create_visualizations()
        generate_summary_report()
    
    else:
        print("Invalid choice.")

if __name__ == "__main__":
    main()