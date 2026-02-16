#!/usr/bin/env python3
"""
Quick Test Script - Reduced Scale Version
Run this first to test the code without waiting hours
"""

import sys
sys.path.append('src')

import numpy as np
from src.initial_conditions import InitialConditions
from src.nbody_integrator import NBodyIntegrator
from src.analysis import SpikeAnalyzer
from src.visualization import Visualizer
import os

# Override config for quick test
import config
config.N_dm = 5000        # Reduced particles
config.N_stars = 50       # Reduced stars
config.t_final = 1e8 * config.yr  # 100 Myr instead of 1 Gyr
config.output_interval = 2e7 * config.yr  # More frequent outputs
config.dt_base = 5e5 * config.yr  # Larger fixed timestep (500k years)
config.eta = 0.3  # Less conservative adaptive stepping

# Use Barnes-Hut tree (MUCH FASTER!)
METHOD = 'tree'

print("="*70)
print("  QUICK TEST RUN - Reduced Scale")
print("  N_dm: 5,000 | N_stars: 50 | t_final: 100 Myr")
print("  Method: BARNES-HUT TREE (O(N log N) - Fast!)")
print("  Expected runtime: ~2-3 minutes")
print("="*70)
print()

# Setup
os.makedirs('data', exist_ok=True)
os.makedirs('output', exist_ok=True)

# Step 1: Initial conditions
print("\n[1/4] Generating initial conditions...")
ic = InitialConditions(N_dm=config.N_dm, N_stars=config.N_stars)
ic_data = ic.save_initial_conditions('data/initial_conditions.npz')

# Step 2: Run simulation
print("\n[2/4] Running N-body simulation...")
data = np.load('data/initial_conditions.npz')
initial_data = {
    'positions': data['positions'],
    'velocities': data['velocities'],
    'masses': data['masses'],
    'types': data['particle_type']
}

sim = NBodyIntegrator(initial_data, method=METHOD)
snapshots = sim.run(t_end=config.t_final, save_every=config.output_interval)

# Step 3: Analyze
print("\n[3/4] Analyzing results...")
analyzer = SpikeAnalyzer(snapshots[-1])
spike = analyzer.detect_spike()
analyzer.plot_density_profile('output/test_density_profile.png')
analyzer.plot_phase_space('output/test_phase_space.png')

# Step 4: Visualize
print("\n[4/4] Creating visualizations...")
import glob
all_snapshots = sorted(glob.glob('data/snapshot_*.npz'))
vis = Visualizer(all_snapshots)
vis.plot_evolution('output/test_evolution.png')

print("\n" + "="*70)
print("  TEST COMPLETE!")
print("  Check output/ directory for plots")
print("="*70)
print("\nKey Results:")
print(f"  Inner slope: γ = {spike['gamma']:.2f} (expect ~2.25-2.5)")
print(f"  Enhancement: {spike['enhancement']:.1f}x")
print(f"  Snapshots created: {len(snapshots)}")
print("\nNote: For full physics, run with N_dm=100,000")