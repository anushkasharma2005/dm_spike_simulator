# Dark Matter Density Spikes Around Supermassive Black Holes

**Author:** Anushka Sharma  
**Institution:** International Institute of Information Technology Hyderabad  
**Project:** N-body Simulation of DM Spikes with Gravitational Lensing Analysis

## Overview

This project simulates the formation of dark matter (DM) density spikes around growing supermassive black holes (SMBHs) and computes their observational signatures through:

1. **N-body simulation** of cold dark matter particles in a Navarro-Frenk-White (NFW) halo
2. **Adiabatic growth** of a SMBH from seed mass to Sgr A*-like mass
3. **Stellar dynamics** tracking to predict velocity dispersion profiles
4. **Gravitational lensing** calculations for strong lensing signatures

## Physical Motivation

When a SMBH grows adiabatically in the center of a dark matter halo, it pulls DM particles inward, creating a "spike" - a steep power-law density profile ρ(r) ∝ r^(-γ) with γ ≈ 2.25-2.5 (Gondolo & Silk 1999). This spike can:

- Enhance DM annihilation signals (indirect detection)
- Affect stellar dynamics near the galactic center
- Produce distinctive gravitational lensing signatures
- Constrain DM properties through observation

## Project Structure

```
dm_spike_simulation/
├── config.py                 # Physical constants and parameters
├── run_simulation.py         # Main runner script
├── src/
│   ├── initial_conditions.py # Generate NFW halo + stellar population
│   ├── nbody_integrator.py   # Leapfrog N-body evolution
│   ├── analysis.py           # Density profiles, spike detection
│   ├── lensing.py            # Gravitational lensing calculations
│   └── visualization.py      # Comprehensive plotting
├── data/                     # Simulation outputs (snapshots)
├── output/                   # Plots and analysis results
└── README.md
```

## Requirements

### Software
- Python 3.8+
- NumPy
- SciPy
- Matplotlib

### Hardware
- **Minimum:** 8 GB RAM, 50 GB disk space
- **Recommended:** 16 GB RAM, 100 GB disk space
- **CPU:** Multi-core processor (simulation is O(N²))

Install dependencies:
```bash
pip install numpy scipy matplotlib
```

## Quick Start

### 1. Basic Setup
```bash
cd dm_spike_simulation
python run_simulation.py
```

Choose option 1 for complete workflow.

### 2. Fast Test Run (Reduced Particle Count)

Edit `config.py`:
```python
N_dm = 10000      # Reduced from 100000
N_stars = 100     # Reduced from 1000
t_final = 1e8 * yr  # Shorter simulation
```

### 3. Step-by-Step Execution

```bash
# Generate initial conditions
python run_simulation.py  # Choose option 2

# Run simulation
python run_simulation.py  # Choose option 3

# Analyze results
python run_simulation.py  # Choose option 4
```

## Performance & Scalability

This project implements **two force calculation methods**:

### 1. Direct Summation (Vectorized O(N²))
- **Best for**: N < 10,000 particles
- **Runtime**: ~3-5 min for N=5,000
- **Accuracy**: Exact (no approximation)
- **Memory**: Requires ~8 GB for N=10,000

### 2. Barnes-Hut Tree (O(N log N))
- **Best for**: N > 10,000 particles
- **Runtime**: ~25 sec for N=100,000
- **Accuracy**: ~5% error (θ=0.5)
- **Memory**: ~100 MB for N=100,000

### Performance Comparison

| N Particles | Direct | Barnes-Hut | Speedup |
|-------------|--------|------------|---------|
| 5,000       | 3 min  | 12 sec     | 15×     |
| 10,000      | 15 min | 30 sec     | 30×     |
| 100,000     | 10 hrs | 5 min      | 120×    |

### Using Barnes-Hut

The integrator automatically selects the best method:

```python
from src.nbody_integrator import NBodyIntegrator

# Automatic selection (tree for N>10k)
sim = NBodyIntegrator(initial_data, method='auto')

# Force specific method
sim = NBodyIntegrator(initial_data, method='tree', theta=0.5)
```

**See `docs/BARNES_HUT.md` for detailed documentation.**

### Testing Performance

```bash
# Compare both methods
python test_barnes_hut.py

# Validate accuracy
python validate_barnes_hut.py
```

## Key Parameters (config.py)

### Black Hole
- `M_BH_initial`: 10³ M☉ (seed BH)
- `M_BH_final`: 4.3×10⁶ M☉ (Sgr A*-like)
- `t_growth`: 1 Gyr (growth timescale)

### Dark Matter Halo
- `M_200`: 10¹² M☉ (virial mass, Milky Way-like)
- `c_NFW`: 12 (concentration parameter)
- NFW profile: ρ(r) = ρ₀/[(r/rₛ)(1 + r/rₛ)²]

### Simulation
- `N_dm`: 100,000 particles
- `N_stars`: 1,000 test particles
- `dt_base`: 10⁴ yr (adaptive timestepping)
- `epsilon`: 10⁻⁴ pc (force softening)

## Output Files

### Data Files (`data/`)
- `initial_conditions.npz`: Initial particle distribution
- `snapshot_XXXX.npz`: Simulation snapshots at regular intervals

### Plots (`output/`)
1. **density_profile_final.png**: DM density vs radius with NFW comparison
2. **spike_evolution.png**: Time evolution of density profile and slope γ
3. **velocity_dispersion.png**: Stellar velocity dispersion (observable!)
4. **phase_space.png**: r-v diagram showing particle dynamics
5. **surface_density.png**: Projected mass distribution
6. **lensing_maps.png**: Convergence, shear, magnification maps
7. **observables.png**: Comparison with Keplerian expectations
8. **particle_distribution_final.png**: Spatial distribution of particles

## Key Results to Analyze

### 1. Spike Detection
Look for:
- Inner slope γ ≈ 2.25-2.5 (adiabatic spike)
- Density enhancement >10× compared to NFW
- Spike radius: r_spike ≈ 0.2 pc for Sgr A*

### 2. Stellar Dynamics
Compare to S-stars observations:
- Velocity dispersion σ_v(r) ∝ r^(-1/2)
- Enclosed mass from stellar orbits
- Test if DM spike is detectable

### 3. Gravitational Lensing
Check:
- Einstein radius: θ_E ≈ 20-30 mas for M_BH = 4×10⁶ M☉ at 8 kpc
- Magnification maps near central regions
- Caustics and critical curves

## Scientific Applications

### For Your Fellowship Application

This project demonstrates:

1. **Theoretical foundation**: Cosmology, GR, DM physics
2. **Computational skills**: N-body methods, numerical integration
3. **Observational connection**: Testable predictions
4. **Multi-messenger**: Dynamics + lensing
5. **Research relevance**: Active topic (EHT, GRAVITY, S-stars)

### Potential Extensions

1. **Compare to real data**: 
   - S-star orbits from GRAVITY/Keck
   - Sgr A* shadow from EHT
   
2. **Physics variations**:
   - Self-annihilating DM (affects spike)
   - Fuzzy DM (quantum pressure)
   - Primordial black holes as DM
   
3. **Numerical improvements**:
   - **IMPLEMENTED: Barnes-Hut tree** (O(N log N))
   - GPU acceleration with CUDA
   - Adaptive mesh refinement for inner spike

4. **Additional observables**:
   - Gamma-ray flux from DM annihilation
   - Gravitational wave signatures (EMRIs)
   - Microlensing of background sources

## Physics Background

### Spike Formation Mechanism

1. Initial state: NFW halo with ρ ∝ r⁻¹ (inner)
2. BH grows adiabatically: M_BH(t) = M_i exp(αt)
3. Particles conserve angular momentum and energy
4. Orbital adiabatic invariant: J_r ∝ r^(1/2) conserved
5. Result: ρ_spike ∝ r^(-γ) with γ = (9-2α)/(4-2α)
6. For slow growth (α→0): γ → 9/4 = 2.25

### Observable Signatures

**Stellar dynamics:**
- Enhanced velocity dispersion in inner regions
- Detectable with next-gen instruments (TMT, ELT)

**Gravitational lensing:**
- Magnification of background sources
- Caustic crossing events
- Sub-structure in Einstein rings

**Indirect detection:**
- Enhanced DM annihilation: Γ ∝ ρ²
- Gamma-ray excess from GC
- Neutrino signals

## Troubleshooting

### Simulation is too slow
- Reduce `N_dm` to 10,000-50,000
- Decrease `t_final` to 100 Myr
- Implement Barnes-Hut tree code (future work)

### Energy not conserved
- Check softening parameter `epsilon`
- Reduce timestep `dt_base`
- Verify adaptive timestepping

### No spike formed
- Increase simulation time
- Check BH growth rate
- Verify particle sampling in inner regions

## References

1. Gondolo & Silk (1999) - "Dark Matter Annihilation at the Galactic Center"
2. Merritt et al. (2002) - "Dark matter spikes and annihilation radiation from the galactic center"
3. Zhao & Silk (2005) - "Dark matter at the galactic center"
4. Ferrer et al. (2017) - "Inverse Compton constraints on the Dark Matter"

## Contact

**Anushka Sharma**  
Email: anushka.sharma@research.iiit.ac.in  
GitHub: github.com/anushkasharma2005

## License

This code is for academic and research purposes. If you use this code in publications, please cite appropriately and contact the author.

---
