"""
Configuration file for Dark Matter Spike Simulation
Author: Anushka Sharma
Project: DM Density Spikes around Supermassive Black Holes
"""

import numpy as np

# ============================================================================
# PHYSICAL CONSTANTS (CGS units)
# ============================================================================
G = 6.674e-8  # Gravitational constant [cm^3 g^-1 s^-2]
c = 2.998e10  # Speed of light [cm/s]
M_sun = 1.989e33  # Solar mass [g]
pc = 3.086e18  # Parsec [cm]
kpc = 1e3 * pc  # Kiloparsec [cm]
yr = 3.154e7  # Year [s]
Myr = 1e6 * yr  # Million years [s]

# ============================================================================
# SUPERMASSIVE BLACK HOLE PARAMETERS (Sgr A*-like)
# ============================================================================
M_BH_initial = 1e3 * M_sun  # Initial SMBH mass (seed black hole)
M_BH_final = 4.3e6 * M_sun  # Final SMBH mass (present day Sgr A*)
t_growth = 1e9 * yr  # Time for SMBH growth [s] (~1 Gyr)

# ============================================================================
# DARK MATTER HALO PARAMETERS (NFW Profile)
# ============================================================================
# For Milky Way-like halo
M_200 = 1e12 * M_sun  # Virial mass
c_NFW = 12  # Concentration parameter
rho_crit = 9.47e-30  # Critical density of universe [g/cm^3]

# Calculate NFW parameters
r_200 = (3 * M_200 / (4 * np.pi * 200 * rho_crit))**(1/3)  # Virial radius
r_s = r_200 / c_NFW  # Scale radius
rho_0 = M_200 / (4 * np.pi * r_s**3 * (np.log(1 + c_NFW) - c_NFW/(1 + c_NFW)))  # Characteristic density

# ============================================================================
# SIMULATION PARAMETERS
# ============================================================================
N_dm = 100000  # Number of dark matter particles
N_stars = 1000  # Number of stellar particles to track
dt_base = 1e5 * yr  # Base timestep [s] (100,000 years)
t_final = t_growth  # Total simulation time
output_interval = 1e7 * yr  # Snapshot output frequency

# Spatial extent
r_min = 1e-3 * pc  # Minimum radius (innermost boundary)
r_max = 100 * pc  # Maximum radius (outer boundary)

# Force softening (prevents numerical divergences)
epsilon = 1e-4 * pc  # Softening length

# ============================================================================
# STELLAR POPULATION PARAMETERS
# ============================================================================
# S-star like population near Sgr A*
star_mass_mean = 10 * M_sun  # Mean stellar mass
star_mass_sigma = 5 * M_sun  # Stellar mass dispersion
star_distribution_radius = 1 * pc  # Radius within which to distribute stars

# ============================================================================
# NUMERICAL PARAMETERS
# ============================================================================
eta = 0.1  # Timestep safety factor (for adaptive timestepping)
theta = 0.5  # Opening angle for tree code (if implementing Barnes-Hut)

# ============================================================================
# OUTPUT PARAMETERS
# ============================================================================
save_snapshots = True
save_profiles = True
n_radial_bins = 100  # Number of bins for density profile
r_bins = np.logspace(np.log10(r_min), np.log10(r_max), n_radial_bins)

# ============================================================================
# PHYSICAL REGIMES
# ============================================================================
# Estimate key scales
r_spike = G * M_BH_final / (3 * (200e5)**2)  # Spike radius (~ 0.2 pc for sigma_v ~ 200 km/s)
r_isco = 6 * G * M_BH_final / c**2  # Innermost stable circular orbit

print(f"Configuration loaded:")
print(f"  SMBH mass: {M_BH_final/M_sun:.2e} M_sun")
print(f"  NFW scale radius: {r_s/pc:.2f} pc")
print(f"  Expected spike radius: {r_spike/pc:.3f} pc")
print(f"  ISCO: {r_isco/pc:.2e} pc")
print(f"  N_dm particles: {N_dm}")
print(f"  Simulation time: {t_final/Myr:.0f} Myr")