"""
Analysis Module
Computes physical observables from simulation snapshots:
- Density profiles
- Velocity dispersion profiles
- Spike detection and characterization
"""

import numpy as np
import matplotlib.pyplot as plt
from config import *

class SpikeAnalyzer:
    """Analyze dark matter density profiles and detect spikes"""
    
    def __init__(self, snapshot_file):
        """Load snapshot data"""
        data = np.load(snapshot_file)
        self.positions = data['positions']
        self.velocities = data['velocities']
        self.masses = data['masses']
        self.types = data['particle_type']
        self.M_BH = data['M_BH']
        self.time = data['time']
        
        # Separate DM and stars
        self.dm_mask = (self.types == 0)
        self.star_mask = (self.types == 1)
        
    def compute_density_profile(self, particle_mask=None, n_bins=n_radial_bins):
        """
        Compute spherically-averaged density profile
        rho(r) = M(<r) / (4/3 pi r^3) in shells
        """
        if particle_mask is None:
            particle_mask = np.ones(len(self.masses), dtype=bool)
        
        # Get radii
        radii = np.linalg.norm(self.positions[particle_mask], axis=1)
        masses = self.masses[particle_mask]
        
        # Bin edges (logarithmic)
        r_bins_local = np.logspace(np.log10(r_min), np.log10(r_max), n_bins+1)
        r_centers = np.sqrt(r_bins_local[:-1] * r_bins_local[1:])  # Geometric mean
        
        # Compute density in each shell
        densities = np.zeros(n_bins)
        mass_enclosed = np.zeros(n_bins)
        
        for i in range(n_bins):
            mask = (radii >= r_bins_local[i]) & (radii < r_bins_local[i+1])
            M_shell = np.sum(masses[mask])
            V_shell = (4/3) * np.pi * (r_bins_local[i+1]**3 - r_bins_local[i]**3)
            
            densities[i] = M_shell / V_shell if V_shell > 0 else 0
            mass_enclosed[i] = np.sum(masses[radii < r_bins_local[i+1]])
        
        return r_centers, densities, mass_enclosed
    
    def compute_velocity_dispersion(self, particle_mask=None, n_bins=50):
        """
        Compute radial velocity dispersion profile
        sigma_v(r) for stellar dynamics
        """
        if particle_mask is None:
            particle_mask = np.ones(len(self.masses), dtype=bool)
        
        radii = np.linalg.norm(self.positions[particle_mask], axis=1)
        velocities = self.velocities[particle_mask]
        
        # Radial bins
        r_bins_local = np.logspace(np.log10(r_min), np.log10(r_max), n_bins+1)
        r_centers = np.sqrt(r_bins_local[:-1] * r_bins_local[1:])
        
        # Compute dispersion in each bin
        sigma_v = np.zeros(n_bins)
        v_radial_mean = np.zeros(n_bins)
        
        for i in range(n_bins):
            mask = (radii >= r_bins_local[i]) & (radii < r_bins_local[i+1])
            if np.sum(mask) > 5:  # Need enough particles for statistics
                v_bin = velocities[mask]
                v_mag = np.linalg.norm(v_bin, axis=1)
                
                sigma_v[i] = np.std(v_mag)
                v_radial_mean[i] = np.mean(v_mag)
            else:
                sigma_v[i] = np.nan
                v_radial_mean[i] = np.nan
        
        return r_centers, sigma_v, v_radial_mean
    
    def fit_power_law(self, r, rho, r_fit_min, r_fit_max):
        """
        Fit power law to density profile: rho ~ r^(-gamma)
        Returns gamma (spike has gamma ~ 2.25-2.5 for adiabatic growth)
        """
        mask = (r >= r_fit_min) & (r <= r_fit_max) & (rho > 0)
        
        if np.sum(mask) < 5:
            return np.nan, np.nan
        
        # Log-log fit
        log_r = np.log10(r[mask])
        log_rho = np.log10(rho[mask])
        
        # Linear fit in log-log space
        coeffs = np.polyfit(log_r, log_rho, 1)
        gamma = -coeffs[0]  # Slope is -gamma
        
        return gamma, coeffs
    
    def detect_spike(self):
        """
        Detect and characterize DM spike
        Returns spike parameters: gamma, r_spike, enhancement factor
        """
        # Compute DM density profile
        r, rho_dm, _ = self.compute_density_profile(particle_mask=self.dm_mask)
        
        # Fit power law in inner region (where spike should be)
        r_spike_expected = G * self.M_BH / (3 * (200e5)**2)  # ~0.2 pc
        r_fit_min = 0.01 * pc
        r_fit_max = 1.0 * pc
        
        gamma, coeffs = self.fit_power_law(r, rho_dm, r_fit_min, r_fit_max)
        
        # Compute enhancement relative to initial NFW
        def nfw_initial(r_val):
            x = r_val / r_s
            return rho_0 / (x * (1 + x)**2)
        
        # Enhancement at r_spike
        idx_spike = np.argmin(np.abs(r - r_spike_expected))
        if idx_spike < len(rho_dm) and rho_dm[idx_spike] > 0:
            enhancement = rho_dm[idx_spike] / nfw_initial(r[idx_spike])
        else:
            enhancement = np.nan
        
        print(f"\n=== Spike Detection ===")
        print(f"Time: {self.time/Myr:.1f} Myr")
        print(f"M_BH: {self.M_BH/M_sun:.2e} M_sun")
        print(f"Inner slope gamma: {gamma:.2f}")
        print(f"Expected gamma for adiabatic spike: 2.25-2.5")
        print(f"Density enhancement at r={r_spike_expected/pc:.3f} pc: {enhancement:.1f}x")
        
        return {
            'gamma': gamma,
            'r_spike': r_spike_expected,
            'enhancement': enhancement,
            'time': self.time,
            'M_BH': self.M_BH
        }
    
    def plot_density_profile(self, savefile='output/density_profile.png'):
        """Plot density profile with comparison to initial NFW"""
        r_dm, rho_dm, _ = self.compute_density_profile(particle_mask=self.dm_mask)
        
        # Initial NFW profile
        def nfw(r_val):
            x = r_val / r_s
            return rho_0 / (x * (1 + x)**2)
        
        r_theory = np.logspace(np.log10(r_min), np.log10(r_max), 200)
        rho_nfw = nfw(r_theory)
        
        # Plot
        plt.figure(figsize=(10, 7))
        plt.loglog(r_theory/pc, rho_nfw/(M_sun/pc**3), 'k--', 
                   label='Initial NFW', linewidth=2, alpha=0.7)
        plt.loglog(r_dm/pc, rho_dm/(M_sun/pc**3), 'b-', 
                   label=f'Simulation (t={self.time/Myr:.0f} Myr)', linewidth=2)
        
        # Mark spike region
        r_spike = G * self.M_BH / (3 * (200e5)**2)
        plt.axvline(r_spike/pc, color='r', linestyle=':', 
                    label=f'Expected spike radius', linewidth=1.5)
        
        plt.xlabel('Radius [pc]', fontsize=14)
        plt.ylabel(r'Density [M$_\odot$ pc$^{-3}$]', fontsize=14)
        plt.title(f'Dark Matter Density Profile\nM_BH = {self.M_BH/M_sun:.2e} M$_\odot$', 
                  fontsize=15)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Density profile saved to {savefile}")
    
    def plot_velocity_dispersion(self, savefile='output/velocity_dispersion.png'):
        """Plot stellar velocity dispersion profile"""
        r_stars, sigma_v, _ = self.compute_velocity_dispersion(particle_mask=self.star_mask)
        
        # Expected from virial theorem
        r_theory = np.logspace(np.log10(r_min), np.log10(1*pc), 100)
        sigma_theory = np.sqrt(G * self.M_BH / r_theory) / 1e5  # km/s
        
        plt.figure(figsize=(10, 7))
        plt.loglog(r_theory/pc, sigma_theory, 'k--', 
                   label='Keplerian expectation', linewidth=2)
        plt.loglog(r_stars/pc, sigma_v/1e5, 'ro-', 
                   label='Stellar particles', markersize=6, linewidth=2)
        
        plt.xlabel('Radius [pc]', fontsize=14)
        plt.ylabel('Velocity Dispersion [km/s]', fontsize=14)
        plt.title(f'Stellar Velocity Dispersion\nM_BH = {self.M_BH/M_sun:.2e} M$_\odot$', 
                  fontsize=15)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Velocity dispersion plot saved to {savefile}")
    
    def plot_phase_space(self, savefile='output/phase_space.png'):
        """Plot phase space diagram (r vs v_r)"""
        r_dm = np.linalg.norm(self.positions[self.dm_mask], axis=1)
        v_dm = np.linalg.norm(self.velocities[self.dm_mask], axis=1)
        
        r_stars = np.linalg.norm(self.positions[self.star_mask], axis=1)
        v_stars = np.linalg.norm(self.velocities[self.star_mask], axis=1)
        
        plt.figure(figsize=(10, 7))
        plt.hexbin(np.log10(r_dm/pc), v_dm/1e5, gridsize=50, 
                   cmap='Blues', mincnt=1, alpha=0.8)
        plt.scatter(np.log10(r_stars/pc), v_stars/1e5, 
                   c='red', s=20, alpha=0.6, label='Stars')
        
        plt.colorbar(label='DM particle count')
        plt.xlabel('log(Radius) [pc]', fontsize=14)
        plt.ylabel('Velocity [km/s]', fontsize=14)
        plt.title(f'Phase Space Distribution\nt = {self.time/Myr:.0f} Myr', fontsize=15)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Phase space plot saved to {savefile}")


if __name__ == "__main__":
    # Example: analyze final snapshot
    import glob
    snapshots = sorted(glob.glob('data/snapshot_*.npz'))
    
    if len(snapshots) > 0:
        print(f"Analyzing {len(snapshots)} snapshots...")
        
        # Analyze final snapshot
        analyzer = SpikeAnalyzer(snapshots[-1])
        spike_params = analyzer.detect_spike()
        analyzer.plot_density_profile()
        analyzer.plot_velocity_dispersion()
        analyzer.plot_phase_space()
    else:
        print("No snapshots found. Run simulation first.")