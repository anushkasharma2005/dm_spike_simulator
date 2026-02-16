"""
Visualization Module
Create comprehensive plots and animations from simulation data
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import glob
from config import *

class Visualizer:
    """Create visualizations from simulation snapshots"""
    
    def __init__(self, snapshot_files):
        """Load all snapshots"""
        self.snapshots = sorted(snapshot_files)
        self.n_snapshots = len(self.snapshots)
        
        print(f"Loaded {self.n_snapshots} snapshots")
    
    def plot_evolution(self, savefile='output/spike_evolution.png'):
        """Plot density profile evolution over time"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Initial NFW for comparison
        def nfw(r_val):
            x = r_val / r_s
            return rho_0 / (x * (1 + x)**2)
        
        r_theory = np.logspace(np.log10(r_min), np.log10(r_max), 200)
        rho_nfw = nfw(r_theory)
        
        axes[0].loglog(r_theory/pc, rho_nfw/(M_sun/pc**3), 'k--', 
                      label='Initial NFW', linewidth=2, alpha=0.7)
        
        # Plot every few snapshots
        plot_every = max(1, self.n_snapshots // 10)
        colors = plt.cm.plasma(np.linspace(0, 1, self.n_snapshots))
        
        gammas = []
        times = []
        M_BHs = []
        
        for i, snapshot in enumerate(self.snapshots):
            if i % plot_every != 0 and i != self.n_snapshots - 1:
                continue
            
            data = np.load(snapshot)
            positions = data['positions']
            masses = data['masses']
            types = data['particle_type']
            M_BH = data['M_BH']
            time = data['time']
            
            # DM only
            dm_mask = (types == 0)
            radii = np.linalg.norm(positions[dm_mask], axis=1)
            dm_masses = masses[dm_mask]
            
            # Compute density profile
            r_bins_local = np.logspace(np.log10(r_min), np.log10(r_max), 50)
            r_centers = np.sqrt(r_bins_local[:-1] * r_bins_local[1:])
            densities = np.zeros(len(r_centers))
            
            for j in range(len(r_centers)):
                mask = (radii >= r_bins_local[j]) & (radii < r_bins_local[j+1])
                M_shell = np.sum(dm_masses[mask])
                V_shell = (4/3) * np.pi * (r_bins_local[j+1]**3 - r_bins_local[j]**3)
                densities[j] = M_shell / V_shell if V_shell > 0 else 0
            
            # Plot
            label = f't = {time/Myr:.0f} Myr'
            axes[0].loglog(r_centers/pc, densities/(M_sun/pc**3), 
                          color=colors[i], linewidth=2, alpha=0.8, label=label)
            
            # Fit power law for gamma
            mask_fit = (r_centers >= 0.01*pc) & (r_centers <= 1*pc) & (densities > 0)
            if np.sum(mask_fit) > 5:
                coeffs = np.polyfit(np.log10(r_centers[mask_fit]), 
                                   np.log10(densities[mask_fit]), 1)
                gamma = -coeffs[0]
                gammas.append(gamma)
                times.append(time/Myr)
                M_BHs.append(M_BH/M_sun)
        
        axes[0].set_xlabel('Radius [pc]', fontsize=14)
        axes[0].set_ylabel(r'Density [M$_\odot$ pc$^{-3}$]', fontsize=14)
        axes[0].set_title('DM Density Profile Evolution', fontsize=15)
        axes[0].legend(fontsize=10, loc='best')
        axes[0].grid(True, alpha=0.3)
        
        # Plot gamma evolution
        axes[1].plot(times, gammas, 'bo-', linewidth=2, markersize=8)
        axes[1].axhline(2.25, color='r', linestyle='--', 
                       label='Adiabatic spike (γ=2.25)', linewidth=2)
        axes[1].set_xlabel('Time [Myr]', fontsize=14)
        axes[1].set_ylabel('Inner Slope γ', fontsize=14)
        axes[1].set_title('Spike Formation', fontsize=15)
        axes[1].legend(fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Evolution plot saved to {savefile}")
        
        return times, gammas, M_BHs
    
    def plot_comparison_observables(self, savefile='output/observables_comparison.png'):
        """Compare simulation to observations (S-stars at Sgr A*)"""
        # Use final snapshot
        data = np.load(self.snapshots[-1])
        positions = data['positions']
        velocities = data['velocities']
        types = data['particle_type']
        M_BH = data['M_BH']
        
        # Stellar data
        star_mask = (types == 1)
        r_stars = np.linalg.norm(positions[star_mask], axis=1)
        v_stars = np.linalg.norm(velocities[star_mask], axis=1)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Velocity vs radius
        axes[0].scatter(r_stars/pc, v_stars/1e5, c='blue', s=50, alpha=0.6, label='Simulation')
        
        # Expected Keplerian
        r_theory = np.logspace(np.log10(r_min), np.log10(1*pc), 100)
        v_kep = np.sqrt(G * M_BH / r_theory) / 1e5
        axes[0].plot(r_theory/pc, v_kep, 'r--', linewidth=2, label='Keplerian (M_BH only)')
        
        axes[0].set_xlabel('Radius [pc]', fontsize=14)
        axes[0].set_ylabel('Velocity [km/s]', fontsize=14)
        axes[0].set_title('Stellar Kinematics', fontsize=15)
        axes[0].set_xscale('log')
        axes[0].set_yscale('log')
        axes[0].legend(fontsize=12)
        axes[0].grid(True, alpha=0.3)
        
        # Enclosed mass profile
        r_bins = np.logspace(np.log10(r_min), np.log10(r_max), 50)
        r_centers = np.sqrt(r_bins[:-1] * r_bins[1:])
        
        M_enc_dm = np.zeros(len(r_centers))
        M_enc_total = np.zeros(len(r_centers))
        
        dm_mask = (types == 0)
        radii_dm = np.linalg.norm(positions[dm_mask], axis=1)
        masses_dm = data['masses'][dm_mask]
        
        for i in range(len(r_centers)):
            M_enc_dm[i] = np.sum(masses_dm[radii_dm < r_bins[i+1]])
            M_enc_total[i] = M_enc_dm[i] + M_BH
        
        axes[1].loglog(r_centers/pc, M_enc_total/M_sun, 'b-', 
                      linewidth=2, label='Total (DM + BH)')
        axes[1].loglog(r_centers/pc, M_enc_dm/M_sun, 'g--', 
                      linewidth=2, label='DM only')
        axes[1].axhline(M_BH/M_sun, color='r', linestyle=':', 
                       linewidth=2, label='BH mass')
        
        axes[1].set_xlabel('Radius [pc]', fontsize=14)
        axes[1].set_ylabel(r'Enclosed Mass [M$_\odot$]', fontsize=14)
        axes[1].set_title('Enclosed Mass Profile', fontsize=15)
        axes[1].legend(fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Observables comparison saved to {savefile}")
    
    def create_particle_distribution_plot(self, snapshot_idx=-1, 
                                          savefile='output/particle_distribution.png'):
        """3D visualization of particle distribution"""
        data = np.load(self.snapshots[snapshot_idx])
        positions = data['positions']
        types = data['particle_type']
        time = data['time']
        M_BH = data['M_BH']
        
        dm_mask = (types == 0)
        star_mask = (types == 1)
        
        fig = plt.figure(figsize=(15, 5))
        
        # XY projection
        ax1 = fig.add_subplot(131)
        ax1.scatter(positions[dm_mask, 0]/pc, positions[dm_mask, 1]/pc, 
                   s=1, c='blue', alpha=0.3, label='DM')
        ax1.scatter(positions[star_mask, 0]/pc, positions[star_mask, 1]/pc, 
                   s=30, c='red', alpha=0.8, label='Stars')
        ax1.scatter([0], [0], s=200, c='black', marker='*', label='SMBH')
        ax1.set_xlabel('x [pc]', fontsize=12)
        ax1.set_ylabel('y [pc]', fontsize=12)
        ax1.set_title('XY Projection', fontsize=13)
        ax1.axis('equal')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # XZ projection
        ax2 = fig.add_subplot(132)
        ax2.scatter(positions[dm_mask, 0]/pc, positions[dm_mask, 2]/pc, 
                   s=1, c='blue', alpha=0.3)
        ax2.scatter(positions[star_mask, 0]/pc, positions[star_mask, 2]/pc, 
                   s=30, c='red', alpha=0.8)
        ax2.scatter([0], [0], s=200, c='black', marker='*')
        ax2.set_xlabel('x [pc]', fontsize=12)
        ax2.set_ylabel('z [pc]', fontsize=12)
        ax2.set_title('XZ Projection', fontsize=13)
        ax2.axis('equal')
        ax2.grid(True, alpha=0.3)
        
        # Radial histogram
        ax3 = fig.add_subplot(133)
        r_dm = np.linalg.norm(positions[dm_mask], axis=1)
        r_stars = np.linalg.norm(positions[star_mask], axis=1)
        
        bins = np.logspace(np.log10(r_min), np.log10(r_max), 50)
        ax3.hist(r_dm/pc, bins=bins/pc, alpha=0.6, label='DM', color='blue')
        ax3.hist(r_stars/pc, bins=bins/pc, alpha=0.8, label='Stars', color='red')
        ax3.set_xlabel('Radius [pc]', fontsize=12)
        ax3.set_ylabel('Number of particles', fontsize=12)
        ax3.set_title('Radial Distribution', fontsize=13)
        ax3.set_xscale('log')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.suptitle(f'Particle Distribution\nt = {time/Myr:.0f} Myr, M_BH = {M_BH/M_sun:.2e} M$_\odot$', 
                    fontsize=16)
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Particle distribution plot saved to {savefile}")


if __name__ == "__main__":
    snapshots = sorted(glob.glob('data/snapshot_*.npz'))
    
    if len(snapshots) > 0:
        vis = Visualizer(snapshots)
        vis.plot_evolution()
        vis.plot_comparison_observables()
        vis.create_particle_distribution_plot()
    else:
        print("No snapshots found. Run simulation first.")