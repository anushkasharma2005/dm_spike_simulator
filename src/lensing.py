"""
Gravitational Lensing Module
Computes strong and weak lensing signatures from DM spike + SMBH system
"""

import numpy as np
import matplotlib.pyplot as plt
from config import *

class GravitationalLens:
    """Compute gravitational lensing effects"""
    
    def __init__(self, snapshot_file, distance=8*kpc):
        """
        Initialize lensing calculation
        distance: distance to lens (default: Galactic Center distance)
        """
        data = np.load(snapshot_file)
        self.positions = data['positions']
        self.masses = data['masses']
        self.types = data['particle_type']
        self.M_BH = data['M_BH']
        self.time = data['time']
        
        self.D_L = distance  # Lens distance
        
        # Separate DM
        self.dm_mask = (self.types == 0)
        
    def compute_surface_density(self, n_pixels=200, fov=2*pc):
        """
        Compute projected surface density (Sigma)
        This determines lensing potential
        """
        # Create 2D grid (x-y plane projection)
        x_range = np.linspace(-fov/2, fov/2, n_pixels)
        y_range = np.linspace(-fov/2, fov/2, n_pixels)
        X, Y = np.meshgrid(x_range, y_range)
        
        Sigma = np.zeros((n_pixels, n_pixels))
        
        # Project DM particles onto 2D grid
        dm_pos = self.positions[self.dm_mask]
        dm_mass = self.masses[self.dm_mask]
        
        pixel_area = (fov / n_pixels)**2
        
        for i in range(len(dm_pos)):
            x, y, z = dm_pos[i]
            
            # Find pixel
            ix = int((x + fov/2) / fov * n_pixels)
            iy = int((y + fov/2) / fov * n_pixels)
            
            if 0 <= ix < n_pixels and 0 <= iy < n_pixels:
                Sigma[iy, ix] += dm_mass[i] / pixel_area
        
        # Add point mass for BH (approximate as central pixel)
        center = n_pixels // 2
        Sigma[center, center] += self.M_BH / pixel_area
        
        return X, Y, Sigma
    
    def compute_deflection_angle(self, X, Y, Sigma):
        """
        Compute deflection angle from surface density
        alpha = (4G/c^2) * integral(Sigma * theta' / |theta - theta'|^2)
        
        For simplicity, using point mass approximation for BH
        and treating DM as smooth distribution
        """
        n_pixels = X.shape[0]
        alpha_x = np.zeros_like(X)
        alpha_y = np.zeros_like(Y)
        
        # Einstein radius for point mass
        theta_E = np.sqrt(4 * G * self.M_BH * self.D_L / c**2)
        
        print(f"Einstein radius: {theta_E/pc:.4f} pc = {theta_E*206265/self.D_L:.2f} mas")
        
        # Simplified: dominant contribution from SMBH
        # Full calculation would integrate over Sigma distribution
        
        for i in range(n_pixels):
            for j in range(n_pixels):
                r = np.sqrt(X[i,j]**2 + Y[i,j]**2)
                
                if r > 1e-10 * pc:
                    # Point mass deflection
                    alpha_mag = theta_E**2 / r
                    
                    # Add DM contribution (approximate)
                    M_enc_dm = np.sum(Sigma[Sigma > 0]) * (r/np.max(X))**2
                    alpha_dm = 4 * G * M_enc_dm / (c**2 * r)
                    
                    alpha_total = alpha_mag + alpha_dm
                    
                    alpha_x[i,j] = alpha_total * X[i,j] / r
                    alpha_y[i,j] = alpha_total * Y[i,j] / r
        
        return alpha_x, alpha_y, theta_E
    
    def compute_magnification(self, X, Y, alpha_x, alpha_y):
        """
        Compute magnification from deflection field
        mu = 1 / [(1 - kappa - gamma)(1 - kappa + gamma)]
        where kappa is convergence and gamma is shear
        """
        # Numerical derivatives for convergence and shear
        dx = X[0,1] - X[0,0]
        dy = Y[1,0] - Y[0,0]
        
        d_alpha_x_dx = np.gradient(alpha_x, dx, axis=1)
        d_alpha_y_dy = np.gradient(alpha_y, dy, axis=0)
        d_alpha_x_dy = np.gradient(alpha_x, dy, axis=0)
        d_alpha_y_dx = np.gradient(alpha_y, dx, axis=1)
        
        # Convergence
        kappa = 0.5 * (d_alpha_x_dx + d_alpha_y_dy)
        
        # Shear
        gamma1 = 0.5 * (d_alpha_x_dx - d_alpha_y_dy)
        gamma2 = 0.5 * (d_alpha_x_dy + d_alpha_y_dx)
        gamma = np.sqrt(gamma1**2 + gamma2**2)
        
        # Magnification
        mu = 1.0 / np.abs((1 - kappa - gamma) * (1 - kappa + gamma))
        
        # Handle infinities/nans
        mu = np.nan_to_num(mu, nan=1.0, posinf=100, neginf=0.1)
        mu = np.clip(mu, 0.1, 100)
        
        return mu, kappa, gamma
    
    def plot_surface_density(self, savefile='output/surface_density.png'):
        """Plot projected surface density map"""
        X, Y, Sigma = self.compute_surface_density()
        
        plt.figure(figsize=(10, 8))
        im = plt.pcolormesh(X/pc, Y/pc, np.log10(Sigma/(M_sun/pc**2)), 
                           cmap='viridis', shading='auto')
        plt.colorbar(im, label=r'log$_{10}$($\Sigma$ [M$_\odot$ pc$^{-2}$])')
        
        plt.xlabel('x [pc]', fontsize=14)
        plt.ylabel('y [pc]', fontsize=14)
        plt.title(f'Projected Surface Density\nt = {self.time/Myr:.0f} Myr, M_BH = {self.M_BH/M_sun:.2e} M$_\odot$', 
                  fontsize=15)
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Surface density map saved to {savefile}")
    
    def plot_magnification_map(self, savefile='output/magnification_map.png'):
        """Plot gravitational lensing magnification map"""
        X, Y, Sigma = self.compute_surface_density()
        alpha_x, alpha_y, theta_E = self.compute_deflection_angle(X, Y, Sigma)
        mu, kappa, gamma = self.compute_magnification(X, Y, alpha_x, alpha_y)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Surface density
        im1 = axes[0,0].pcolormesh(X/pc, Y/pc, np.log10(Sigma/(M_sun/pc**2)), 
                                    cmap='viridis', shading='auto')
        axes[0,0].set_title('Surface Density', fontsize=13)
        axes[0,0].set_xlabel('x [pc]')
        axes[0,0].set_ylabel('y [pc]')
        plt.colorbar(im1, ax=axes[0,0], label=r'log$_{10}$($\Sigma$)')
        
        # Convergence
        im2 = axes[0,1].pcolormesh(X/pc, Y/pc, kappa, 
                                    cmap='plasma', shading='auto', vmin=0, vmax=2)
        axes[0,1].set_title('Convergence (κ)', fontsize=13)
        axes[0,1].set_xlabel('x [pc]')
        axes[0,1].set_ylabel('y [pc]')
        plt.colorbar(im2, ax=axes[0,1], label='κ')
        
        # Shear
        im3 = axes[1,0].pcolormesh(X/pc, Y/pc, gamma, 
                                    cmap='coolwarm', shading='auto')
        axes[1,0].set_title('Shear (γ)', fontsize=13)
        axes[1,0].set_xlabel('x [pc]')
        axes[1,0].set_ylabel('y [pc]')
        plt.colorbar(im3, ax=axes[1,0], label='γ')
        
        # Magnification
        im4 = axes[1,1].pcolormesh(X/pc, Y/pc, np.log10(mu), 
                                    cmap='hot', shading='auto')
        axes[1,1].set_title('Magnification', fontsize=13)
        axes[1,1].set_xlabel('x [pc]')
        axes[1,1].set_ylabel('y [pc]')
        plt.colorbar(im4, ax=axes[1,1], label='log$_{10}$(μ)')
        
        for ax in axes.flat:
            ax.axis('equal')
        
        plt.suptitle(f'Gravitational Lensing Maps\nt = {self.time/Myr:.0f} Myr, θ_E = {theta_E/pc:.4f} pc', 
                    fontsize=16)
        plt.tight_layout()
        plt.savefig(savefile, dpi=300)
        plt.close()
        
        print(f"Magnification maps saved to {savefile}")
    
    def compute_einstein_ring_radius(self):
        """
        Compute Einstein ring radius
        For point mass: theta_E = sqrt(4GM/c^2 * D_L)
        """
        theta_E = np.sqrt(4 * G * self.M_BH * self.D_L / c**2)
        
        # Angular size in milliarcseconds
        theta_E_mas = theta_E * 206265 / self.D_L * 1000
        
        print(f"\n=== Einstein Ring ===")
        print(f"M_BH: {self.M_BH/M_sun:.2e} M_sun")
        print(f"Distance: {self.D_L/kpc:.1f} kpc")
        print(f"Einstein radius: {theta_E/pc:.4f} pc = {theta_E_mas:.2f} mas")
        
        return theta_E, theta_E_mas


if __name__ == "__main__":
    import glob
    snapshots = sorted(glob.glob('data/snapshot_*.npz'))
    
    if len(snapshots) > 0:
        print(f"Computing lensing for {len(snapshots)} snapshots...")
        
        # Analyze final snapshot
        lens = GravitationalLens(snapshots[-1])
        lens.compute_einstein_ring_radius()
        lens.plot_surface_density()
        lens.plot_magnification_map()
    else:
        print("No snapshots found. Run simulation first.")