"""
Initial Conditions Generator
Generates initial particle distributions for DM halo and stellar population
"""

import numpy as np
from config import *

class InitialConditions:
    """Generate initial conditions for N-body simulation"""
    
    def __init__(self, N_dm=N_dm, N_stars=N_stars):
        self.N_dm = N_dm
        self.N_stars = N_stars
        
    def nfw_profile(self, r):
        """NFW density profile"""
        x = r / r_s
        return rho_0 / (x * (1 + x)**2)
    
    def nfw_mass(self, r):
        """Cumulative mass within radius r for NFW profile"""
        x = r / r_s
        return 4 * np.pi * rho_0 * r_s**3 * (np.log(1 + x) - x/(1 + x))
    
    def sample_nfw_radius(self, N):
        """Sample radii from NFW profile using inverse transform sampling"""
        # Generate uniform random numbers
        u = np.random.uniform(0, 1, N)
        
        # Total mass within r_max
        M_tot = self.nfw_mass(r_max)
        
        # Target masses
        M_target = u * M_tot
        
        # Solve for radii (numerical inversion)
        radii = np.zeros(N)
        for i in range(N):
            # Binary search for radius
            r_low, r_high = r_min, r_max
            while r_high - r_low > 1e-6 * pc:
                r_mid = (r_low + r_high) / 2
                if self.nfw_mass(r_mid) < M_target[i]:
                    r_low = r_mid
                else:
                    r_high = r_mid
            radii[i] = (r_low + r_high) / 2
        
        return radii
    
    def isotropic_velocities(self, positions, masses, M_BH):
        """
        Generate velocities assuming isotropic velocity dispersion
        Using virial theorem approximation
        """
        N = len(positions)
        velocities = np.zeros((N, 3))
        
        for i in range(N):
            r = np.linalg.norm(positions[i])
            
            # Enclosed mass (DM + BH)
            M_enc = self.nfw_mass(r) + M_BH
            
            # Velocity dispersion from virial theorem
            sigma_v = np.sqrt(G * M_enc / r)
            
            # Sample from Gaussian in each direction
            velocities[i] = np.random.normal(0, sigma_v/np.sqrt(3), 3)
        
        return velocities
    
    def generate_dm_particles(self):
        """Generate dark matter particle distribution"""
        print(f"\nGenerating {self.N_dm} dark matter particles...")
        
        # Sample radii from NFW profile
        radii = self.sample_nfw_radius(self.N_dm)
        
        # Generate random angles (isotropic)
        theta = np.arccos(np.random.uniform(-1, 1, self.N_dm))
        phi = np.random.uniform(0, 2*np.pi, self.N_dm)
        
        # Convert to Cartesian coordinates
        positions = np.zeros((self.N_dm, 3))
        positions[:, 0] = radii * np.sin(theta) * np.cos(phi)
        positions[:, 1] = radii * np.sin(theta) * np.sin(phi)
        positions[:, 2] = radii * np.cos(theta)
        
        # Particle mass (equal mass particles)
        M_total_dm = self.nfw_mass(r_max)
        particle_mass = M_total_dm / self.N_dm
        masses = np.full(self.N_dm, particle_mass)
        
        # Generate velocities
        velocities = self.isotropic_velocities(positions, masses, M_BH_initial)
        
        print(f"  DM particle mass: {particle_mass/M_sun:.2e} M_sun")
        print(f"  Total DM mass: {M_total_dm/M_sun:.2e} M_sun")
        print(f"  Radial extent: {radii.min()/pc:.3f} - {radii.max()/pc:.1f} pc")
        
        return {
            'positions': positions,
            'velocities': velocities,
            'masses': masses,
            'type': np.zeros(self.N_dm, dtype=int)  # 0 = DM
        }
    
    def generate_stellar_particles(self):
        """Generate stellar particle distribution (S-stars like)"""
        print(f"\nGenerating {self.N_stars} stellar particles...")
        
        # Distribute stars in a more concentrated region
        # Using exponential distribution
        radii = np.random.exponential(star_distribution_radius/3, self.N_stars)
        radii = np.clip(radii, r_min, star_distribution_radius)
        
        # Random angles
        theta = np.arccos(np.random.uniform(-1, 1, self.N_stars))
        phi = np.random.uniform(0, 2*np.pi, self.N_stars)
        
        # Cartesian coordinates
        positions = np.zeros((self.N_stars, 3))
        positions[:, 0] = radii * np.sin(theta) * np.cos(phi)
        positions[:, 1] = radii * np.sin(theta) * np.sin(phi)
        positions[:, 2] = radii * np.cos(theta)
        
        # Stellar masses (log-normal distribution)
        masses = np.random.lognormal(
            mean=np.log(star_mass_mean),
            sigma=np.log(1 + star_mass_sigma/star_mass_mean),
            size=self.N_stars
        )
        masses = np.clip(masses, 0.5*M_sun, 50*M_sun)
        
        # Velocities (Keplerian + random component)
        velocities = np.zeros((self.N_stars, 3))
        for i in range(self.N_stars):
            r = np.linalg.norm(positions[i])
            # Enclosed mass
            M_enc = self.nfw_mass(r) + M_BH_initial
            # Circular velocity
            v_circ = np.sqrt(G * M_enc / r)
            # Add random component
            sigma_v = v_circ * 0.3  # 30% velocity dispersion
            velocities[i] = np.random.normal(0, sigma_v/np.sqrt(3), 3)
        
        print(f"  Stellar mass range: {masses.min()/M_sun:.1f} - {masses.max()/M_sun:.1f} M_sun")
        print(f"  Total stellar mass: {masses.sum()/M_sun:.2e} M_sun")
        print(f"  Radial extent: {radii.min()/pc:.4f} - {radii.max()/pc:.2f} pc")
        
        return {
            'positions': positions,
            'velocities': velocities,
            'masses': masses,
            'type': np.ones(self.N_stars, dtype=int)  # 1 = stars
        }
    
    def save_initial_conditions(self, filename='data/initial_conditions.npz'):
        """Generate and save all initial conditions"""
        dm_data = self.generate_dm_particles()
        star_data = self.generate_stellar_particles()
        
        # Combine all particles
        all_positions = np.vstack([dm_data['positions'], star_data['positions']])
        all_velocities = np.vstack([dm_data['velocities'], star_data['velocities']])
        all_masses = np.concatenate([dm_data['masses'], star_data['masses']])
        all_types = np.concatenate([dm_data['type'], star_data['type']])
        
        # Save to file
        np.savez(filename,
                 positions=all_positions,
                 velocities=all_velocities,
                 masses=all_masses,
                 particle_type=all_types,
                 M_BH=M_BH_initial,
                 time=0.0)
        
        print(f"\nInitial conditions saved to {filename}")
        print(f"Total particles: {len(all_masses)}")
        
        return {
            'positions': all_positions,
            'velocities': all_velocities,
            'masses': all_masses,
            'types': all_types
        }


if __name__ == "__main__":
    # Generate initial conditions
    ic = InitialConditions()
    ic.save_initial_conditions()