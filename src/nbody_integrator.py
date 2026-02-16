"""
N-body Integrator
Evolves particle system with growing SMBH using leapfrog integration
Supports both direct summation and Barnes-Hut tree algorithms
"""

import numpy as np
from config import *
import time as pytime

try:
    from barnes_hut import compute_accelerations_barnes_hut
    TREE_AVAILABLE = True
except ImportError:
    try:
        from src.barnes_hut import compute_accelerations_barnes_hut
        TREE_AVAILABLE = True
    except ImportError:
        TREE_AVAILABLE = False
        print("Warning: Barnes-Hut tree not available, using direct method only")

class NBodyIntegrator:
    """N-body simulator with adaptive timestepping and SMBH growth"""
    
    def __init__(self, initial_data, method='auto', theta=0.5):
        """
        Initialize N-body integrator
        
        Parameters:
        -----------
        initial_data : dict
            Initial positions, velocities, masses, types
        method : str
            'direct' - O(N^2) direct summation (vectorized)
            'tree' - O(N log N) Barnes-Hut tree
            'auto' - automatic selection based on N (default)
        theta : float
            Opening angle for Barnes-Hut (default 0.5)
        """
        self.positions = initial_data['positions'].copy()
        self.velocities = initial_data['velocities'].copy()
        self.masses = initial_data['masses'].copy()
        self.types = initial_data['types'].copy()
        
        self.N = len(self.masses)
        self.t = 0.0
        self.M_BH = M_BH_initial
        self.theta = theta
        
        # Choose algorithm
        if method == 'auto':
            if TREE_AVAILABLE and self.N > 10000:
                self.method = 'tree'
            else:
                self.method = 'direct'
        elif method == 'tree' and not TREE_AVAILABLE:
            print("Warning: Tree method requested but not available, using direct")
            self.method = 'direct'
        else:
            self.method = method
        
        # For tracking
        self.snapshots = []
        self.energies = []
        
        print(f"\nN-body integrator initialized:")
        print(f"  Total particles: {self.N}")
        print(f"  DM particles: {np.sum(self.types == 0)}")
        print(f"  Stellar particles: {np.sum(self.types == 1)}")
        print(f"  Algorithm: {self.method.upper()}")
        if self.method == 'tree':
            print(f"  Opening angle theta: {self.theta}")
        
    def get_BH_mass(self, t):
        """SMBH mass as function of time (exponential growth)"""
        if t >= t_growth:
            return M_BH_final
        # Exponential growth: M(t) = M_i * exp(alpha * t)
        alpha = np.log(M_BH_final / M_BH_initial) / t_growth
        return M_BH_initial * np.exp(alpha * t)
    
    def compute_accelerations(self):
        """
        Compute gravitational accelerations for all particles
        Includes: particle-particle + particle-BH interactions
        """
        acc = np.zeros_like(self.positions)
        
        # 1. Black hole gravity (dominant in inner regions)
        r_BH = np.linalg.norm(self.positions, axis=1)
        r_BH = np.maximum(r_BH, epsilon)  # Softening
        
        acc_BH = -G * self.M_BH * self.positions / (r_BH**3)[:, np.newaxis]
        acc += acc_BH
        
        # 2. Particle-particle interactions (direct summation)
        # For N=100k particles, this is O(N^2) - manageable but slow
        # Could optimize with tree code (Barnes-Hut) if needed
        
        for i in range(self.N):
            for j in range(i+1, self.N):
                r_ij = self.positions[j] - self.positions[i]
                r_mag = np.linalg.norm(r_ij)
                r_mag = np.maximum(r_mag, epsilon)  # Softening
                
                # Force magnitude
                F_mag = G * self.masses[i] * self.masses[j] / r_mag**2
                
                # Acceleration (F = ma)
                acc_i = F_mag * r_ij / (r_mag * self.masses[i])
                acc_j = -F_mag * r_ij / (r_mag * self.masses[j])
                
                acc[i] += acc_i
                acc[j] += acc_j
        
        return acc
    
    def compute_accelerations_fast(self):
        """
        OPTIMIZED: Fully vectorized acceleration computation
        NO Python loops - proper broadcasting for speed
        """
        # 1. Black hole gravity (vectorized)
        r_BH = np.linalg.norm(self.positions, axis=1, keepdims=True)
        r_BH = np.maximum(r_BH, epsilon)
        acc_BH = -G * self.M_BH * self.positions / r_BH**3
        
        # 2. Particle-particle (FULLY vectorized - ALL pairs at once!)
        # Create displacement vectors for ALL particle pairs simultaneously
        pos_i = self.positions[:, np.newaxis, :]  # Shape: (N, 1, 3)
        pos_j = self.positions[np.newaxis, :, :]  # Shape: (1, N, 3)
        dr = pos_j - pos_i  # Shape: (N, N, 3) - all N^2 pairs!
        
        # Distance with softening (vectorized)
        r = np.sqrt(np.sum(dr**2, axis=2) + epsilon**2)  # Shape: (N, N)
        
        # Remove self-interaction (set diagonal to large value)
        np.fill_diagonal(r, 1e10)
        
        # Acceleration calculation: a_i = sum_j [G * m_j / r_ij^3 * dr_ij]
        # CRITICAL: Proper broadcasting to avoid 4D arrays!
        inv_r3 = 1.0 / r**3  # Shape: (N, N)
        
        # Compute forces: F_ij = G * m_j / r_ij^3 * dr_ij
        # Need to broadcast masses and distances carefully
        force_mag = G * self.masses[np.newaxis, :] * inv_r3  # Shape: (N, N)
        
        # Apply to displacement vectors
        forces = force_mag[:, :, np.newaxis] * dr  # Shape: (N, N, 3)
        
        # Sum forces on each particle
        acc_pp = np.sum(forces, axis=1)  # Shape: (N, 3)
        
        return acc_BH + acc_pp
    
    def compute_accelerations_tree(self):
        """
        Barnes-Hut tree algorithm - O(N log N)
        Much faster for large N (>10k particles)
        Only rebuilds tree when needed
        """
        # Build tree (or reuse if positions haven't changed much)
        if not hasattr(self, 'tree') or self.tree is None:
            acc, self.tree = compute_accelerations_barnes_hut(
                self.positions, self.masses, self.M_BH, theta=self.theta
            )
        else:
            # Reuse tree for second kick in leapfrog
            # Just recompute forces with existing tree
            r_BH = np.linalg.norm(self.positions, axis=1, keepdims=True)
            r_BH = np.maximum(r_BH, epsilon)
            acc_BH = -G * self.M_BH * self.positions / r_BH**3
            
            acc_pp = np.zeros_like(self.positions)
            for i in range(self.N):
                acc_pp[i] = self.tree.root.compute_force(self.positions[i], self.theta)
            
            acc = acc_BH + acc_pp
        
        return acc
    
    def compute_accelerations(self):
        """
        Compute accelerations using selected method
        """
        if self.method == 'direct':
            return self.compute_accelerations_fast()
        elif self.method == 'tree':
            return self.compute_accelerations_tree()
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def compute_timestep_adaptive(self, acc):
        """
        Adaptive timestep based on acceleration
        dt = eta * sqrt(epsilon / |a|)
        """
        a_mag = np.linalg.norm(acc, axis=1)
        a_mag = np.maximum(a_mag, 1e-30)  # Avoid division by zero
        
        dt_particles = eta * np.sqrt(epsilon / a_mag)
        dt = np.min(dt_particles)
        
        # Limit timestep
        dt = np.minimum(dt, dt_base)
        
        return dt
    
    def leapfrog_step(self, dt):
        """
        Leapfrog (kick-drift-kick) integration step
        Second-order symplectic integrator
        """
        # Invalidate tree cache (positions will change)
        if hasattr(self, 'tree'):
            self.tree = None
        
        # Half-step velocity update (kick)
        acc = self.compute_accelerations()
        self.velocities += 0.5 * dt * acc
        
        # Full-step position update (drift)
        self.positions += dt * self.velocities
        
        # Update BH mass
        self.t += dt
        self.M_BH = self.get_BH_mass(self.t)
        
        # Invalidate tree again after drift
        if hasattr(self, 'tree'):
            self.tree = None
        
        # Half-step velocity update (kick)
        acc = self.compute_accelerations()
        self.velocities += 0.5 * dt * acc
        
        return acc
    
    def compute_energy(self):
        """Compute total energy (for monitoring conservation) - OPTIMIZED"""
        # Kinetic energy
        v_sq = np.sum(self.velocities**2, axis=1)
        KE = 0.5 * np.sum(self.masses * v_sq)
        
        # Potential energy (BH)
        r_BH = np.linalg.norm(self.positions, axis=1)
        PE_BH = -G * self.M_BH * np.sum(self.masses / r_BH)
        
        # Potential energy (particle-particle) - VECTORIZED
        dr = self.positions[:, np.newaxis, :] - self.positions[np.newaxis, :, :]
        r = np.sqrt(np.sum(dr**2, axis=2) + epsilon**2)
        np.fill_diagonal(r, 1e10)  # Avoid self-interaction
        
        mass_pairs = self.masses[:, np.newaxis] * self.masses[np.newaxis, :]
        PE_pp = -0.5 * G * np.sum(mass_pairs / r)  # 0.5 to avoid double counting
        
        return KE + PE_BH + PE_pp
    
    def save_snapshot(self, filename):
        """Save current state"""
        snapshot = {
            'positions': self.positions.copy(),
            'velocities': self.velocities.copy(),
            'masses': self.masses.copy(),
            'types': self.types.copy(),
            'M_BH': self.M_BH,
            'time': self.t
        }
        np.savez(filename, **snapshot)
        return snapshot
    
    def run(self, t_end=t_final, save_every=output_interval):
        """Main integration loop with progress tracking"""
        print(f"\n{'='*70}")
        print(f"  Starting N-body simulation")
        print(f"  End time: {t_end/Myr:.1f} Myr")
        print(f"  Output interval: {save_every/Myr:.1f} Myr")
        print(f"  Particles: {self.N}")
        print(f"  Estimated steps: ~{int(t_end/dt_base)}")
        print(f"{'='*70}\n")
        
        n_outputs = 0
        next_output = save_every
        step_count = 0
        last_print_time = pytime.time()
        
        # Initial energy
        E_initial = self.compute_energy()
        
        start_time = pytime.time()
        
        while self.t < t_end:
            # Use FIXED timestep for speed
            dt = dt_base
            
            # Don't overshoot end time or output time
            if self.t + dt > next_output:
                dt = next_output - self.t
            if self.t + dt > t_end:
                dt = t_end - self.t
            
            # Integration step
            self.leapfrog_step(dt)
            step_count += 1
            
            # Progress indicator every 10 seconds
            current_time = pytime.time()
            if current_time - last_print_time > 10:
                progress = (self.t / t_end) * 100
                elapsed = current_time - start_time
                eta = (elapsed / (self.t / t_end) - elapsed) if self.t > 0 else 0
                steps_per_sec = step_count / elapsed if elapsed > 0 else 0
                
                print(f"  Progress: {progress:5.1f}% | "
                      f"t = {self.t/Myr:6.1f} Myr | "
                      f"Step {step_count:6d} | "
                      f"{steps_per_sec:.1f} steps/s | "
                      f"ETA: {eta/60:5.1f} min")
                last_print_time = current_time
            
            # Output snapshot
            if self.t >= next_output or self.t >= t_end:
                E_current = self.compute_energy()
                dE = abs((E_current - E_initial) / E_initial)
                
                print(f"\n  Snapshot {n_outputs}: "
                      f"t = {self.t/Myr:6.1f} Myr | "
                      f"M_BH = {self.M_BH/M_sun:.2e} M_sun | "
                      f"dE/E = {dE:.2e}\n")
                
                # Save snapshot
                filename = f"data/snapshot_{n_outputs:04d}.npz"
                self.save_snapshot(filename)
                self.snapshots.append(filename)
                
                n_outputs += 1
                next_output += save_every
        
        elapsed = pytime.time() - start_time
        print(f"\n{'='*70}")
        print(f"  Simulation completed!")
        print(f"  Total time: {elapsed/60:.1f} minutes ({step_count} steps)")
        print(f"  Average: {step_count/(elapsed/60):.0f} steps/min")
        print(f"  Snapshots saved: {n_outputs}")
        print(f"{'='*70}\n")
        
        return self.snapshots


if __name__ == "__main__":
    # Load initial conditions and run
    print("Loading initial conditions...")
    data = np.load('data/initial_conditions.npz')
    
    initial_data = {
        'positions': data['positions'],
        'velocities': data['velocities'],
        'masses': data['masses'],
        'types': data['particle_type']
    }
    
    # Run simulation
    sim = NBodyIntegrator(initial_data)
    sim.run(t_end=t_final, save_every=output_interval)