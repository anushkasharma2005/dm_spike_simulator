"""
Barnes-Hut Tree Algorithm for Fast N-body Gravity
O(N log N) force calculation using octree spatial decomposition

Reference: Barnes & Hut (1986), Nature 324, 446
"""

import numpy as np
from config import G, epsilon

class OctreeNode:
    """
    Node in the Barnes-Hut octree
    Each node represents a cubic region of space
    """
    
    def __init__(self, center, size):
        """
        Initialize octree node
        
        Parameters:
        -----------
        center : array (3,)
            Center coordinates of this cube
        size : float
            Side length of this cube
        """
        self.center = np.array(center, dtype=np.float64)
        self.size = size
        
        # Physical properties (computed after inserting particles)
        self.total_mass = 0.0
        self.center_of_mass = np.zeros(3, dtype=np.float64)
        self.mass_quad_moment = np.zeros((3, 3), dtype=np.float64)
        
        # Tree structure
        self.children = [None] * 8  # 8 octants
        self.is_leaf = True
        self.particle_indices = []  # Only used for leaf nodes
        
    def get_octant(self, pos):
        """
        Determine which octant (0-7) a position falls into
        
        Octant numbering:
        0: (-,-,-), 1: (+,-,-), 2: (-,+,-), 3: (+,+,-)
        4: (-,-,+), 5: (+,-,+), 6: (-,+,+), 7: (+,+,+)
        """
        octant = 0
        if pos[0] > self.center[0]: octant |= 1
        if pos[1] > self.center[1]: octant |= 2
        if pos[2] > self.center[2]: octant |= 4
        return octant
    
    def get_child_center(self, octant):
        """Get center coordinates of child octant"""
        offset = self.size / 4.0
        dx = offset if (octant & 1) else -offset
        dy = offset if (octant & 2) else -offset
        dz = offset if (octant & 4) else -offset
        return self.center + np.array([dx, dy, dz])
    
    def compute_force(self, pos, theta=0.5):
        """
        Compute gravitational force on a particle at position pos
        using Barnes-Hut approximation
        
        Parameters:
        -----------
        pos : array (3,)
            Position where force is evaluated
        theta : float
            Opening angle criterion (default 0.5)
            Smaller theta = more accurate but slower
        
        Returns:
        --------
        acc : array (3,)
            Gravitational acceleration
        """
        if self.total_mass == 0:
            return np.zeros(3)
        
        # Vector from evaluation point to center of mass
        r_vec = self.center_of_mass - pos
        r_mag = np.linalg.norm(r_vec)
        
        # Avoid self-interaction
        if r_mag < 1e-10:
            return np.zeros(3)
        
        # Opening angle criterion: s/d < theta
        # s = size of node, d = distance to node
        if self.is_leaf or (self.size / r_mag < theta):
            # Use this node as single mass (monopole approximation)
            r_mag = np.maximum(r_mag, epsilon)
            acc = G * self.total_mass * r_vec / r_mag**3
            return acc
        else:
            # Node too close - recurse into children
            acc = np.zeros(3)
            for child in self.children:
                if child is not None:
                    acc += child.compute_force(pos, theta)
            return acc


class BarnesHutTree:
    """
    Barnes-Hut octree for fast N-body force calculation
    """
    
    def __init__(self, positions, masses, theta=0.5):
        """
        Build Barnes-Hut tree from particle data
        
        Parameters:
        -----------
        positions : array (N, 3)
            Particle positions
        masses : array (N,)
            Particle masses
        theta : float
            Opening angle parameter (default 0.5)
        """
        self.positions = positions
        self.masses = masses
        self.N = len(positions)
        self.theta = theta
        
        # Determine bounding box
        self._compute_bounds()
        
        # Build tree
        print(f"    Building octree for {self.N} particles...")
        self.root = OctreeNode(self.tree_center, self.tree_size)
        self._build_tree()
    
    def _compute_bounds(self):
        """Compute bounding box for all particles"""
        mins = np.min(self.positions, axis=0)
        maxs = np.max(self.positions, axis=0)
        
        # Center and size of bounding cube
        self.tree_center = (mins + maxs) / 2.0
        
        # Make cube slightly larger to avoid boundary issues
        size = np.max(maxs - mins) * 1.1
        self.tree_size = size
    
    def _build_tree(self):
        """Insert all particles into tree"""
        for i in range(self.N):
            self._insert_recursive(self.root, i, self.positions[i], self.masses[i])
            if self.N > 10000 and (i+1) % 5000 == 0:
                print(f"      Progress: {i+1}/{self.N}", end='\r')
        if self.N > 10000:
            print(f"      Progress: {self.N}/{self.N}   ")
    
    def _insert_recursive(self, node, idx, pos, mass):
        """
        Recursively insert particle into tree
        Fixed version that properly handles subdivision
        """
        # Update node's mass properties
        old_total_mass = node.total_mass
        node.total_mass += mass
        
        if old_total_mass == 0:
            node.center_of_mass = pos.copy()
        else:
            node.center_of_mass = (node.center_of_mass * old_total_mass + pos * mass) / node.total_mass
        
        if node.is_leaf:
            if len(node.particle_indices) == 0:
                # Empty leaf - just add particle
                node.particle_indices.append(idx)
            else:
                # Leaf has particle - need to subdivide
                # Store old particle info BEFORE clearing
                old_idx = node.particle_indices[0]
                old_pos = self.positions[old_idx]
                old_mass = self.masses[old_idx]
                
                # Convert to internal node
                node.is_leaf = False
                node.particle_indices = []
                
                # Re-insert old particle
                octant_old = node.get_octant(old_pos)
                if node.children[octant_old] is None:
                    child_center = node.get_child_center(octant_old)
                    node.children[octant_old] = OctreeNode(child_center, node.size / 2.0)
                self._insert_recursive(node.children[octant_old], old_idx, old_pos, old_mass)
                
                # Insert new particle
                octant_new = node.get_octant(pos)
                if node.children[octant_new] is None:
                    child_center = node.get_child_center(octant_new)
                    node.children[octant_new] = OctreeNode(child_center, node.size / 2.0)
                self._insert_recursive(node.children[octant_new], idx, pos, mass)
        else:
            # Internal node - recurse to appropriate child
            octant = node.get_octant(pos)
            if node.children[octant] is None:
                child_center = node.get_child_center(octant)
                node.children[octant] = OctreeNode(child_center, node.size / 2.0)
            self._insert_recursive(node.children[octant], idx, pos, mass)
    
    def compute_accelerations(self):
        """
        Compute gravitational accelerations for all particles
        
        Returns:
        --------
        accelerations : array (N, 3)
            Gravitational acceleration for each particle
        """
        accelerations = np.zeros_like(self.positions)
        
        for i in range(self.N):
            accelerations[i] = self.root.compute_force(self.positions[i], self.theta)
        
        return accelerations
    
    def count_nodes(self):
        """Count total nodes in tree (for diagnostics)"""
        def count_recursive(node):
            if node is None:
                return 0
            count = 1
            for child in node.children:
                count += count_recursive(child)
            return count
        
        return count_recursive(self.root)
    
    def get_max_depth(self):
        """Get maximum depth of tree (for diagnostics)"""
        def depth_recursive(node):
            if node is None or node.is_leaf:
                return 0
            max_child_depth = 0
            for child in node.children:
                if child is not None:
                    max_child_depth = max(max_child_depth, depth_recursive(child))
            return 1 + max_child_depth
        
        return depth_recursive(self.root)


def compute_accelerations_barnes_hut(positions, masses, M_BH, theta=0.5):
    """
    Compute gravitational accelerations using Barnes-Hut algorithm
    
    Parameters:
    -----------
    positions : array (N, 3)
        Particle positions
    masses : array (N,)
        Particle masses
    M_BH : float
        Black hole mass
    theta : float
        Opening angle parameter (default 0.5)
        Smaller = more accurate but slower
        Typical values: 0.3-0.7
    
    Returns:
    --------
    accelerations : array (N, 3)
        Total gravitational acceleration for each particle
    """
    N = len(positions)
    
    # 1. Black hole acceleration (direct)
    r_BH = np.linalg.norm(positions, axis=1, keepdims=True)
    r_BH = np.maximum(r_BH, epsilon)
    acc_BH = -G * M_BH * positions / r_BH**3
    
    # 2. Particle-particle using Barnes-Hut tree
    tree = BarnesHutTree(positions, masses, theta=theta)
    acc_pp = tree.compute_accelerations()
    
    return acc_BH + acc_pp, tree
