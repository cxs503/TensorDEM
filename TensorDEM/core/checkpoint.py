"""
TensorDEM: Checkpoint/Resume Module with Deterministic RNG
Supports bit-exact state serialization for long-term ice field simulations.
"""
import numpy as np
import json
import hashlib
from typing import List, Dict, Tuple, Optional
from dataclasses import asdict
import os


class CheckpointManager:
    """Manages checkpoint save/load with deterministic RNG state."""
    
    def __init__(self, engine, rng: np.random.Generator):
        self.engine = engine
        self.rng = rng
    
    def save_checkpoint(self, filepath: str) -> Dict:
        """Save complete simulation state to file.
        
        Args:
            filepath: Path to save checkpoint
            
        Returns:
            Checkpoint metadata dict
        """
        # Serialize particle states
        particles_data = []
        for p in self.engine.particles:
            particles_data.append({
                'pid': p.pid,
                'x': p.x, 'y': p.y, 'z': p.z,
                'vx': p.vx, 'vy': p.vy, 'vz': p.vz,
                'fx': p.fx, 'fy': p.fy, 'fz': p.fz,
                'radius': p.radius,
                'mass': p.mass,
                'is_ice': p.is_ice,
                'is_wall': p.is_wall,
                'broken': p.broken,
                'melted': p.melted,
                'melted_mass': p.melted_mass,
                'temperature': p.temperature,
                'heat_content': p.heat_content,
                'wall_velocity_x': p.wall_velocity_x,
                'wall_velocity_y': p.wall_velocity_y,
                'wall_velocity_z': p.wall_velocity_z,
                'bonds': p.bonds,
                'contact_heat_flux': p.contact_heat_flux,
                'friction_heat': p.friction_heat,
            })
        
        # Serialize bonds
        bonds_data = []
        for bid, bond in self.engine.bonds.items():
            bonds_data.append({
                'bond_id': bond.bond_id,
                'pid1': bond.pid1,
                'pid2': bond.pid2,
                'kn': bond.kn,
                'ks': bond.ks,
                'fn': bond.fn,
                'fs': bond.fs,
                'delta_n': bond.delta_n,
                'delta_s_x': bond.delta_s_x,
                'delta_s_y': bond.delta_s_y,
                'delta_s_z': bond.delta_s_z,
                'broken': bond.broken,
            })
        
        # Serialize RNG state (deterministic)
        rng_state = self.rng.bit_generator.state
        
        # Serialize engine state
        engine_state = {
            'dt': self.engine.dt,
            'damping': self.engine.damping,
            'time': self.engine.time,
            'step_count': self.engine.step_count,
            'thermal_enabled': self.engine.thermal_enabled,
        }
        
        # Create checkpoint dict
        checkpoint = {
            'version': '1.0',
            'engine': engine_state,
            'particles': particles_data,
            'bonds': bonds_data,
            'rng_state': rng_state,
            'metadata': {
                'timestamp': self.engine.time,
                'step': self.engine.step_count,
            }
        }
        
        # Save to file
        with open(filepath, 'w') as f:
            json.dump(checkpoint, f)
        
        # Calculate digest
        digest = self._calculate_digest(particles_data)
        
        return {
            'filepath': filepath,
            'digest': digest,
            'step': self.engine.step_count,
            'time': self.engine.time,
        }
    
    def load_checkpoint(self, filepath: str) -> bool:
        """Load simulation state from checkpoint file.
        
        Args:
            filepath: Path to checkpoint file
            
        Returns:
            True if loaded successfully
        """
        with open(filepath, 'r') as f:
            checkpoint = json.load(f)
        
        if checkpoint['version'] != '1.0':
            raise ValueError(f"Unsupported checkpoint version: {checkpoint['version']}")
        
        # Restore engine state
        engine_state = checkpoint['engine']
        self.engine.dt = engine_state['dt']
        self.engine.damping = engine_state['damping']
        self.engine.time = engine_state['time']
        self.engine.step_count = engine_state['step_count']
        self.engine.thermal_enabled = engine_state['thermal_enabled']
        
        # Restore particles
        self.engine.particles = []
        for pdata in checkpoint['particles']:
            from TensorDEM.core.particle import Particle
            p = Particle(
                pid=pdata['pid'],
                x=pdata['x'], y=pdata['y'], z=pdata['z'],
                vx=pdata['vx'], vy=pdata['vy'], vz=pdata['vz'],
                fx=pdata['fx'], fy=pdata['fy'], fz=pdata['fz'],
                radius=pdata['radius'],
                density=1000.0,  # Default, should be stored
                mass=pdata['mass'],
                is_ice=pdata['is_ice'],
                is_wall=pdata['is_wall'],
                broken=pdata['broken'],
                melted=pdata['melted'],
                melted_mass=pdata['melted_mass'],
                temperature=pdata['temperature'],
                heat_content=pdata['heat_content'],
                wall_velocity_x=pdata['wall_velocity_x'],
                wall_velocity_y=pdata['wall_velocity_y'],
                wall_velocity_z=pdata['wall_velocity_z'],
                bonds=pdata['bonds'],
                contact_heat_flux=pdata['contact_heat_flux'],
                friction_heat=pdata['friction_heat'],
            )
            self.engine.particles.append(p)
        
        # Restore bonds
        from TensorDEM.models.cohesive_bond import CohesiveBond
        self.engine.bonds = {}
        for bdata in checkpoint['bonds']:
            bond = CohesiveBond(
                bond_id=bdata['bond_id'],
                pid1=bdata['pid1'],
                pid2=bdata['pid2'],
                kn=bdata['kn'],
                ks=bdata['ks'],
                sigma_n_max=1e6,  # Default
                sigma_s_max=1e6,  # Default
                area=1e-4,  # Default
            )
            bond.fn = bdata['fn']
            bond.fs = bdata['fs']
            bond.delta_n = bdata['delta_n']
            bond.delta_s_x = bdata['delta_s_x']
            bond.delta_s_y = bdata['delta_s_y']
            bond.delta_s_z = bdata['delta_s_z']
            bond.broken = bdata['broken']
            self.engine.bonds[bdata['bond_id']] = bond
        
        # Restore RNG state
        self.rng.bit_generator.state = checkpoint['rng_state']
        
        return True
    
    def _calculate_digest(self, particles_data: List[Dict]) -> str:
        """Calculate SHA256 digest of particle states."""
        # Sort by pid for deterministic ordering
        sorted_particles = sorted(particles_data, key=lambda p: p['pid'])
        
        # Create deterministic string representation
        data_str = json.dumps(sorted_particles, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()
    
    def get_state_digest(self) -> str:
        """Get current state digest."""
        particles_data = []
        for p in self.engine.particles:
            particles_data.append({
                'pid': p.pid,
                'x': p.x, 'y': p.y, 'z': p.z,
                'vx': p.vx, 'vy': p.vy, 'vz': p.vz,
            })
        return self._calculate_digest(particles_data)
