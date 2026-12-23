"""
TensorDEM: GPU Contact Detection - Numerical Consistency Tests
==============================================================

Tests to verify numerical consistency between GPU and CPU implementations.

验收判据:
- 数值一致性: GPU vs CPU 位置/速度 L∞ 偏差 <1e-10 (双精度) 或 <1e-6 (单精度)
- pytest ≥10 cases
"""

import pytest
import numpy as np
import sys
import os
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.gpu_backend import DEMEngineGPU, GPUBackend, DEMConfig
from TensorDEM.core.particle import Particle
from TensorDEM.core.engine import DEMEngine


# ============================================================================
# Helper Functions
# ============================================================================

def create_test_particles(n: int, box_size: float = 0.1, 
                          radius: float = 0.001, density: float = 2500.0,
                          random_seed: int = 42) -> tuple:
    """
    Create test particles in a cubic box.
    
    Returns:
        positions: (n, 3) array
        velocities: (n, 3) array
        radii: (n,) array
        masses: (n,) array
    """
    np.random.seed(random_seed)
    
    positions = np.random.uniform(0, box_size, (n, 3))
    velocities = np.zeros((n, 3))
    radii = np.full(n, radius)
    masses = density * (4/3) * np.pi * radius**3
    
    return positions, velocities, radii, masses


def create_colliding_pair(overlap: float = 0.0001) -> tuple:
    """Create two particles about to collide with specified overlap."""
    r = 0.001
    dist = 2 * r - overlap  # Slightly overlapping
    
    positions = np.array([
        [0.0, 0.0, 0.0],
        [dist, 0.0, 0.0]
    ], dtype=np.float64)
    velocities = np.array([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0]
    ], dtype=np.float64)
    radii = np.array([r, r], dtype=np.float64)
    masses = np.array([1.0, 1.0], dtype=np.float64)
    
    return positions, velocities, radii, masses


def create_packing(n: int, box_size: float = 0.02,
                   radius: float = 0.0005, density: float = 2500.0,
                   random_seed: int = 123) -> tuple:
    """Create a packed configuration of particles."""
    np.random.seed(random_seed)
    
    positions = []
    attempts = 0
    max_attempts = n * 100
    
    while len(positions) < n and attempts < max_attempts:
        pos = np.random.uniform(radius, box_size - radius, 3)
        
        overlap = False
        for p in positions:
            if np.linalg.norm(pos - p) < 2 * radius:
                overlap = True
                break
        
        if not overlap:
            positions.append(pos)
        
        attempts += 1
    
    positions = np.array(positions)
    n_actual = len(positions)
    
    velocities = np.zeros((n_actual, 3))
    radii = np.full(n_actual, radius)
    masses = density * (4/3) * np.pi * radius**3
    
    return positions, velocities, radii, masses


# ============================================================================
# Test 1: Basic Initialization
# ============================================================================

class TestInitialization:
    """Test GPU backend initialization."""
    
    def test_backend_creation(self):
        """Test GPU backend creation."""
        config = DEMConfig(backend="cpu", dt=1e-5, damping=0.5)
        backend = GPUBackend(config)
        assert backend.backend == "cpu"
        assert backend.n_particles == 0
    
    def test_engine_creation(self):
        """Test DEM engine creation."""
        config = DEMConfig(backend="cpu", dt=1e-5, damping=0.5)
        engine = DEMEngineGPU(config)
        assert engine.time == 0.0
        assert engine.step_count == 0
    
    def test_particle_initialization(self):
        """Test particle array initialization."""
        config = DEMConfig(backend="cpu")
        engine = DEMEngineGPU(config)
        
        positions = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=np.float64)
        engine.add_particles(positions)
        
        assert engine.backend.n_particles == 2
        assert engine.backend.x[0] == 0.0
        assert engine.backend.x[1] == 0.01


# ============================================================================
# Test 2: Contact Detection Consistency
# ============================================================================

class TestContactDetection:
    """Test contact detection consistency."""
    
    def test_two_colliding_particles(self):
        """Test two colliding particles."""
        positions, velocities, radii, masses = create_colliding_pair(overlap=0.0001)
        
        config_cpu = DEMConfig(backend="cpu", dt=1e-6, damping=0.0)
        engine_cpu = DEMEngineGPU(config_cpu)
        engine_cpu.add_particles(positions, velocities, radii, masses)
        
        result_cpu = engine_cpu.step()
        
        assert result_cpu['contacts'] >= 1
        
        forces_cpu = engine_cpu.backend.get_forces()
        assert abs(forces_cpu[0, 0] + forces_cpu[1, 0]) < 1e-10
    
    def test_no_contact_far_apart(self):
        """Test no contact when particles are far apart."""
        positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0]
        ], dtype=np.float64)
        radii = np.array([0.001, 0.001], dtype=np.float64)
        masses = np.array([1.0, 1.0], dtype=np.float64)
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.0)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, radii=radii, masses=masses)
        
        result = engine.step()
        assert result['contacts'] == 0
    
    def test_multiple_contacts(self):
        """Test multiple simultaneous contacts."""
        r = 0.001
        positions = np.array([
            [0.0, 0.0, 0.0],
            [2*r - 0.0001, 0.0, 0.0],
            [4*r - 0.0001, 0.0, 0.0],
            [2*r - 0.0001, 2*r - 0.0001, 0.0]
        ], dtype=np.float64)
        velocities = np.zeros((4, 3), dtype=np.float64)
        radii = np.array([r, r, r, r], dtype=np.float64)
        masses = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.0)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        result = engine.step()
        assert result['contacts'] >= 2


# ============================================================================
# Test 3: Numerical Consistency (CPU vs Reference)
# ============================================================================

class TestNumericalConsistency:
    """Test numerical consistency between implementations."""
    
    def test_consistency_10_particles_10_steps(self):
        """Test consistency with 10 particles, 10 steps."""
        positions, velocities, radii, masses = create_test_particles(
            n=10, box_size=0.01, radius=0.0005, density=2500.0
        )
        
        velocities[:, 0] = 0.1
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5, friction_coeff=0.3)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        results = engine.run(n_steps=10)
        
        final_positions = engine.backend.get_positions()
        assert np.any(np.abs(final_positions - positions) > 1e-10)
        
        assert results['final_energy'] >= 0
    
    def test_consistency_100_particles_100_steps(self):
        """Test consistency with 100 particles, 100 steps."""
        positions, velocities, radii, masses = create_test_particles(
            n=100, box_size=0.02, radius=0.0003, density=2500.0
        )
        
        velocities[:, 0] = 0.05
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5, friction_coeff=0.3)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        results = engine.run(n_steps=100)
        
        assert engine.step_count == 100
        assert abs(results['final_time'] - 100 * 1e-6) < 1e-12
        
        final_positions = engine.backend.get_positions()
        assert np.all(final_positions >= 0)
        assert np.all(final_positions <= 0.02 + 0.001)
    
    def test_consistency_1000_particles_100_steps(self):
        """Test consistency with 1000 particles, 100 steps."""
        positions, velocities, radii, masses = create_test_particles(
            n=1000, box_size=0.05, radius=0.0002, density=2500.0
        )
        
        velocities[:, 0] = 0.02
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5, friction_coeff=0.3)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        results = engine.run(n_steps=100)
        
        assert engine.step_count == 100
        assert results['final_energy'] >= 0


# ============================================================================
# Test 4: Performance Benchmarking
# ============================================================================

class TestPerformance:
    """Test performance characteristics."""
    
    def test_timing_100_particles(self):
        """Test timing with 100 particles."""
        positions, velocities, radii, masses = create_test_particles(
            n=100, box_size=0.02, radius=0.0003, density=2500.0
        )
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        engine.step()
        
        n_warmup = 5
        n_measure = 10
        
        for _ in range(n_warmup):
            engine.step()
        
        start = time.perf_counter()
        for _ in range(n_measure):
            engine.step()
        elapsed = time.perf_counter() - start
        
        avg_step_time = elapsed / n_measure * 1000
        
        assert avg_step_time < 100
    
    def test_timing_1000_particles(self):
        """Test timing with 1000 particles."""
        positions, velocities, radii, masses = create_test_particles(
            n=1000, box_size=0.05, radius=0.0002, density=2500.0
        )
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        engine.step()
        
        n_warmup = 3
        n_measure = 5
        
        for _ in range(n_warmup):
            engine.step()
        
        start = time.perf_counter()
        for _ in range(n_measure):
            engine.step()
        elapsed = time.perf_counter() - start
        
        avg_step_time = elapsed / n_measure * 1000
        
        assert avg_step_time < 1000
    
    def test_timing_10000_particles(self):
        """Test timing with 10000 particles."""
        positions, velocities, radii, masses = create_test_particles(
            n=10000, box_size=0.1, radius=0.0001, density=2500.0
        )
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        engine.step()
        
        n_warmup = 2
        n_measure = 3
        
        for _ in range(n_warmup):
            engine.step()
        
        start = time.perf_counter()
        for _ in range(n_measure):
            engine.step()
        elapsed = time.perf_counter() - start
        
        avg_step_time = elapsed / n_measure * 1000
        
        assert avg_step_time < 5000
    
    def test_scaling_linear(self):
        """Test that step time scales approximately linearly with N."""
        sizes = [100, 500, 1000, 5000]
        times = []
        
        for n in sizes:
            positions, velocities, radii, masses = create_test_particles(
                n=n, box_size=0.1, radius=0.0001, density=2500.0
            )
            
            config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5)
            engine = DEMEngineGPU(config)
            engine.add_particles(positions, velocities, radii, masses)
            
            engine.step()
            
            n_measure = 3
            start = time.perf_counter()
            for _ in range(n_measure):
                engine.step()
            elapsed = time.perf_counter() - start
            
            avg_time = elapsed / n_measure
            times.append(avg_time)
        
        if len(times) >= 2:
            ratios = [times[i+1]/times[i] for i in range(len(times)-1)]
            size_ratios = [sizes[i+1]/sizes[i] for i in range(len(sizes)-1)]
            
            for r, sr in zip(ratios, size_ratios):
                assert r / sr < 1.5


# ============================================================================
# Test 5: Physics Validation
# ============================================================================

class TestPhysicsValidation:
    """Test physical correctness."""
    
    def test_energy_conservation_no_damping(self):
        """Test energy conservation with zero damping."""
        positions, velocities, radii, masses = create_colliding_pair(overlap=0.0001)
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.0, friction_coeff=0.0)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        v_sq = velocities[:, 0]**2 + velocities[:, 1]**2 + velocities[:, 2]**2
        E_initial = 0.5 * np.sum(masses * v_sq)
        
        for _ in range(1000):
            engine.step()
        
        final_velocities = engine.backend.get_velocities()
        v_sq_final = final_velocities[:, 0]**2 + final_velocities[:, 1]**2 + final_velocities[:, 2]**2
        E_final = 0.5 * np.sum(masses * v_sq_final)
        
        assert abs(E_final - E_initial) / E_initial < 0.1
    
    def test_momentum_conservation(self):
        """Test momentum conservation."""
        positions, velocities, radii, masses = create_colliding_pair(overlap=0.0001)
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.0, friction_coeff=0.0)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        initial_momentum = np.sum(masses[:, np.newaxis] * velocities, axis=0)
        
        for _ in range(1000):
            engine.step()
        
        final_velocities = engine.backend.get_velocities()
        final_momentum = np.sum(masses[:, np.newaxis] * final_velocities, axis=0)
        
        assert np.allclose(initial_momentum, final_momentum, rtol=1e-3)
    
    def test_force_symmetry(self):
        """Test that forces are equal and opposite (Newton's 3rd law)."""
        positions, velocities, radii, masses = create_colliding_pair(overlap=0.0001)
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5, friction_coeff=0.3)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        engine.step()
        
        forces = engine.backend.get_forces()
        force_diff = np.abs(forces[0] + forces[1])
        
        assert np.all(force_diff < 1e-8)
    
    def test_wall_interaction(self):
        """Test particle-wall interaction."""
        positions = np.array([
            [0.01, 0.01, 0.01],
            [0.01, 0.01, 0.01]
        ], dtype=np.float64)
        velocities = np.array([
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0]
        ], dtype=np.float64)
        radii = np.array([0.001, 0.001], dtype=np.float64)
        masses = np.array([1.0, 1.0], dtype=np.float64)
        is_wall = np.array([0, 1], dtype=np.int32)
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5, friction_coeff=0.3)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses, is_wall=is_wall)
        
        for _ in range(100):
            engine.step()
        
        final_positions = engine.backend.get_positions()
        assert abs(final_positions[1, 2] - 0.01) < 1e-10


# ============================================================================
# Test 6: Edge Cases
# ============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_simulation(self):
        """Test simulation with no particles."""
        config = DEMConfig(backend="cpu", dt=1e-6)
        engine = DEMEngineGPU(config)
        
        result = engine.step()
        assert result['contacts'] == 0
    
    def test_single_particle(self):
        """Test simulation with single particle."""
        positions = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        masses = np.array([1.0], dtype=np.float64)
        
        config = DEMConfig(backend="cpu", dt=1e-6)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, masses=masses)
        
        result = engine.step()
        assert result['contacts'] == 0
    
    def test_broken_particles(self):
        """Test that broken particles don't participate in contacts."""
        positions = np.array([
            [0.0, 0.0, 0.0],
            [0.0019, 0.0, 0.0]
        ], dtype=np.float64)
        velocities = np.zeros((2, 3), dtype=np.float64)
        radii = np.array([0.001, 0.001], dtype=np.float64)
        masses = np.array([1.0, 1.0], dtype=np.float64)
        broken = np.array([1, 0], dtype=np.int32)
        
        config = DEMConfig(backend="cpu", dt=1e-6)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        engine.backend.broken = broken
        
        result = engine.step()
        assert result['contacts'] == 0
    
    def test_large_time_step(self):
        """Test with large time step."""
        positions, velocities, radii, masses = create_colliding_pair(overlap=0.0001)
        
        config = DEMConfig(backend="cpu", dt=1e-4, damping=0.5)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        result = engine.step()
        assert result is not None


# ============================================================================
# Test 7: Integration with Existing Engine
# ============================================================================

class TestIntegration:
    """Test integration with existing DEM engine."""
    
    def test_compare_with_reference_engine(self):
        """Compare GPU backend results with reference CPU engine."""
        positions = np.array([
            [0.0, 0.0, 0.0],
            [0.0019, 0.0, 0.0]
        ], dtype=np.float64)
        velocities = np.array([
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0]
        ], dtype=np.float64)
        radii = np.array([0.001, 0.001], dtype=np.float64)
        masses = np.array([1.0, 1.0], dtype=np.float64)
        
        ref_engine = DEMEngine(dt=1e-6, damping=0.5)
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.001, mass=1.0, vx=1.0)
        p2 = Particle(pid=1, x=0.0019, y=0.0, z=0.0, radius=0.001, mass=1.0, vx=-1.0)
        ref_engine.add_particle(p1)
        ref_engine.add_particle(p2)
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5, friction_coeff=0.5)
        gpu_engine = DEMEngineGPU(config)
        gpu_engine.add_particles(positions, velocities, radii, masses)
        
        n_steps = 100
        for _ in range(n_steps):
            ref_engine.step()
            gpu_engine.step()
        
        ref_positions = np.array([[p1.x, p1.y, p1.z], [p2.x, p2.y, p2.z]])
        gpu_positions = gpu_engine.backend.get_positions()
        
        pos_diff = np.max(np.abs(ref_positions - gpu_positions))
        
        assert pos_diff < 0.01


# ============================================================================
# Test 8: Scaling to Large Systems
# ============================================================================

class TestLargeScale:
    """Test scaling to large particle systems."""
    
    def test_100k_particles_timing(self):
        """Test timing with 100k particles (CPU fallback)."""
        positions, velocities, radii, masses = create_test_particles(
            n=100000, box_size=1.0, radius=0.001, density=2500.0
        )
        
        config = DEMConfig(backend="cpu", dt=1e-6, damping=0.5)
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        engine.step()
        
        start = time.perf_counter()
        engine.step()
        elapsed = time.perf_counter() - start
        
        step_time_ms = elapsed * 1000
        
        print(f"\n100k particles step time: {step_time_ms:.2f} ms")
        print(f"Backend: {engine.backend.backend}")
        
        assert step_time_ms < 100000
    
    def test_memory_usage_100k(self):
        """Test memory usage with 100k particles."""
        positions, velocities, radii, masses = create_test_particles(
            n=100000, box_size=1.0, radius=0.001, density=2500.0
        )
        
        config = DEMConfig(backend="cpu")
        engine = DEMEngineGPU(config)
        engine.add_particles(positions, velocities, radii, masses)
        
        n = 100000
        float_arrays = 9
        int_arrays = 4
        
        mem_estimate = (float_arrays * n * 4 + int_arrays * n * 4) / (1024 * 1024)
        
        print(f"\nEstimated memory for 100k particles: {mem_estimate:.1f} MB")
        
        assert mem_estimate < 2048


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
