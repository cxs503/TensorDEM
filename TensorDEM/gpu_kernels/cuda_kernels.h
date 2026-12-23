/**
 * TensorDEM: CUDA Contact Detection Kernel
 * 
 * Implements GPU-accelerated neighbor search (cell-linked list) and 
 * Hertz-Mindlin contact force calculation.
 * 
 * Data layout: Structure of Arrays (SOA) for optimal coalesced memory access.
 */

#ifndef DEM_CUDA_KERNELS_H
#define DEM_CUDA_KERNELS_H

#include <cuda_runtime.h>
#include <math.h>

// ============================================================================
// Constants
// ============================================================================

#define MAX_NEIGHBORS 64
#define CELL_SIZE_FACTOR 2.0  // Cell size = max_radius * CELL_SIZE_FACTOR

// ============================================================================
// Particle Data Structure (SOA layout)
// ============================================================================

struct ParticleData {
    // Position
    float *x;
    float *y;
    float *z;
    
    // Velocity
    float *vx;
    float *vy;
    float *vz;
    
    // Force accumulator
    float *fx;
    float *fy;
    float *fz;
    
    // Particle properties
    float *radius;
    float *mass;
    float *density;
    
    // Flags
    int *is_wall;
    int *broken;
    
    // Cell-linked list
    int *cell_offsets;  // [n_cells + 1]
    int *cell_counts;   // [n_cells]
    int *particle_in_cell;  // [n_particles]
    int *neighbor_list;   // [n_particles * MAX_NEIGHBORS]
    int *neighbor_counts; // [n_particles]
};

// ============================================================================
// Contact Data Structure
// ============================================================================

struct ContactData {
    int *pid1;
    int *pid2;
    float *overlap;
    float *normal_x;
    float *normal_y;
    float *normal_z;
    float *rel_vn;
};

// ============================================================================
// Kernel: Build Cell-Linked List
// ============================================================================

__global__ void build_cell_list_kernel(
    ParticleData particles,
    int n_particles,
    float cell_size,
    int n_cells_x,
    int n_cells_y,
    int n_cells_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;
    
    // Skip broken particles
    if (particles.broken[idx]) return;
    
    // Calculate cell coordinates
    int cx = fminf(fmaxf((int)(particles.x[idx] / cell_size), 0), n_cells_x - 1);
    int cy = fminf(fmaxf((int)(particles.y[idx] / cell_size), 0), n_cells_y - 1);
    int cz = fminf(fmaxf((int)(particles.z[idx] / cell_size), 0), n_cells_z - 1);
    
    int cell_id = cx + cy * n_cells_x + cz * n_cells_x * n_cells_y;
    
    // Atomic increment
    int pos = atomicAdd(&particles.cell_counts[cell_id], 1);
    particles.particle_in_cell[pos] = idx;
}

// ============================================================================
// Kernel: Build Neighbor List (within cell + 26 neighbors)
// ============================================================================

__global__ void build_neighbor_list_kernel(
    ParticleData particles,
    int n_particles,
    float cell_size,
    float search_radius,
    int n_cells_x,
    int n_cells_y,
    int n_cells_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;
    
    if (particles.broken[idx] || particles.is_wall[idx]) return;
    
    // Get particle position
    float px = particles.x[idx];
    float py = particles.y[idx];
    float pz = particles.z[idx];
    float r = particles.radius[idx];
    
    // Calculate cell coordinates
    int cx = fminf(fmaxf((int)(px / cell_size), 0), n_cells_x - 1);
    int cy = fminf(fmaxf((int)(py / cell_size), 0), n_cells_y - 1);
    int cz = fminf(fmaxf((int)(pz / cell_size), 0), n_cells_z - 1);
    
    int neighbor_count = 0;
    
    // Search in 3x3x3 neighborhood of cells
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int ncx = cx + dx;
                int ncy = cy + dy;
                int ncz = cz + dz;
                
                // Boundary check
                if (ncx < 0 || ncx >= n_cells_x ||
                    ncy < 0 || ncy >= n_cells_y ||
                    ncz < 0 || ncz >= n_cells_z) continue;
                
                int cell_id = ncx + ncy * n_cells_x + ncz * n_cells_x * n_cells_y;
                int count = particles.cell_counts[cell_id];
                
                // Iterate over particles in this cell
                for (int k = 0; k < count && neighbor_count < MAX_NEIGHBORS; k++) {
                    int j = particles.particle_in_cell[cell_id * MAX_NEIGHBORS + k];
                    if (j <= idx) continue;  // Avoid duplicates
                    
                    // Quick distance check
                    float ddx = particles.x[j] - px;
                    float ddy = particles.y[j] - py;
                    float ddz = particles.z[j] - pz;
                    float dist_sq = ddx*ddx + ddy*ddy + ddz*ddz;
                    float min_dist = r + particles.radius[j];
                    
                    if (dist_sq < min_dist * min_dist) {
                        // Found a neighbor
                        int pos = atomicAdd(&particles.neighbor_counts[idx], 1);
                        if (pos < MAX_NEIGHBORS) {
                            particles.neighbor_list[idx * MAX_NEIGHBORS + pos] = j;
                        }
                        neighbor_count++;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel: Hertz-Mindlin Contact Force Calculation
// ============================================================================

__global__ void calculate_contact_forces_kernel(
    ParticleData particles,
    ContactData contacts,
    int n_contacts,
    float dt,
    float damping,
    float mu  // friction coefficient
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_contacts) return;
    
    int i = contacts.pid1[idx];
    int j = contacts.pid2[idx];
    
    // Skip if either particle is broken or wall
    if (particles.broken[i] || particles.broken[j] ||
        particles.is_wall[i] || particles.is_wall[j]) return;
    
    // Calculate relative position
    float dx = particles.x[j] - particles.x[i];
    float dy = particles.y[j] - particles.y[i];
    float dz = particles.z[j] - particles.z[i];
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);
    
    if (dist == 0.0f) return;
    
    float min_dist = particles.radius[i] + particles.radius[j];
    float overlap = min_dist - dist;
    
    if (overlap <= 0.0f) return;
    
    // Normal vector
    float nx = dx / dist;
    float ny = dy / dist;
    float nz = dz / dist;
    
    // Relative velocity
    float rel_vx = particles.vx[j] - particles.vx[i];
    float rel_vy = particles.vy[j] - particles.vy[i];
    float rel_vz = particles.vz[j] - particles.vz[i];
    
    // Normal component of relative velocity
    float rel_vn = rel_vx * nx + rel_vy * ny + rel_vz * nz;
    
    // Store contact data
    contacts.overlap[idx] = overlap;
    contacts.normal_x[idx] = nx;
    contacts.normal_y[idx] = ny;
    contacts.normal_z[idx] = nz;
    contacts.rel_vn[idx] = rel_vn;
    
    // Hertz-Mindlin normal stiffness (simplified linear spring)
    float kn = fminf(particles.mass[i], particles.mass[j]) * 1000.0f;
    float cn = 2.0f * sqrtf(kn * fminf(particles.mass[i], particles.mass[j])) * damping;
    
    // Normal force
    float fn = kn * overlap - cn * rel_vn;
    
    if (fn < 0.0f) fn = 0.0f;  // No tension
    
    // Apply normal force (Newton's third law)
    atomicAdd(&particles.fx[i], -fn * nx);
    atomicAdd(&particles.fy[i], -fn * ny);
    atomicAdd(&particles.fz[i], -fn * nz);
    atomicAdd(&particles.fx[j], fn * nx);
    atomicAdd(&particles.fy[j], fn * ny);
    atomicAdd(&particles.fz[j], fn * nz);
    
    // Tangential force (Mindlin)
    float tx = rel_vx - rel_vn * nx;
    float ty = rel_vy - rel_vn * ny;
    float tz = rel_vz - rel_vn * nz;
    float f_t_mag = sqrtf(tx*tx + ty*ty + tz*tz);
    
    if (f_t_mag > 1e-10f) {
        tx /= f_t_mag;
        ty /= f_t_mag;
        tz /= f_t_mag;
        
        float kt = kn * 0.5f;
        float f_t = kt * f_t_mag * dt;
        
        // Coulomb friction limit
        f_t = fminf(f_t, mu * fn);
        
        // Apply tangential force
        atomicAdd(&particles.fx[i], -f_t * tx);
        atomicAdd(&particles.fy[i], -f_t * ty);
        atomicAdd(&particles.fz[i], -f_t * tz);
        atomicAdd(&particles.fx[j], f_t * tx);
        atomicAdd(&particles.fy[j], f_t * ty);
        atomicAdd(&particles.fz[j], f_t * tz);
    }
}

// ============================================================================
// Kernel: Velocity Verlet Integration
// ============================================================================

__global__ void integrate_kernel(
    ParticleData particles,
    int n_particles,
    float dt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;
    
    // Skip walls
    if (particles.is_wall[idx]) return;
    
    // Skip broken particles
    if (particles.broken[idx]) return;
    
    float inv_mass = 1.0f / particles.mass[idx];
    
    // Update velocity: v += f/m * dt
    particles.vx[idx] += particles.fx[idx] * inv_mass * dt;
    particles.vy[idx] += particles.fy[idx] * inv_mass * dt;
    particles.vz[idx] += particles.fz[idx] * inv_mass * dt;
    
    // Update position: x += v * dt
    particles.x[idx] += particles.vx[idx] * dt;
    particles.y[idx] += particles.vy[idx] * dt;
    particles.z[idx] += particles.vz[idx] * dt;
    
    // Reset forces for next step
    particles.fx[idx] = 0.0f;
    particles.fy[idx] = 0.0f;
    particles.fz[idx] = 0.0f;
}

// ============================================================================
// Helper: Find bounding box for cell sizing
// ============================================================================

__global__ void find_bounding_box_kernel(
    ParticleData particles,
    int n_particles,
    float *min_x, float *min_y, float *min_z,
    float *max_x, float *max_y, float *max_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;
    
    if (particles.broken[idx]) return;
    
    // Use atomicMin/atomicMax for float (requires custom implementation)
    // Simplified: just write, will be reduced in host code
    if (idx == 0) {
        *min_x = particles.x[0];
        *min_y = particles.y[0];
        *min_z = particles.z[0];
        *max_x = particles.x[0];
        *max_y = particles.y[0];
        *max_z = particles.z[0];
    }
}

#endif // DEM_CUDA_KERNELS_H
