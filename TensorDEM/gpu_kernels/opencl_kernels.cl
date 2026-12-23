/**
 * TensorDEM: OpenCL Contact Detection Kernel
 * 
 * Cross-platform GPU implementation compatible with NVIDIA, AMD, and Intel GPUs.
 * Uses cell-linked list for neighbor search and Hertz-Mindlin contact model.
 * 
 * Data layout: Structure of Arrays (SOA) for optimal memory coalescing.
 */

#pragma once

// ============================================================================
// OpenCL Kernel: Build Cell-Linked List
// ============================================================================

__kernel void build_cell_list_kernel(
    __global const float *x,
    __global const float *y,
    __global const float *z,
    __global const int *broken,
    __global const int *is_wall,
    __global int *cell_offsets,
    __global int *cell_counts,
    __global int *particle_in_cell,
    const int n_particles,
    const float cell_size,
    const int n_cells_x,
    const int n_cells_y,
    const int n_cells_z
) {
    int idx = get_global_id(0);
    if (idx >= n_particles) return;
    
    if (broken[idx] || is_wall[idx]) return;
    
    // Calculate cell coordinates
    int cx = convert_int(clamp(x[idx] / cell_size, 0.0f, (float)(n_cells_x - 1)));
    int cy = convert_int(clamp(y[idx] / cell_size, 0.0f, (float)(n_cells_y - 1)));
    int cz = convert_int(clamp(z[idx] / cell_size, 0.0f, (float)(n_cells_z - 1)));
    
    int cell_id = cx + cy * n_cells_x + cz * n_cells_x * n_cells_y;
    
    // Atomic increment to get position in cell
    int pos = atomic_add(&cell_counts[cell_id], 1);
    particle_in_cell[cell_id * 64 + pos] = idx;
}

// ============================================================================
// OpenCL Kernel: Build Neighbor List
// ============================================================================

__kernel void build_neighbor_list_kernel(
    __global const float *x,
    __global const float *y,
    __global const float *z,
    __global const float *radius,
    __global const int *broken,
    __global const int *is_wall,
    __global const int *cell_counts,
    __global const int *particle_in_cell,
    __global int *neighbor_list,
    __global int *neighbor_counts,
    const int n_particles,
    const float cell_size,
    const int n_cells_x,
    const int n_cells_y,
    const int n_cells_z
) {
    int idx = get_global_id(0);
    if (idx >= n_particles) return;
    
    if (broken[idx] || is_wall[idx]) return;
    
    float px = x[idx];
    float py = y[idx];
    float pz = z[idx];
    float r = radius[idx];
    
    int cx = convert_int(clamp(px / cell_size, 0.0f, (float)(n_cells_x - 1)));
    int cy = convert_int(clamp(py / cell_size, 0.0f, (float)(n_cells_y - 1)));
    int cz = convert_int(clamp(pz / cell_size, 0.0f, (float)(n_cells_z - 1)));
    
    int neighbor_count = 0;
    
    // Search 3x3x3 neighborhood
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int ncx = cx + dx;
                int ncy = cy + dy;
                int ncz = cz + dz;
                
                if (ncx < 0 || ncx >= n_cells_x ||
                    ncy < 0 || ncy >= n_cells_y ||
                    ncz < 0 || ncz >= n_cells_z) continue;
                
                int cell_id = ncx + ncy * n_cells_x + ncz * n_cells_x * n_cells_y;
                int count = cell_counts[cell_id];
                
                for (int k = 0; k < count && neighbor_count < 64; k++) {
                    int j = particle_in_cell[cell_id * 64 + k];
                    if (j <= idx) continue;
                    
                    float ddx = x[j] - px;
                    float ddy = y[j] - py;
                    float ddz = z[j] - pz;
                    float dist_sq = ddx*ddx + ddy*ddy + ddz*ddz;
                    float min_dist = r + radius[j];
                    
                    if (dist_sq < min_dist * min_dist) {
                        int pos = atomic_add(&neighbor_counts[idx], 1);
                        if (pos < 64) {
                            neighbor_list[idx * 64 + pos] = j;
                        }
                        neighbor_count++;
                    }
                }
            }
        }
    }
}

// ============================================================================
// OpenCL Kernel: Contact Force Calculation (Hertz-Mindlin)
// ============================================================================

__kernel void calculate_contact_forces_kernel(
    __global const float *x,
    __global const float *y,
    __global const float *z,
    __global const float *vx,
    __global const float *vy,
    __global const float *vz,
    __global const float *radius,
    __global const float *mass,
    __global const int *broken,
    __global const int *is_wall,
    __global const int *neighbor_list,
    __global const int *neighbor_counts,
    __global float *fx,
    __global float *fy,
    __global float *fz,
    __global float *contact_overlap,
    __global float *contact_normal_x,
    __global float *contact_normal_y,
    __global float *contact_normal_z,
    __global int *contact_pid1,
    __global int *contact_pid2,
    const int n_particles,
    const float dt,
    const float damping,
    const float mu
) {
    int idx = get_global_id(0);
    if (idx >= n_particles) return;
    
    if (broken[idx] || is_wall[idx]) return;
    
    int n_neighbors = neighbor_counts[idx];
    
    for (int k = 0; k < n_neighbors && k < 64; k++) {
        int j = neighbor_list[idx * 64 + k];
        
        if (broken[j] || is_wall[j]) continue;
        
        // Relative position
        float dx = x[j] - x[idx];
        float dy = y[j] - y[idx];
        float dz = z[j] - z[idx];
        float dist = sqrt(dx*dx + dy*dy + dz*dz);
        
        if (dist == 0.0f) continue;
        
        float min_dist = radius[idx] + radius[j];
        float overlap = min_dist - dist;
        
        if (overlap <= 0.0f) continue;
        
        // Normal vector
        float nx = dx / dist;
        float ny = dy / dist;
        float nz = dz / dist;
        
        // Relative velocity
        float rel_vx = vx[j] - vx[idx];
        float rel_vy = vy[j] - vy[idx];
        float rel_vz = vz[j] - vz[idx];
        float rel_vn = rel_vx * nx + rel_vy * ny + rel_vz * nz;
        
        // Hertz-Mindlin normal stiffness
        float m = fminf(mass[idx], mass[j]);
        float kn = m * 1000.0f;
        float cn = 2.0f * sqrtf(kn * m) * damping;
        
        // Normal force
        float fn = kn * overlap - cn * rel_vn;
        if (fn < 0.0f) fn = 0.0f;
        
        // Apply normal force
        atomic_add_float(&fx[idx], -fn * nx);
        atomic_add_float(&fy[idx], -fn * ny);
        atomic_add_float(&fz[idx], -fn * nz);
        atomic_add_float(&fx[j], fn * nx);
        atomic_add_float(&fy[j], fn * ny);
        atomic_add_float(&fz[j], fn * nz);
        
        // Tangential force
        float tx = rel_vx - rel_vn * nx;
        float ty = rel_vy - rel_vn * ny;
        float tz = rel_vz - rel_vn * nz;
        float f_t_mag = sqrt(tx*tx + ty*ty + tz*tz);
        
        if (f_t_mag > 1e-10f) {
            tx /= f_t_mag;
            ty /= f_t_mag;
            tz /= f_t_mag;
            
            float kt = kn * 0.5f;
            float f_t = kt * f_t_mag * dt;
            f_t = fminf(f_t, mu * fn);
            
            atomic_add_float(&fx[idx], -f_t * tx);
            atomic_add_float(&fy[idx], -f_t * ty);
            atomic_add_float(&fz[idx], -f_t * tz);
            atomic_add_float(&fx[j], f_t * tx);
            atomic_add_float(&fy[j], f_t * ty);
            atomic_add_float(&fz[j], f_t * tz);
        }
    }
}

// ============================================================================
// OpenCL Kernel: Velocity Verlet Integration
// ============================================================================

__kernel void integrate_kernel(
    __global const float *fx,
    __global const float *fy,
    __global const float *fz,
    __global const float *vx,
    __global const float *vy,
    __global const float *vz,
    __global const float *x,
    __global const float *y,
    __global const float *z,
    __global const float *mass,
    __global const int *is_wall,
    __global const int *broken,
    __global float *new_vx,
    __global float *new_vy,
    __global float *new_vz,
    __global float *new_x,
    __global float *new_y,
    __global float *new_z,
    const int n_particles,
    const float dt
) {
    int idx = get_global_id(0);
    if (idx >= n_particles) return;
    
    if (is_wall[idx] || broken[idx]) {
        new_vx[idx] = vx[idx];
        new_vy[idx] = vy[idx];
        new_vz[idx] = vz[idx];
        new_x[idx] = x[idx];
        new_y[idx] = y[idx];
        new_z[idx] = z[idx];
        return;
    }
    
    float inv_mass = 1.0f / mass[idx];
    
    // Update velocity
    new_vx[idx] = vx[idx] + fx[idx] * inv_mass * dt;
    new_vy[idx] = vy[idx] + fy[idx] * inv_mass * dt;
    new_vz[idx] = vz[idx] + fz[idx] * inv_mass * dt;
    
    // Update position
    new_x[idx] = x[idx] + new_vx[idx] * dt;
    new_y[idx] = y[idx] + new_vy[idx] * dt;
    new_z[idx] = z[idx] + new_vz[idx] * dt;
}
