/**
 * TensorDEM: CPU Parallel Contact Detection (OpenMP)
 * 
 * Multi-threaded CPU implementation using OpenMP for parallel contact detection
 * and force calculation. Serves as fallback when GPU is unavailable.
 * 
 * Data layout: Structure of Arrays (SOA) for cache efficiency.
 */

#ifndef DEM_CPU_KERNELS_H
#define DEM_CPU_KERNELS_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <omp.h>

namespace TensorDEM {
namespace CPU {

// ============================================================================
// Particle Data (SOA layout)
// ============================================================================

struct ParticleData {
    std::vector<float> x, y, z;
    std::vector<float> vx, vy, vz;
    std::vector<float> fx, fy, fz;
    std::vector<float> radius;
    std::vector<float> mass;
    std::vector<int> is_wall;
    std::vector<int> broken;
    
    // Cell-linked list
    std::vector<int> cell_offsets;
    std::vector<int> cell_counts;
    std::vector<int> particle_in_cell;
    
    // Neighbor list
    std::vector<int> neighbor_list;  // [n_particles * MAX_NEIGHBORS]
    std::vector<int> neighbor_counts;
    
    int n_particles;
    float cell_size;
    int n_cells_x, n_cells_y, n_cells_z;
    
    static constexpr int MAX_NEIGHBORS = 64;
    
    ParticleData() : n_particles(0), cell_size(0.0f),
                     n_cells_x(0), n_cells_y(0), n_cells_z(0) {}
    
    void resize(int n) {
        n_particles = n;
        x.resize(n, 0.0f);
        y.resize(n, 0.0f);
        z.resize(n, 0.0f);
        vx.resize(n, 0.0f);
        vy.resize(n, 0.0f);
        vz.resize(n, 0.0f);
        fx.resize(n, 0.0f);
        fy.resize(n, 0.0f);
        fz.resize(n, 0.0f);
        radius.resize(n, 1.0f);
        mass.resize(n, 1.0f);
        is_wall.resize(n, 0);
        broken.resize(n, 0);
        neighbor_counts.resize(n, 0);
        neighbor_list.resize(n * MAX_NEIGHBORS, 0);
    }
};

// ============================================================================
// Contact Data
// ============================================================================

struct ContactData {
    std::vector<int> pid1, pid2;
    std::vector<float> overlap, normal_x, normal_y, normal_z, rel_vn;
};

// ============================================================================
// Build Cell-Linked List
// ============================================================================

inline void build_cell_list(ParticleData& data) {
    int n = data.n_particles;
    if (n == 0) return;
    
    // Find bounding box
    float min_x = data.x[0], max_x = data.x[0];
    float min_y = data.y[0], max_y = data.y[0];
    float min_z = data.z[0], max_z = data.z[0];
    
    for (int i = 0; i < n; i++) {
        if (data.broken[i]) continue;
        min_x = std::min(min_x, data.x[i]);
        max_x = std::max(max_x, data.x[i]);
        min_y = std::min(min_y, data.y[i]);
        max_y = std::max(max_y, data.y[i]);
        min_z = std::min(min_z, data.z[i]);
        max_z = std::max(max_z, data.z[i]);
    }
    
    // Calculate cell size and dimensions
    float max_radius = 0.0f;
    for (int i = 0; i < n; i++) {
        max_radius = std::max(max_radius, data.radius[i]);
    }
    data.cell_size = max_radius * 2.0f;  // CELL_SIZE_FACTOR = 2.0
    
    float dx = max_x - min_x;
    float dy = max_y - min_y;
    float dz = max_z - min_z;
    
    data.n_cells_x = std::max(1, (int)std::ceil(dx / data.cell_size));
    data.n_cells_y = std::max(1, (int)std::ceil(dy / data.cell_size));
    data.n_cells_z = std::max(1, (int)std::ceil(dz / data.cell_size));
    
    int n_cells = data.n_cells_x * data.n_cells_y * data.n_cells_z;
    data.cell_counts.assign(n_cells, 0);
    data.cell_offsets.resize(n_cells + 1);
    
    // First pass: count particles per cell
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        if (data.broken[i] || data.is_wall[i]) continue;
        
        int cx = std::min(std::max((int)(data.x[i] / data.cell_size), 0), data.n_cells_x - 1);
        int cy = std::min(std::max((int)(data.y[i] / data.cell_size), 0), data.n_cells_y - 1);
        int cz = std::min(std::max((int)(data.z[i] / data.cell_size), 0), data.n_cells_z - 1);
        
        int cell_id = cx + cy * data.n_cells_x + cz * data.n_cells_x * data.n_cells_y;
        data.cell_counts[cell_id]++;
    }
    
    // Compute offsets
    data.cell_offsets[0] = 0;
    for (int i = 0; i < n_cells; i++) {
        data.cell_offsets[i + 1] = data.cell_offsets[i] + data.cell_counts[i];
    }
    
    // Allocate particle_in_cell
    data.particle_in_cell.resize(data.cell_offsets.back(), 0);
    
    // Second pass: place particles in cells
    std::vector<int> current_pos(n_cells, 0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        if (data.broken[i] || data.is_wall[i]) continue;
        
        int cx = std::min(std::max((int)(data.x[i] / data.cell_size), 0), data.n_cells_x - 1);
        int cy = std::min(std::max((int)(data.y[i] / data.cell_size), 0), data.n_cells_y - 1);
        int cz = std::min(std::max((int)(data.z[i] / data.cell_size), 0), data.n_cells_z - 1);
        
        int cell_id = cx + cy * data.n_cells_x + cz * data.n_cells_x * data.n_cells_y;
        int pos = current_pos[cell_id]++;
        data.particle_in_cell[data.cell_offsets[cell_id] + pos] = i;
    }
}

// ============================================================================
// Build Neighbor List
// ============================================================================

inline void build_neighbor_list(ParticleData& data) {
    int n = data.n_particles;
    if (n == 0) return;
    
    // Reset neighbor counts
    std::fill(data.neighbor_counts.begin(), data.neighbor_counts.end(), 0);
    
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        if (data.broken[i] || data.is_wall[i]) continue;
        
        float px = data.x[i];
        float py = data.y[i];
        float pz = data.z[i];
        float r = data.radius[i];
        
        int cx = std::min(std::max((int)(px / data.cell_size), 0), data.n_cells_x - 1);
        int cy = std::min(std::max((int)(py / data.cell_size), 0), data.n_cells_y - 1);
        int cz = std::min(std::max((int)(pz / data.cell_size), 0), data.n_cells_z - 1);
        
        int neighbor_count = 0;
        
        // Search 3x3x3 neighborhood
        for (int dz = -1; dz <= 1 && neighbor_count < data.MAX_NEIGHBORS; dz++) {
            for (int dy = -1; dy <= 1 && neighbor_count < data.MAX_NEIGHBORS; dy++) {
                for (int dx = -1; dx <= 1 && neighbor_count < data.MAX_NEIGHBORS; dx++) {
                    int ncx = cx + dx;
                    int ncy = cy + dy;
                    int ncz = cz + dz;
                    
                    if (ncx < 0 || ncx >= data.n_cells_x ||
                        ncy < 0 || ncy >= data.n_cells_y ||
                        ncz < 0 || ncz >= data.n_cells_z) continue;
                    
                    int cell_id = ncx + ncy * data.n_cells_x + ncz * data.n_cells_x * data.n_cells_y;
                    int count = data.cell_counts[cell_id];
                    
                    for (int k = 0; k < count && neighbor_count < data.MAX_NEIGHBORS; k++) {
                        int j = data.particle_in_cell[data.cell_offsets[cell_id] + k];
                        if (j <= i) continue;
                        
                        float ddx = data.x[j] - px;
                        float ddy = data.y[j] - py;
                        float ddz = data.z[j] - pz;
                        float dist_sq = ddx*ddx + ddy*ddy + ddz*ddz;
                        float min_dist = r + data.radius[j];
                        
                        if (dist_sq < min_dist * min_dist) {
                            int pos = data.neighbor_counts[i]++;
                            if (pos < data.MAX_NEIGHBORS) {
                                data.neighbor_list[i * data.MAX_NEIGHBORS + pos] = j;
                            }
                            neighbor_count++;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Calculate Contact Forces (Hertz-Mindlin)
// ============================================================================

inline void calculate_contact_forces(
    ParticleData& data,
    ContactData& contacts,
    float dt,
    float damping,
    float mu
) {
    int n = data.n_particles;
    
    // Reset forces
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        data.fx[i] = 0.0f;
        data.fy[i] = 0.0f;
        data.fz[i] = 0.0f;
    }
    
    contacts.pid1.clear();
    contacts.pid2.clear();
    contacts.overlap.clear();
    contacts.normal_x.clear();
    contacts.normal_y.clear();
    contacts.normal_z.clear();
    contacts.rel_vn.clear();
    
    // Process contacts
    #pragma omp parallel for schedule(dynamic) reduction(+:contacts.pid1.size())
    for (int i = 0; i < n; i++) {
        if (data.broken[i] || data.is_wall[i]) continue;
        
        int n_neighbors = data.neighbor_counts[i];
        
        for (int k = 0; k < n_neighbors && k < data.MAX_NEIGHBORS; k++) {
            int j = data.neighbor_list[i * data.MAX_NEIGHBORS + k];
            
            if (data.broken[j] || data.is_wall[j]) continue;
            
            // Relative position
            float dx = data.x[j] - data.x[i];
            float dy = data.y[j] - data.y[i];
            float dz = data.z[j] - data.z[i];
            float dist = std::sqrt(dx*dx + dy*dy + dz*dz);
            
            if (dist == 0.0f) continue;
            
            float min_dist = data.radius[i] + data.radius[j];
            float overlap = min_dist - dist;
            
            if (overlap <= 0.0f) continue;
            
            // Normal vector
            float nx = dx / dist;
            float ny = dy / dist;
            float nz = dz / dist;
            
            // Relative velocity
            float rel_vx = data.vx[j] - data.vx[i];
            float rel_vy = data.vy[j] - data.vy[i];
            float rel_vz = data.vz[j] - data.vz[i];
            float rel_vn = rel_vx * nx + rel_vy * ny + rel_vz * nz;
            
            // Hertz-Mindlin normal stiffness
            float m = std::min(data.mass[i], data.mass[j]);
            float kn = m * 1000.0f;
            float cn = 2.0f * std::sqrt(kn * m) * damping;
            
            // Normal force
            float fn = kn * overlap - cn * rel_vn;
            if (fn < 0.0f) fn = 0.0f;
            
            // Apply normal force (Newton's third law)
            #pragma omp atomic
            data.fx[i] -= fn * nx;
            #pragma omp atomic
            data.fy[i] -= fn * ny;
            #pragma omp atomic
            data.fz[i] -= fn * nz;
            #pragma omp atomic
            data.fx[j] += fn * nx;
            #pragma omp atomic
            data.fy[j] += fn * ny;
            #pragma omp atomic
            data.fz[j] += fn * nz;
            
            // Tangential force
            float tx = rel_vx - rel_vn * nx;
            float ty = rel_vy - rel_vn * ny;
            float tz = rel_vz - rel_vn * nz;
            float f_t_mag = std::sqrt(tx*tx + ty*ty + tz*tz);
            
            if (f_t_mag > 1e-10f) {
                tx /= f_t_mag;
                ty /= f_t_mag;
                tz /= f_t_mag;
                
                float kt = kn * 0.5f;
                float f_t = kt * f_t_mag * dt;
                f_t = std::min(f_t, mu * fn);
                
                #pragma omp atomic
                data.fx[i] -= f_t * tx;
                #pragma omp atomic
                data.fy[i] -= f_t * ty;
                #pragma omp atomic
                data.fz[i] -= f_t * tz;
                #pragma omp atomic
                data.fx[j] += f_t * tx;
                #pragma omp atomic
                data.fy[j] += f_t * ty;
                #pragma omp atomic
                data.fz[j] += f_t * tz;
            }
            
            // Record contact
            #pragma omp critical
            {
                contacts.pid1.push_back(i);
                contacts.pid2.push_back(j);
                contacts.overlap.push_back(overlap);
                contacts.normal_x.push_back(nx);
                contacts.normal_y.push_back(ny);
                contacts.normal_z.push_back(nz);
                contacts.rel_vn.push_back(rel_vn);
            }
        }
    }
}

// ============================================================================
// Velocity Verlet Integration
// ============================================================================

inline void integrate(ParticleData& data, float dt) {
    int n = data.n_particles;
    
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        if (data.is_wall[i] || data.broken[i]) continue;
        
        float inv_mass = 1.0f / data.mass[i];
        
        // Update velocity
        data.vx[i] += data.fx[i] * inv_mass * dt;
        data.vy[i] += data.fy[i] * inv_mass * dt;
        data.vz[i] += data.fz[i] * inv_mass * dt;
        
        // Update position
        data.x[i] += data.vx[i] * dt;
        data.y[i] += data.vy[i] * dt;
        data.z[i] += data.vz[i] * dt;
        
        // Reset forces
        data.fx[i] = 0.0f;
        data.fy[i] = 0.0f;
        data.fz[i] = 0.0f;
    }
}

// ============================================================================
// Full DEM Step (CPU)
// ============================================================================

inline void dem_step_cpu(
    ParticleData& data,
    ContactData& contacts,
    float dt,
    float damping,
    float mu
) {
    build_cell_list(data);
    build_neighbor_list(data);
    calculate_contact_forces(data, contacts, dt, damping, mu);
    integrate(data, dt);
}

}  // namespace CPU
}  // namespace TensorDEM

#endif // DEM_CPU_KERNELS_H
