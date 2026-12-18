#include "SphericalLUT_MultiRes.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <iostream>
#include <cmath>
#include <cfloat>

// Global instance
SphericalLUTManager* g_lut_manager = nullptr;

// Device constant memory for quick LUT access
__constant__ SphericalLUT* d_lut_array_const[10];
__constant__ int d_num_luts;

// Device constant memory for inverse trig LUTs
__constant__ InverseTrigLUT* d_inverse_trig_lut;

// ============================================================================
// INVERSE TRIGONOMETRIC LUT KERNELS
// ============================================================================

__global__ void InitializeAsinLUTKernel(float* d_asin_lut, int size, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    // Map index to input value in range [min_val, max_val]
    float t = static_cast<float>(idx) / static_cast<float>(size - 1);
    float input = fmaf(t, max_val - min_val, min_val);
    
    // Clamp to valid asin range and compute
    input = fmaxf(-1.0f, fminf(1.0f, input));
    d_asin_lut[idx] = asinf(input);
}

__global__ void InitializeAtan2LUTKernel(float* d_atan2_lut, int size, float range) {
    int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int z_idx = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x_idx >= size || z_idx >= size) return;
    
    int idx = z_idx * size + x_idx;
    
    // Map indices to coordinates in range [-range, range]
    float t_x = static_cast<float>(x_idx) / static_cast<float>(size - 1);
    float t_z = static_cast<float>(z_idx) / static_cast<float>(size - 1);
    
    float x = fmaf(t_x, 2.0f * range, -range);
    float z = fmaf(t_z, 2.0f * range, -range);
    
    // Compute atan2(x, z) and store
    d_atan2_lut[idx] = atan2f(x, z);
}

// ============================================================================
// ORIGINAL DIRECTIONAL LUT KERNEL
// ============================================================================

__device__ void InitializeLUTKernel_Optimized(float3* dir_vectors, 
                                              float* sin_lat, float* cos_lat,
                                              float* sin_lon, float* cos_lon,
                                              float* lon_values, float* lat_values,
                                              int width, int height, 
                                              float cx, float cy)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    int idx = y * width + x;
    
    const float inv_width = __fdividef(1.0f, static_cast<float>(width));
    const float inv_height = __fdividef(1.0f, static_cast<float>(height));
    
    float lon = ((static_cast<float>(x) - cx) * inv_width) * 2.0f * CUDART_PI_F;
    float lat = -((static_cast<float>(y) - cy) * inv_height) * CUDART_PI_F;
    
    lon_values[idx] = lon;
    lat_values[idx] = lat;
    
    float sin_lat_val, cos_lat_val, sin_lon_val, cos_lon_val;
    __sincosf(lat, &sin_lat_val, &cos_lat_val);
    __sincosf(lon, &sin_lon_val, &cos_lon_val);
    
    sin_lat[idx] = sin_lat_val;
    cos_lat[idx] = cos_lat_val;
    sin_lon[idx] = sin_lon_val;
    cos_lon[idx] = cos_lon_val;
    
    dir_vectors[idx] = make_float3(
        __fmul_rn(cos_lat_val, sin_lon_val),
        -sin_lat_val,
        __fmul_rn(cos_lat_val, cos_lon_val)
    );
}

__global__ void InitializeLUTKernel(float3* dir_vectors, 
                                    float* sin_lat, float* cos_lat,
                                    float* sin_lon, float* cos_lon,
                                    float* lon_values, float* lat_values,
                                    int width, int height, 
                                    float cx, float cy)
{
    InitializeLUTKernel_Optimized(dir_vectors, sin_lat, cos_lat, sin_lon, cos_lon,
                                  lon_values, lat_values, width, height, cx, cy);
}

// ============================================================================
// SPHERICAL LUT MANAGER IMPLEMENTATION
// ============================================================================

SphericalLUTManager::SphericalLUTManager() : d_lut_array(nullptr), d_lut_count(nullptr),
                                             memory_pool(nullptr), memory_pool_size(0),
                                             memory_pool_offset(0), inverse_trig_lut(nullptr) {
    // Zero-allocation no-op: without -rdc=true, LUTs are never read by ACMMP.cu / FusionGPU.cu
    // and analytical trig is used directly (~256 MB VRAM saved per GPU).
}

SphericalLUTManager::~SphericalLUTManager() {
    FreeAllLUTs();
    FreeInverseTrigLUTs();
    if (d_lut_array) cudaFree(d_lut_array);
    if (d_lut_count) cudaFree(d_lut_count);
    if (memory_pool) cudaFree(memory_pool);
}

void SphericalLUTManager::InitializeInverseTrigLUTs() {
    // Disabled no-op: analytical trig is used directly.
}

void SphericalLUTManager::FreeInverseTrigLUTs() {
    if (inverse_trig_lut) {
        if (inverse_trig_lut->d_asin_lut) cudaFree(inverse_trig_lut->d_asin_lut);
        if (inverse_trig_lut->d_atan2_lut) cudaFree(inverse_trig_lut->d_atan2_lut);
        delete inverse_trig_lut;
        inverse_trig_lut = nullptr;
    }
}

SphericalLUT* SphericalLUTManager::CreateLUT(int /*width*/, int /*height*/, float /*cx*/, float /*cy*/) {
    // Disabled no-op: analytical trig is used directly.
    return nullptr;
}

void SphericalLUTManager::FreeLUT(SphericalLUT* lut) {
    if (!lut) return;
    
    if (!lut->uses_pool) {
        cudaFree(lut->d_dir_vectors);
        cudaFree(lut->d_sin_lat);
        cudaFree(lut->d_cos_lat);
        cudaFree(lut->d_sin_lon);
        cudaFree(lut->d_cos_lon);
        cudaFree(lut->d_lon_values);
        cudaFree(lut->d_lat_values);
    }
    
    delete lut;
}

SphericalLUT* SphericalLUTManager::GetOrCreateLUT(int /*width*/, int /*height*/, float /*cx*/, float /*cy*/) {
    // Disabled no-op: analytical trig is used directly.
    return nullptr;
}

SphericalLUT* SphericalLUTManager::FindClosestLUT(int width, int height, float cx, float cy) {
    if (lut_map.empty()) return nullptr;
    
    SphericalLUT* closest = nullptr;
    float min_distance = FLT_MAX;
    
    for (const auto& pair : lut_map) {
        const ResolutionKey& key = pair.first;
        float distance = std::abs(key.width - width) + std::abs(key.height - height) +
                        std::abs(key.cx - cx) + std::abs(key.cy - cy);
        
        if (distance < min_distance) {
            min_distance = distance;
            closest = pair.second;
        }
    }
    
    if (closest) {
        std::cout << "Using closest LUT: " << closest->width << "x" << closest->height 
                  << " for requested " << width << "x" << height << std::endl;
    }
    
    return closest;
}

void SphericalLUTManager::UpdateDeviceArray() {
    // Disabled no-op: analytical trig is used directly.
}

void SphericalLUTManager::FreeAllLUTs() {
    for (auto& pair : lut_map) {
        FreeLUT(pair.second);
    }
    lut_map.clear();
    device_luts.clear();
    memory_pool_offset = 0;
}

size_t SphericalLUTManager::GetTotalMemoryUsage() const {
    size_t total = 0;
    for (const auto& pair : lut_map) {
        total += pair.second->memory_size;
    }
    if (inverse_trig_lut) {
        total += inverse_trig_lut->total_memory;
    }
    return total;
}

std::vector<ResolutionKey> SphericalLUTManager::GetResolutions() const {
    std::vector<ResolutionKey> keys;
    keys.reserve(lut_map.size());
    for (const auto& pair : lut_map) {
        keys.push_back(pair.first);
    }
    return keys;
}

// Global functions
void InitializeLUTManager() {
    if (g_lut_manager == nullptr) {
        g_lut_manager = new SphericalLUTManager();
        std::cout << "[SphericalLUT] Disabled (analytical trig used; ~256 MB VRAM saved per GPU)" << std::endl;
    }
}

void FreeLUTManager() {
    if (g_lut_manager != nullptr) {
        delete g_lut_manager;
        g_lut_manager = nullptr;
    }
}

// ============================================================================
// MULTI-GPU LUT REPLICATION
// ============================================================================

// Per-device LUT managers for devices 1..N-1 (device 0 uses g_lut_manager)
static std::vector<SphericalLUTManager*> g_device_lut_managers;

void ReplicateLUTsToAllDevices(int /*num_gpus*/) {
    // Disabled no-op: analytical trig is used directly (0 VRAM allocated per GPU).
}

void FreeAllDeviceLUTs() {
    if (g_device_lut_managers.empty()) return;

    int orig_device;
    cudaGetDevice(&orig_device);

    for (size_t i = 0; i < g_device_lut_managers.size(); ++i) {
        if (g_device_lut_managers[i]) {
            cudaSetDevice(static_cast<int>(i) + 1);
            delete g_device_lut_managers[i];
            g_device_lut_managers[i] = nullptr;
        }
    }
    g_device_lut_managers.clear();

    cudaSetDevice(orig_device);
}