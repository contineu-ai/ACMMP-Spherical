#ifndef ACMMP_DEVICE_CUH
#define ACMMP_DEVICE_CUH

#include "SphericalLUT_MultiRes.h"
#include "ACMMP.h"
#include <math_constants.h>
#include <cstdint>

// Access to constant memory LUTs
extern __constant__ SphericalLUT* d_lut_array_const[10];
extern __constant__ int d_num_luts;
extern __constant__ InverseTrigLUT* d_inverse_trig_lut;

// ============================================================================
// FAST INVERSE TRIGONOMETRIC LOOKUP FUNCTIONS
// ============================================================================

// Define the flag if not already defined
#ifndef USE_INVERSE_TRIG_LUTS
#define USE_INVERSE_TRIG_LUTS 1
#endif

// Fast ASIN lookup with linear interpolation
__device__ __forceinline__ float FastAsin(float x, const InverseTrigLUT* lut) {
    // Clamp input to valid range
    x = fmaxf(lut->asin_min, fminf(lut->asin_max, x));
    
    // Map to index space
    float idx_f = (x - lut->asin_min) * lut->asin_scale;
    int idx0 = __float2int_rd(idx_f); // Floor
    int idx1 = min(idx0 + 1, lut->asin_size - 1);
    
    // Linear interpolation weight
    float t = idx_f - static_cast<float>(idx0);
    
    // Fetch values and interpolate
    float v0 = lut->d_asin_lut[idx0];
    float v1 = lut->d_asin_lut[idx1];
    
    return fmaf(t, v1 - v0, v0);
}

// Fast ATAN2 lookup with bilinear interpolation
__device__ __forceinline__ float FastAtan2(float y, float x, const InverseTrigLUT* lut) {
    // Handle edge cases
    if (fabsf(x) < 1e-8f && fabsf(y) < 1e-8f) {
        return 0.0f;
    }
    
    // Check if outside LUT range - fallback to direct computation
    float abs_x = fabsf(x);
    float abs_y = fabsf(y);
    if (abs_x > lut->atan2_range || abs_y > lut->atan2_range) {
        return atan2f(y, x);
    }
    
    // Map to index space [0, size-1]
    float x_norm = (x + lut->atan2_range) * lut->atan2_scale;
    float z_norm = (y + lut->atan2_range) * lut->atan2_scale;
    
    // Get integer indices
    int x0 = __float2int_rd(x_norm);
    int z0 = __float2int_rd(z_norm);
    int x1 = min(x0 + 1, lut->atan2_size - 1);
    int z1 = min(z0 + 1, lut->atan2_size - 1);
    
    // Clamp to valid range
    x0 = max(0, min(x0, lut->atan2_size - 1));
    z0 = max(0, min(z0, lut->atan2_size - 1));
    
    // Interpolation weights
    float tx = x_norm - static_cast<float>(x0);
    float tz = z_norm - static_cast<float>(z0);
    
    // Fetch 4 corners for bilinear interpolation
    int idx00 = z0 * lut->atan2_size + x0;
    int idx10 = z0 * lut->atan2_size + x1;
    int idx01 = z1 * lut->atan2_size + x0;
    int idx11 = z1 * lut->atan2_size + x1;
    
    float v00 = lut->d_atan2_lut[idx00];
    float v10 = lut->d_atan2_lut[idx10];
    float v01 = lut->d_atan2_lut[idx01];
    float v11 = lut->d_atan2_lut[idx11];
    
    // Handle angle wrapping (difference > π means we crossed -π/π boundary)
    // Adjust values to be in consistent range for interpolation
    if (fabsf(v10 - v00) > CUDART_PI_F) {
        if (v10 < v00) v10 += 2.0f * CUDART_PI_F;
        else v00 += 2.0f * CUDART_PI_F;
    }
    if (fabsf(v01 - v00) > CUDART_PI_F) {
        if (v01 < v00) v01 += 2.0f * CUDART_PI_F;
        else v00 += 2.0f * CUDART_PI_F;
    }
    if (fabsf(v11 - v00) > CUDART_PI_F) {
        if (v11 < v00) v11 += 2.0f * CUDART_PI_F;
        else v00 += 2.0f * CUDART_PI_F;
    }
    
    // Bilinear interpolation
    float v0 = fmaf(tx, v10 - v00, v00);
    float v1 = fmaf(tx, v11 - v01, v01);
    float result = fmaf(tz, v1 - v0, v0);
    
    // Normalize to [-π, π]
    while (result > CUDART_PI_F) result -= 2.0f * CUDART_PI_F;
    while (result < -CUDART_PI_F) result += 2.0f * CUDART_PI_F;
    
    return result;
}

// ============================================================================
// ORIGINAL HELPER FUNCTIONS (OPTIMIZED)
// ============================================================================

__device__ __forceinline__ SphericalLUT* FindLUTForCamera_Optimized(const Camera& cam, int* lut_index) {
    SphericalLUT* best_lut = nullptr;
    float min_diff = FLT_MAX;
    int best_idx = -1;
    
    #pragma unroll
    for (int i = 0; i < d_num_luts && i < 10; ++i) {
        SphericalLUT* lut = d_lut_array_const[i];
        
        bool exact_match = (lut->width == cam.width) && 
                          (lut->height == cam.height) &&
                          (fabsf(lut->cx - cam.params[1]) < 0.1f) && 
                          (fabsf(lut->cy - cam.params[2]) < 0.1f);
        
        if (exact_match) {
            *lut_index = i;
            return lut;
        }
        
        float diff = fabsf(lut->width - cam.width) + fabsf(lut->height - cam.height) +
                    fabsf(lut->cx - cam.params[1]) + fabsf(lut->cy - cam.params[2]);
        
        bool is_better = diff < min_diff;
        min_diff = is_better ? diff : min_diff;
        best_lut = is_better ? lut : best_lut;
        best_idx = is_better ? i : best_idx;
    }
    
    *lut_index = best_idx;
    return best_lut;
}

__device__ __forceinline__ void ComputeDirectionAnalytical_Fast(const Camera& cam, const int2 p, float3* dir) {
    const float inv_width = __fdividef(1.0f, static_cast<float>(cam.width));
    const float inv_height = __fdividef(1.0f, static_cast<float>(cam.height));
    
    const float lon = (static_cast<float>(p.x) - cam.params[1]) * inv_width * 2.0f * CUDART_PI_F;
    const float lat = -(static_cast<float>(p.y) - cam.params[2]) * inv_height * CUDART_PI_F;
    
    float cos_lat, sin_lat, cos_lon, sin_lon;
    __sincosf(lat, &sin_lat, &cos_lat);
    __sincosf(lon, &sin_lon, &cos_lon);
    
    dir->x = __fmul_rn(cos_lat, sin_lon);
    dir->y = -sin_lat;
    dir->z = __fmul_rn(cos_lat, cos_lon);
}

__device__ __forceinline__ float3 GetDirectionFromLUT_Optimized(SphericalLUT* lut, int x, int y) {
    int idx = y * lut->width + x;
    
    if (idx < lut->width * lut->height) {
        return lut->d_dir_vectors[idx];
    }
    
    return make_float3(0.0f, 0.0f, 1.0f);
}

__device__ __forceinline__ SphericalLUT* FindLUTForCamera(const Camera& cam) {
    int lut_index;
    return FindLUTForCamera_Optimized(cam, &lut_index);
}

__device__ __forceinline__ void PixelToDir_MultiRes(const Camera& cam, const int2 p, float3* dir) {
    int lut_index;
    SphericalLUT* lut = FindLUTForCamera_Optimized(cam, &lut_index);
    
    bool valid_lut = (lut != nullptr);
    bool in_bounds = (p.x >= 0) && (p.x < cam.width) && (p.y >= 0) && (p.y < cam.height);
    bool exact_resolution = valid_lut && (lut->width == cam.width) && (lut->height == cam.height);
    
    if (valid_lut && in_bounds && exact_resolution) {
        *dir = GetDirectionFromLUT_Optimized(lut, p.x, p.y);
    } else {
        ComputeDirectionAnalytical_Fast(cam, p, dir);
    }
}

__device__ __forceinline__ void Get3DPoint_MultiRes(const Camera camera, const int2 p, 
                                                    const float depth, float *X) {
    float3 dir;
    PixelToDir_MultiRes(camera, p, &dir);
    
    X[0] = __fmul_rn(dir.x, depth);
    X[1] = __fmul_rn(dir.y, depth);
    X[2] = __fmul_rn(dir.z, depth);
}

__device__ __forceinline__ float4 GetViewDirection_MultiRes(const Camera camera, const int2 p, 
                                                            const float depth) {
    float3 dir;
    PixelToDir_MultiRes(camera, p, &dir);
    return make_float4(dir.x, dir.y, dir.z, 0.0f);
}

__device__ __forceinline__ float ComputeDepthfromPlaneHypothesis_MultiRes(
    const Camera camera, const float4 plane_hypothesis, const int2 p) {
    
    float3 dir;
    PixelToDir_MultiRes(camera, p, &dir);
    
    const float denom = fmaf(plane_hypothesis.x, dir.x, 
                        fmaf(plane_hypothesis.y, dir.y, 
                             plane_hypothesis.z * dir.z));
    
    const float abs_denom = fabsf(denom);
    const bool valid_denom = abs_denom >= 1e-6f;
    const float result = __fdividef(-plane_hypothesis.w, denom);
    
    return valid_denom ? result : 1e6f;
}

__device__ __forceinline__ float3 Get3DPointonWorld_MultiRes(const float x, const float y, 
                                                             const float depth, const Camera camera) {
    int2 p = make_int2(__float2int_rn(x), __float2int_rn(y));
    float3 dir;
    PixelToDir_MultiRes(camera, p, &dir);
    
    float3 point_cam = make_float3(
        __fmul_rn(dir.x, depth),
        __fmul_rn(dir.y, depth),
        __fmul_rn(dir.z, depth)
    );
    
    float3 tmp = make_float3(
        fmaf(camera.R[0], point_cam.x, fmaf(camera.R[3], point_cam.y, camera.R[6] * point_cam.z)),
        fmaf(camera.R[1], point_cam.x, fmaf(camera.R[4], point_cam.y, camera.R[7] * point_cam.z)),
        fmaf(camera.R[2], point_cam.x, fmaf(camera.R[5], point_cam.y, camera.R[8] * point_cam.z))
    );
    
    float3 C = make_float3(
        -fmaf(camera.R[0], camera.t[0], fmaf(camera.R[3], camera.t[1], camera.R[6] * camera.t[2])),
        -fmaf(camera.R[1], camera.t[0], fmaf(camera.R[4], camera.t[1], camera.R[7] * camera.t[2])),
        -fmaf(camera.R[2], camera.t[0], fmaf(camera.R[5], camera.t[1], camera.R[8] * camera.t[2]))
    );
    
    return make_float3(tmp.x + C.x, tmp.y + C.y, tmp.z + C.z);
}

__device__ __forceinline__ float3 Get3DPointonRefCam_MultiRes(const int x, const int y, 
                                                              const float depth, const Camera camera) {
    int2 p = make_int2(x, y);
    float3 dir;
    PixelToDir_MultiRes(camera, p, &dir);
    
    return make_float3(
        __fmul_rn(dir.x, depth), 
        __fmul_rn(dir.y, depth), 
        __fmul_rn(dir.z, depth)
    );
}

// ============================================================================
// OPTIMIZED PROJECTION WITH INVERSE TRIG LUTs
// ============================================================================

__device__ __forceinline__ void ProjectonCamera_MultiRes(const float3 PointX, const Camera camera,
                                                         float2 &point, float &depth) {
    // Transform world point into camera frame using FMA
    float3 tmp = make_float3(
        fmaf(camera.R[0], PointX.x, fmaf(camera.R[1], PointX.y, fmaf(camera.R[2], PointX.z, camera.t[0]))),
        fmaf(camera.R[3], PointX.x, fmaf(camera.R[4], PointX.y, fmaf(camera.R[5], PointX.z, camera.t[1]))),
        fmaf(camera.R[6], PointX.x, fmaf(camera.R[7], PointX.y, fmaf(camera.R[8], PointX.z, camera.t[2])))
    );
    
    // Calculate depth using fast square root
    depth = __fsqrt_rn(fmaf(tmp.x, tmp.x, fmaf(tmp.y, tmp.y, tmp.z * tmp.z)));
    
    // Early return for invalid depth
    if (depth < 1e-6f) {
        point.x = camera.params[1];
        point.y = camera.params[2];
        return;
    }
    
    // Optimized angle computation using inverse trig LUTs
    const float inv_depth = __fdividef(1.0f, depth);
    const float normalized_y = __fmul_rn(tmp.y, inv_depth);
    
    // Clamp to valid range for asin
    const float clamped_y = fmaxf(-1.0f, fminf(1.0f, normalized_y));
    
    // Use fast inverse trig lookups
    float latitude, longitude;
    
#if USE_INVERSE_TRIG_LUTS
    // Fast LUT-based computation
    if (d_inverse_trig_lut != nullptr) {
        latitude = -FastAsin(clamped_y, d_inverse_trig_lut);
        longitude = FastAtan2(tmp.x, tmp.z, d_inverse_trig_lut);
    } else {
        // Fallback if LUT not initialized
        latitude = -asinf(clamped_y);
        longitude = atan2f(tmp.x, tmp.z);
    }
#else
    // Direct computation (fallback)
    latitude = -asinf(clamped_y);
    longitude = atan2f(tmp.x, tmp.z);
#endif
    
    // Final projection with FMA
    const float inv_2pi = __fdividef(1.0f, 2.0f * CUDART_PI_F);
    const float inv_pi = __fdividef(1.0f, CUDART_PI_F);
    
    point.x = fmaf(__fmul_rn(longitude, inv_2pi), 
                   static_cast<float>(camera.width), camera.params[1]);
    point.y = fmaf(__fmul_rn(-latitude, inv_pi),
                   static_cast<float>(camera.height), camera.params[2]);
}

// ============================================================================
// ADAPTIVE THRESHOLDS AND CONFIDENCE
// ============================================================================

__device__ __forceinline__ float GetAdaptiveReprojectionThreshold(
    const Camera& cam, int x, int y, float base_threshold = 2.0f) {
    // Isotropic base threshold: horizontal equirectangular error is scaled by
    // cos(lat) at the comparison sites, so no 1/cos(lat) or pinhole radial boost.
    (void)cam;
    (void)x;
    (void)y;
    return base_threshold;
}

__device__ __forceinline__ float GetAdaptiveDepthThreshold(
    float depth, const Camera& cam, float base_threshold = 0.015f) {
    
    float spherical_factor = (cam.model == SPHERE) ? 1.0f : 0.0f;
    
    float linear_factor = fmaf(__fdividef(depth, 100.0f), (1.0f - spherical_factor), 1.0f);
    
    float depth_over_100 = __fdividef(depth, 100.0f);
    float quadratic_factor = fmaf(__fmul_rn(depth_over_100, depth_over_100), spherical_factor, 1.0f);
    
    float total_factor = __fmul_rn(linear_factor, quadratic_factor);
    return __fmul_rn(base_threshold, total_factor);
}

__device__ __forceinline__ float CalculateGeometricConfidence(
    const Camera& ref_cam, const Camera& src_cam,
    float3 point_world, int ref_x, int ref_y, int src_x, int src_y,
    float reproj_error, float depth_diff, float normal_angle) {
    
    float3 ref_center = make_float3(
        -fmaf(ref_cam.R[0], ref_cam.t[0], fmaf(ref_cam.R[3], ref_cam.t[1], ref_cam.R[6] * ref_cam.t[2])),
        -fmaf(ref_cam.R[1], ref_cam.t[0], fmaf(ref_cam.R[4], ref_cam.t[1], ref_cam.R[7] * ref_cam.t[2])),
        -fmaf(ref_cam.R[2], ref_cam.t[0], fmaf(ref_cam.R[5], ref_cam.t[1], ref_cam.R[8] * ref_cam.t[2]))
    );
    
    float3 src_center = make_float3(
        -fmaf(src_cam.R[0], src_cam.t[0], fmaf(src_cam.R[3], src_cam.t[1], src_cam.R[6] * src_cam.t[2])),
        -fmaf(src_cam.R[1], src_cam.t[0], fmaf(src_cam.R[4], src_cam.t[1], src_cam.R[7] * src_cam.t[2])),
        -fmaf(src_cam.R[2], src_cam.t[0], fmaf(src_cam.R[5], src_cam.t[1], src_cam.R[8] * src_cam.t[2]))
    );
    
    float3 baseline = make_float3(
        src_center.x - ref_center.x,
        src_center.y - ref_center.y,
        src_center.z - ref_center.z
    );
    float baseline_length = __fsqrt_rn(fmaf(baseline.x, baseline.x, 
                                       fmaf(baseline.y, baseline.y, baseline.z * baseline.z)));
    
    float3 ray1 = make_float3(
        point_world.x - ref_center.x,
        point_world.y - ref_center.y,
        point_world.z - ref_center.z
    );
    float3 ray2 = make_float3(
        point_world.x - src_center.x,
        point_world.y - src_center.y,
        point_world.z - src_center.z
    );
    
    float ray1_length = __fsqrt_rn(fmaf(ray1.x, ray1.x, fmaf(ray1.y, ray1.y, ray1.z * ray1.z)));
    float ray2_length = __fsqrt_rn(fmaf(ray2.x, ray2.x, fmaf(ray2.y, ray2.y, ray2.z * ray2.z)));
    
    float dot_product = fmaf(ray1.x, ray2.x, fmaf(ray1.y, ray2.y, ray1.z * ray2.z));
    float cos_angle = __fdividef(dot_product, __fmul_rn(ray1_length, ray2_length));
    cos_angle = fmaxf(-1.0f, fminf(1.0f, cos_angle));
    
    float triangulation_angle = acosf(cos_angle);
    
    float angle_diff = fabsf(triangulation_angle - 1.047f); // 60 degrees
    float angle_weight = __expf(-2.0f * angle_diff);
    
    float reproj_weight = __expf(-__fmul_rn(reproj_error, reproj_error) * 0.25f);
    float depth_weight = __expf(-__fmul_rn(depth_diff, depth_diff) * 100.0f);
    float normal_weight = __expf(-__fmul_rn(normal_angle, normal_angle) * 10.0f);
    
    float confidence = __fmul_rn(__fmul_rn(angle_weight, reproj_weight), 
                                __fmul_rn(depth_weight, normal_weight));
    
    if (ref_cam.model == SPHERE) {
        const float inv_height = __fdividef(1.0f, static_cast<float>(ref_cam.height));
        const float ref_lat = -((static_cast<float>(ref_y) - ref_cam.params[2]) * inv_height) * CUDART_PI_F;
        const float pole_weight = cosf(ref_lat);
        confidence = __fmul_rn(confidence, pole_weight);
    }
    
    return confidence;
}
__device__ __forceinline__ bool IsNearPole(
    const Camera& cam, int x, int y, 
    float pole_exclusion_degrees = 10.0f) {
    
    // Only applies to spherical cameras
    if (cam.model != SPHERE) {
        return false;
    }
    
    // Calculate latitude for this pixel
    const float inv_height = __fdividef(1.0f, static_cast<float>(cam.height));
    const float lat = -((static_cast<float>(y) - cam.params[2]) * inv_height) * CUDART_PI_F;
    
    // Convert exclusion angle to radians
    const float exclusion_rad = pole_exclusion_degrees * CUDART_PI_F / 180.0f;
    const float pole_threshold = (CUDART_PI_F * 0.5f) - exclusion_rad;
    
    // Check if within exclusion zone of either pole
    const float abs_lat = fabsf(lat);
    return abs_lat > pole_threshold;
}
// ============================================================================
// TANGENT PLANE NCC HELPERS (Pole-safe spherical matching)
// ============================================================================

// 1a. Tangent basis from unit direction vector
__device__ __forceinline__ void ComputeTangentBasis(
    const float3& d, float3& right, float3& up) {
    float3 ref = (fabsf(d.y) < 0.99f)
        ? make_float3(0.f, -1.f, 0.f)    // world up (non-pole)
        : make_float3(0.f, 0.f, 1.f);    // forward (at pole)
    float3 r = make_float3(
        d.y*ref.z - d.z*ref.y, d.z*ref.x - d.x*ref.z, d.x*ref.y - d.y*ref.x);
    float inv = rsqrtf(fmaf(r.x,r.x, fmaf(r.y,r.y, r.z*r.z)));
    right = make_float3(r.x*inv, r.y*inv, r.z*inv);
    up = make_float3(right.y*d.z - right.z*d.y,
                     right.z*d.x - right.x*d.z,
                     right.x*d.y - right.y*d.x);
}

// 1b. Direction → equirectangular pixel (uses existing FastAsin/FastAtan2 LUTs)
__device__ __forceinline__ float2 DirectionToPixelSpherical(
    const Camera& cam, const float3& dir) {
    float lat, lon;
#if USE_INVERSE_TRIG_LUTS
    if (d_inverse_trig_lut != nullptr) {
        lat = FastAsin(fmaxf(-1.f, fminf(1.f, dir.y)), d_inverse_trig_lut);
        lon = FastAtan2(dir.x, dir.z, d_inverse_trig_lut);
    } else
#endif
    { lat = asinf(fmaxf(-1.f, fminf(1.f, dir.y))); lon = atan2f(dir.x, dir.z); }
    return make_float2(
        fmaf(lon / (2.f * CUDART_PI_F), static_cast<float>(cam.width), cam.params[1]),
        fmaf(lat / CUDART_PI_F, static_cast<float>(cam.height), cam.params[2]));
}

// 1c. Depth from plane + arbitrary direction
__device__ __forceinline__ float ComputeDepthFromDirection(
    const float4& plane, const float3& dir) {
    float d = fmaf(plane.x, dir.x, fmaf(plane.y, dir.y, plane.z * dir.z));
    return (fabsf(d) >= 1e-6f) ? __fdividef(-plane.w, d) : 1e6f;
}

// 1d. Precomputed tangent patch struct (source-independent data)
struct TangentPatch {
    static constexpr int MAX_SAMPLES = 25;
    float ref_pix[MAX_SAMPLES];
    float3 world_pt[MAX_SAMPLES];
    float bw[MAX_SAMPLES];
    int n;
};

// 1d-bis. Compact plane-independent reference tangent patch (104 B, eliminates register spills)
// precomputed ONCE per pixel for SPHERE cameras and reused across all hypotheses.
struct RefTangentPatch {
    static constexpr int MAX_SAMPLES = 25;
    float3 center_dir;       // 12 B: unit center ray in ref camera frame
    float3 tu_step;          // 12 B: tangent-U basis scaled by angular step (radius_increment * dtheta)
    float3 tv_step;          // 12 B: tangent-V basis scaled by angular step (radius_increment * dtheta)
    float  center_ref;       //  4 B: center pixel reference intensity (< 0.0f means masked)
    uint32_t valid_mask;     //  4 B: 25-bit mask for the 5x5 grid (slot k = (iy+2)*5 + (ix+2), ix,iy in [-2..2])
    uint32_t census_pos;     //  4 B: 25-bit ternary Census > center_ref + 3
    uint32_t census_neg;     //  4 B: 25-bit ternary Census < center_ref - 3
    uint8_t  ref_u8[25];     // 25 B: quantized [0, 255] reference intensity
    uint8_t  weight_u8[25];  // 25 B: quantized bilateral weight in [0, 255] (scale 1/255.0f)
    uint8_t  num_valid;      //  1 B: popcount(valid_mask)
    uint8_t  valid;          //  1 B: (num_valid >= 10 && center_ref >= 0.0f)
};

// 1e. Precomputed bilateral patch struct for pinhole NCC (source-independent data)
struct BilateralPatch {
    static constexpr int MAX_SAMPLES = 25;
    float ref_pix[MAX_SAMPLES];
    float3 world_pt[MAX_SAMPLES];
    float bw[MAX_SAMPLES];
    float center_pix;
    int n;
};

// Shared-memory reference tile info for bilateral NCC.
// When data != nullptr, PrecomputeBilateralPatch reads from the shared-memory
// tile instead of tex2D, exploiting overlap between neighboring threads' patches.
struct RefTileInfo {
    const float *data;   // nullptr → fall back to tex2D
    int origin_x;
    int origin_y;
    int width;           // tile row stride (number of columns)
};

// ============================================================================
// MACRO DEFINITIONS FOR COMPATIBILITY
// ============================================================================

#define PixelToDir PixelToDir_MultiRes
#define Get3DPoint Get3DPoint_MultiRes
#define GetViewDirection GetViewDirection_MultiRes
#define ComputeDepthfromPlaneHypothesis ComputeDepthfromPlaneHypothesis_MultiRes
#define Get3DPointonWorld_cu Get3DPointonWorld_MultiRes
#define Get3DPointonRefCam_cu Get3DPointonRefCam_MultiRes
#define ProjectonCamera_cu ProjectonCamera_MultiRes

#endif // ACMMP_DEVICE_CUH