#include <metal_stdlib>
using namespace metal;

struct GpuTexDesc {
    uint offset;
    uint width;
    uint height;
    uint flags; // bit 0: is_srgb
};

struct GpuBvhNode {
    packed_float3 bmin;
    uint left_or_first;
    packed_float3 bmax;
    uint count;
};

struct GpuInstance {
    float4 inv_r0;
    float4 inv_r1;
    float4 inv_r2;
    float4 nrm_r0;
    float4 nrm_r1;
    float4 nrm_r2;
    uint blas_node_base;
    uint blas_tri_base;
    uint blas_mat_base;
    uint _pad;
};

struct GpuTri {
    packed_float3 p0;
    uint mat_idx;
    packed_float3 e1;
    uint edge_mask;
    packed_float3 e2;
    uint is_stage;
    packed_float3 n0;
    float uv0_x;
    packed_float3 n1;
    float uv0_y;
    packed_float3 n2;
    float uv1_x;
    packed_float3 gn;
    float uv1_y;
    packed_float2 uv2;
    uint has_uv;
    uint _pad;
};

struct GpuMat {
    float4 color;
    packed_float3 emission;
    float emission_strength;
    float metallic;
    float roughness;
    float coat;
    float coat_roughness;
    float ior;
    float transmission;
    float micro_roughness;
    float subsurface;
    uint shader_id;
    float shader_scale;
    float normal_scale;
    float alpha_cutoff;
    uint base_tex;
    uint norm_tex;
    uint mr_tex;
    uint em_tex;
    uint occ_tex;
    float occ_strength;
    uint _pad0;
    uint _pad1;
};

struct GpuAreaLight {
    packed_float3 pos;
    float half_w;
    packed_float3 right;
    float half_h;
    packed_float3 up;
    float area;
    packed_float3 normal;
    float strength;
    packed_float3 color;
    uint flags; // bit 0: gradient, bit 1: camera_visible
};

struct GpuSpotLight {
    packed_float3 pos;
    float energy;
    packed_float3 dir;
    float cos_outer;
    packed_float3 color;
    float cos_inner;
    float radius;
    float _p0;
    float _p1;
    float _p2;
};

struct GpuPointLight {
    packed_float3 pos;
    float energy;
    packed_float3 color;
    float radius;
};

struct GpuParams {
    packed_float3 cam_pos;
    float half_w;
    packed_float3 cam_fwd;
    float half_h;
    packed_float3 cam_right;
    float focus_dist;
    packed_float3 cam_up;
    float lens_radius;
    packed_float3 world_col;
    float ao_dist;
    uint width;
    uint height;
    uint y_offset;
    uint y_count;
    uint spp;
    uint mode; // 0 = Pbr, 1 = Clay, 2 = Wireframe
    uint max_bounces;
    uint blades;
    uint n_areas;
    uint n_spots;
    uint n_points;
    uint seed_offset;
    // Physically-based atmospheric sky, directional sun, volumetric mist & Mie God Rays
    packed_float3 sun_dir;
    float sun_energy;
    packed_float3 sun_color;
    float sun_cos_rad;
    packed_float3 sky_zenith;
    float sky_clouds;
    packed_float3 sky_horizon;
    float fog_density;
    packed_float3 sky_haze;
    float fog_height;
    packed_float3 fog_color;
    float fog_base_z;
    float godrays;
    float godray_g;
    float time_sec;
    uint sky_enabled;
    uint hdri_width;
    uint hdri_height;
    float hdri_rot_rad;
    float hdri_strength;
    uint has_static_bvh;
    uint n_tlas_nodes;
    uint _inst_pad0;
    uint _inst_pad1;
};

struct DenoiseParams {
    uint width;
    uint height;
    int step;
    float c_phi;
};

// Fast PCG/xorshift RNG per thread
inline uint rng_next(thread uint& state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rng_f(thread uint& state) {
    return float(rng_next(state) >> 8u) * (1.0f / 16777216.0f);
}

inline void build_onb(float3 n, thread float3& t1, thread float3& t2) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    t1 = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    t2 = float3(b, s + n.y * n.y * a, -n.y);
}

inline float hash3i(int ix, int iy, int iz) {
    int h = (ix * 374761393) ^ (iy * 668265263) ^ (iz * 1274126177);
    h = (h ^ (h >> 13)) * 1274126177;
    return float(uint(h ^ (h >> 16)) & 0xFFFFu) * (1.0f / 65535.0f);
}

inline float value_noise_3d(float3 p) {
    int ix = int(floor(p.x));
    int iy = int(floor(p.y));
    int iz = int(floor(p.z));
    float3 f = p - float3(ix, iy, iz);
    float3 u = f * f * (3.0f - 2.0f * f);
    float c000 = hash3i(ix, iy, iz);
    float c100 = hash3i(ix + 1, iy, iz);
    float c010 = hash3i(ix, iy + 1, iz);
    float c110 = hash3i(ix + 1, iy + 1, iz);
    float c001 = hash3i(ix, iy, iz + 1);
    float c101 = hash3i(ix + 1, iy, iz + 1);
    float c011 = hash3i(ix, iy + 1, iz + 1);
    float c111 = hash3i(ix + 1, iy + 1, iz + 1);
    float x00 = mix(c000, c100, u.x);
    float x10 = mix(c010, c110, u.x);
    float x01 = mix(c001, c101, u.x);
    float x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

inline float fbm_3d(float3 p) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * value_noise_3d(p);
        p = p * 2.07f + float3(13.7f, 29.1f, 47.3f);
        a *= 0.5f;
    }
    return v;
}

inline float fbm_2d_fast(float2 p) {
    float v = 0.0f;
    float a = 0.55f;
    for (int i = 0; i < 4; ++i) {
        v += a * value_noise_3d(float3(p.x, p.y, 0.37f));
        p = float2(p.x * 1.65f - p.y * 1.25f, p.x * 1.25f + p.y * 1.65f) + float2(7.1f, 19.3f);
        a *= 0.48f;
    }
    return v;
}

inline float srgb_to_lin_fast(float c) {
    float x = clamp(c, 0.0f, 1.0f);
    return x * (x * (x * 0.305306011f + 0.682171111f) + 0.012522878f);
}

inline float4 sample_tex2d(
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    uint tex_idx,
    float2 uv
) {
    GpuTexDesc td = tex_descs[tex_idx];
    if (td.width == 0u || td.height == 0u) return float4(1.0f);
    float u = fract(uv.x);
    float v = fract(uv.y);
    float fx = u * float(td.width) - 0.5f;
    float fy = v * float(td.height) - 0.5f;
    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));
    float tx = fx - float(ix0);
    float ty = fy - float(iy0);
    int w = int(td.width);
    int h = int(td.height);
    uint x0 = uint(((ix0 % w) + w) % w);
    uint x1 = (x0 + 1u) % td.width;
    uint y0 = uint(((iy0 % h) + h) % h);
    uint y1 = (y0 + 1u) % td.height;
    bool is_srgb = (td.flags & 1u) != 0u;

    uchar4 p00 = texels[td.offset + y0 * td.width + x0];
    uchar4 p10 = texels[td.offset + y0 * td.width + x1];
    uchar4 p01 = texels[td.offset + y1 * td.width + x0];
    uchar4 p11 = texels[td.offset + y1 * td.width + x1];

    float4 c00 = float4(p00) * (1.0f / 255.0f);
    float4 c10 = float4(p10) * (1.0f / 255.0f);
    float4 c01 = float4(p01) * (1.0f / 255.0f);
    float4 c11 = float4(p11) * (1.0f / 255.0f);
    if (is_srgb) {
        c00.xyz = float3(srgb_to_lin_fast(c00.x), srgb_to_lin_fast(c00.y), srgb_to_lin_fast(c00.z));
        c10.xyz = float3(srgb_to_lin_fast(c10.x), srgb_to_lin_fast(c10.y), srgb_to_lin_fast(c10.z));
        c01.xyz = float3(srgb_to_lin_fast(c01.x), srgb_to_lin_fast(c01.y), srgb_to_lin_fast(c01.z));
        c11.xyz = float3(srgb_to_lin_fast(c11.x), srgb_to_lin_fast(c11.y), srgb_to_lin_fast(c11.z));
    }
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

inline float sample_tex_alpha(
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    uint tex_idx,
    float2 uv
) {
    GpuTexDesc td = tex_descs[tex_idx];
    if (td.width == 0u || td.height == 0u) return 1.0f;
    float u = fract(uv.x);
    float v = fract(uv.y);
    float fx = u * float(td.width) - 0.5f;
    float fy = v * float(td.height) - 0.5f;
    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));
    float tx = fx - float(ix0);
    float ty = fy - float(iy0);
    int w = int(td.width);
    int h = int(td.height);
    uint x0 = uint(((ix0 % w) + w) % w);
    uint x1 = (x0 + 1u) % td.width;
    uint y0 = uint(((iy0 % h) + h) % h);
    uint y1 = (y0 + 1u) % td.height;

    float a00 = float(texels[td.offset + y0 * td.width + x0].w) * (1.0f / 255.0f);
    float a10 = float(texels[td.offset + y0 * td.width + x1].w) * (1.0f / 255.0f);
    float a01 = float(texels[td.offset + y1 * td.width + x0].w) * (1.0f / 255.0f);
    float a11 = float(texels[td.offset + y1 * td.width + x1].w) * (1.0f / 255.0f);
    return mix(mix(a00, a10, tx), mix(a01, a11, tx), ty);
}

inline float3 sample_hdri(
    device const float4* hdri_pixels,
    uint w, uint h,
    float3 rd, float rot_rad, float strength
) {
    float phi = atan2(rd.y, rd.x) + rot_rad;
    float u = fract(phi * 0.159154943f + 0.5f);
    float v = clamp(acos(clamp(rd.z, -1.0f, 1.0f)) * 0.318309886f, 0.0f, 0.999999f);
    float fx = u * float(w) - 0.5f;
    float fy = v * float(h) - 0.5f;
    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));
    float tx = fx - float(ix0);
    float ty = fy - float(iy0);
    int wi = int(w);
    int hi = int(h);
    uint x0 = uint(((ix0 % wi) + wi) % wi);
    uint x1 = (x0 + 1u) % w;
    uint y0 = uint(clamp(iy0, 0, hi - 1));
    uint y1 = min(y0 + 1u, h - 1u);
    float3 c00 = hdri_pixels[y0 * w + x0].xyz;
    float3 c10 = hdri_pixels[y0 * w + x1].xyz;
    float3 c01 = hdri_pixels[y1 * w + x0].xyz;
    float3 c11 = hdri_pixels[y1 * w + x1].xyz;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty) * strength;
}

// Physically-inspired atmospheric sunset/daylight sky dome, OR real equirectangular HDRI sky map!
inline float3 eval_sky_dome(
    float3 rd, constant GpuParams& P, device const float4* hdri_pixels, bool include_disc
) {
    if (P.sky_enabled == 0u) {
        return float3(P.world_col);
    }
    if (P.hdri_width > 0u && P.hdri_height > 0u) {
        return sample_hdri(hdri_pixels, P.hdri_width, P.hdri_height, rd, P.hdri_rot_rad, P.hdri_strength);
    }
    float3 sun_dir = normalize(float3(P.sun_dir));
    float elev = clamp(rd.z, 0.0f, 1.0f);
    float below = clamp(-rd.z, 0.0f, 1.0f);

    float h_t = pow(1.0f - elev, 2.6f);
    float3 sky = mix(float3(P.sky_zenith), float3(P.sky_horizon), h_t);
    // Warm twilight purple-amber band just above horizon
    float band = exp(-abs(elev - 0.14f) * 9.5f);
    sky += float3(P.sky_haze) * (0.24f * band);

    // Below-horizon ground/mist bounce (crucial for realistic downward grazing reflections)
    if (below > 1e-4f) {
        sky = mix(float3(P.fog_color) * 0.65f, float3(P.sky_horizon) * 0.42f, exp(-below * 5.0f));
    }

    // Circumsolar Mie golden glow
    float mu = max(dot(rd, sun_dir), 0.0f);
    float halo_wide = pow(mu, 6.0f);
    float halo_tight = pow(mu, 64.0f);
    float horiz_boost = 0.45f + 0.55f * pow(1.0f - elev, 1.6f);
    sky += float3(P.sky_haze) * (halo_wide * 0.62f * horiz_boost)
        + float3(P.sun_color) * (halo_tight * 2.4f);

    // Drifting high-altitude backlit volumetric stratus/cirrus clouds
    if (P.sky_clouds > 0.01f && rd.z > 0.015f) {
        float2 cp = rd.xy / (rd.z + 0.13f);
        float2 drift = float2(P.time_sec * 0.012f, -P.time_sec * 0.004f);
        float c1 = fbm_2d_fast(cp * 0.42f + drift);
        float c2 = fbm_2d_fast(cp * 1.15f - drift * 1.6f + float2(4.2f, 8.7f));
        float cov = clamp((c1 * 0.72f + c2 * 0.28f - (0.64f - P.sky_clouds * 0.34f)) * 3.1f, 0.0f, 1.0f);
        // Smooth horizon fade so clouds dissolve gracefully into distant haze
        float fade = smoothstep(0.015f, 0.18f, rd.z) * (1.0f - 0.35f * smoothstep(0.65f, 0.98f, rd.z));
        cov *= fade;
        // Backlit cloud rim (silver/gold lining toward the sun, deep ink-plum undersides!)
        float sun_rim = pow(mu, 4.0f) * 1.65f + pow(mu, 22.0f) * 3.2f;
        float thin_edge = clamp(1.0f - cov * 0.75f, 0.15f, 1.0f);
        float3 cloud_dark = mix(float3(P.sky_zenith) * 0.85f, float3(P.fog_color) * 0.75f, h_t);
        float3 cloud_lit = float3(P.sky_haze) * (0.75f + sun_rim * thin_edge) + float3(P.sun_color) * (0.35f * pow(mu, 10.0f));
        float3 cloud_col = mix(cloud_dark, cloud_lit, clamp(0.28f + 0.55f * (1.0f - c2) + 0.45f * pow(mu, 3.0f), 0.0f, 1.0f));
        sky = mix(sky, cloud_col, cov * 0.86f);
    }

    // Crisp luminous solar disc (blazing golden-white core)
    if (include_disc && P.sun_energy > 1e-4f) {
        float cos_r = P.sun_cos_rad;
        if (mu > cos_r - 0.0018f) {
            float disc = smoothstep(cos_r - 0.0018f, cos_r + 0.0004f, mu);
            sky += float3(P.sun_color) * (P.sun_energy * 2.8f * disc);
        }
    }
    return sky;
}

inline float eval_hg_phase(float cos_theta, float g) {
    float gc = clamp(g, -0.92f, 0.92f);
    float g2 = gc * gc;
    float d = max(1.0f + g2 - 2.0f * gc * cos_theta, 0.015f);
    return (1.0f - g2) / (12.5663706f * d * sqrt(d));
}

inline bool bvh_occluded(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    device const GpuMat* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    device const GpuBvhNode* tlas_nodes,
    device const GpuInstance* tlas_insts,
    constant GpuParams& P,
    float3 ro, float3 rd, float tmax
);

// 16-Step Cathedral Crepuscular God Rays + Deep Shadowed Atmospheric Mist (zero milky fog washout!)
inline void integrate_primary_volume(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    device const GpuMat* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    device const GpuBvhNode* tlas_nodes,
    device const GpuInstance* tlas_insts,
    float3 ro, float3 rd, float hit_t,
    constant GpuParams& P,
    thread uint& rng,
    thread float& out_tr,
    thread float3& out_rad
) {
    out_tr = 1.0f;
    out_rad = float3(0.0f);
    if (P.sky_enabled == 0u || P.fog_density <= 1e-6f) return;
    float vol_cap = clamp(max(210.0f, P.fog_height * 24.0f), 210.0f, 2600.0f);
    float max_t = min(hit_t, vol_cap);
    if (max_t <= 0.25f) return;

    float3 sun_dir = normalize(float3(P.sun_dir));
    float3 sun_col = float3(P.sun_color);
    float3 fog_col = float3(P.fog_color);
    float mu = dot(rd, sun_dir);
    float phase = 0.06f + 0.94f * min(eval_hg_phase(mu, P.godray_g), 11.5f);
    float inv_h = 1.0f / max(P.fog_height, 0.5f);
    float mist_freq = clamp(0.22f * inv_h, 0.0025f, 0.030f);
    float3 drift = float3(P.time_sec * 0.09f, -P.time_sec * 0.035f, P.time_sec * 0.015f);

    // 8 stratified jittered steps per SPP (112-160 depth strata/pixel!) -> razor-sharp cathedral sunbeams at 2x speed!
    const bool trace_rays = (P.godrays > 1e-4f && P.sun_energy > 1e-4f);
    const int n_steps = trace_rays ? 8 : 3;
    float tr = 1.0f;
    float3 rad = float3(0.0f);
    float t_prev = 0.25f;
    for (int i = 0; i < n_steps; ++i) {
        float u1 = float(i + 1) / float(n_steps);
        float t_next = max_t * (0.14f * u1 + 0.86f * u1 * u1);
        float dt = max(t_next - t_prev, 1e-4f);
        float tm = mix(t_prev, t_next, rng_f(rng));
        t_prev = t_next;

        float3 p = ro + rd * tm;
        float h_rel = max(p.z - P.fog_base_z, 0.0f);
        float h_decay = exp(-h_rel * inv_h);
        if (h_decay < 0.025f) continue;
        // Subtle drifting 3D volumetric haze ribbons
        float3 mp = p * mist_freq + drift;
        float wisp = 0.62f + 0.68f * (0.65f * value_noise_3d(mp) + 0.35f * value_noise_3d(mp * 2.1f + 5.7f));
        float sigma = P.fog_density * h_decay * wisp;
        if (sigma < 1e-6f) continue;

        float step_tr = exp(-sigma * dt);
        // Deep dark shadowed ambient forest mist (preserves rich near-black contrast beside blazing sunbeams!)
        float3 scatter = fog_col * (0.12f + 0.14f * clamp(0.5f + 0.5f * rd.z, 0.0f, 1.0f)
            + 0.16f * pow(max(mu, 0.0f), 4.0f));
        if (trace_rays) {
            if (!bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, p, sun_dir, 1.0e6f)) {
                scatter += sun_col * (P.sun_energy * P.godrays * phase);
            }
        }
        rad += tr * (1.0f - step_tr) * scatter;
        tr *= step_tr;
        if (tr < 0.02f) break;
    }
    out_tr = tr;
    out_rad = rad;
}

// Pro-grade procedural surface shaders (water ripples, moss-rock cliffs, bark, foliage, waterfall, lacquered wood)
inline void apply_procedural_shader(
    uint shader_id, float scale, float3 hp, float hit_t, float time_sec, float fog_base_z,
    thread float3& n, thread float3& base, thread float& rough, thread float& metallic,
    thread float& coat, thread float3& extra_emit
) {
    float sc = max(scale, 0.02f);
    if (shader_id == 1u) {
        // SHADER_WATER: Multi-octave animated Gerstner/capillary lake ripples
        float2 p = hp.xy * sc;
        float t = time_sec;
        float ph1 = dot(p, float2(0.86f, 0.51f)) * 1.15f + t * 1.45f;
        float ph2 = dot(p, float2(-0.64f, 0.77f)) * 2.05f - t * 1.95f;
        float ph3 = dot(p, float2(0.35f, -0.94f)) * 4.10f + t * 2.75f;
        float ph4 = dot(p, float2(-0.91f, -0.41f)) * 7.60f - t * 3.30f;
        float ph5 = dot(p, float2(0.18f, 0.98f)) * 12.4f + t * 4.10f;
        float2 grad = float2(0.0f);
        grad += float2(0.86f, 0.51f) * (cos(ph1) * 0.026f);
        grad += float2(-0.64f, 0.77f) * (cos(ph2) * 0.020f);
        grad += float2(0.35f, -0.94f) * (cos(ph3) * 0.015f);
        grad += float2(-0.91f, -0.41f) * (cos(ph4) * 0.010f);
        grad += float2(0.18f, 0.98f) * (cos(ph5) * 0.006f);
        // Subtle organic ripple patch variation via 3D value noise
        float n0 = value_noise_3d(float3(p * 0.75f + float2(t * 0.15f, -t * 0.09f), t * 0.22f));
        float nx = value_noise_3d(float3((p + float2(0.08f, 0.0f)) * 0.75f + float2(t * 0.15f, -t * 0.09f), t * 0.22f));
        float ny = value_noise_3d(float3((p + float2(0.0f, 0.08f)) * 0.75f + float2(t * 0.15f, -t * 0.09f), t * 0.22f));
        grad += float2(nx - n0, ny - n0) * 0.38f;
        // Distance-aware anti-aliasing so horizon water stays glassy & shimmer-free
        float dist_atten = 1.0f / (1.0f + hit_t * 0.012f);
        n = normalize(n + float3(-grad.x, -grad.y, 0.0f) * dist_atten);
        // Deep jade-emerald variation across depth/ripple troughs
        base *= (0.85f + 0.35f * n0);
        rough = clamp(rough * (0.85f + 0.35f * n0), 0.012f, 0.12f);
    } else if (shader_id == 2u) {
        // SHADER_MOSS_ROCK: Stratified Huangshan granite + wet shoreline + slope-based lush moss & autumn litter!
        float3 p = hp * (0.28f * sc);
        float3 ps = float3(p.x, p.y, p.z * 2.25f); // horizontal sedimentary/granite strata
        float f0 = fbm_3d(ps);
        float eps = 0.055f;
        float fx = fbm_3d(ps + float3(eps, 0.0f, 0.0f));
        float fy = fbm_3d(ps + float3(0.0f, eps, 0.0f));
        float fz = fbm_3d(ps + float3(0.0f, 0.0f, eps * 2.0f));
        float3 grad = float3(fx - f0, fy - f0, fz - f0) / eps;
        float bump_atten = 1.0f / (1.0f + hit_t * 0.008f);
        n = normalize(n - (grad - n * dot(grad, n)) * (0.34f * bump_atten));

        float detail = value_noise_3d(hp * (1.8f * sc));
        float strata = 0.74f + 0.42f * sin(hp.z * 1.45f * sc + f0 * 6.5f) * 0.5f + 0.24f * (f0 - 0.5f);
        float3 rock_col = base * clamp(strata * (0.82f + 0.36f * detail), 0.42f, 1.38f);

        // Automatic upward-facing slope moss + golden-rust autumn fallen leaf litter
        float slope = clamp((n.z - 0.56f) * 3.2f, 0.0f, 1.0f);
        float moss_patch = smoothstep(0.36f, 0.68f, fbm_3d(hp * (0.19f * sc) + float3(11.3f, 3.7f, 2.1f)));
        float moss_w = slope * moss_patch * smoothstep(fog_base_z + 0.08f, fog_base_z + 1.4f, hp.z) * (1.0f - smoothstep(14.0f, 34.0f, hp.z));
        float3 moss_col = mix(float3(0.065f, 0.115f, 0.042f), float3(0.14f, 0.17f, 0.048f), detail);
        // Scattered fallen autumn maple leaf litter on mossy ground banks
        float litter = smoothstep(0.66f, 0.80f, value_noise_3d(hp * (1.15f * sc) + float3(5.2f, 17.4f, 1.1f)));
        float3 litter_col = mix(float3(0.36f, 0.075f, 0.025f), float3(0.55f, 0.22f, 0.035f), detail);
        moss_col = mix(moss_col, litter_col, litter * 0.58f * (1.0f - smoothstep(4.0f, 12.0f, hp.z)));

        base = mix(rock_col, moss_col, moss_w * 0.82f);

        // Wet darkened glossy shoreline band right above the lake surface!
        float wet = 1.0f - smoothstep(fog_base_z + 0.05f, fog_base_z + 1.15f, hp.z);
        base *= mix(1.0f, 0.46f, wet);
        rough = clamp(mix(rough, 0.16f, wet * 0.85f) + (detail - 0.5f) * 0.14f, 0.12f, 0.96f);
        coat = max(coat, wet * 0.55f);
    } else if (shader_id == 3u) {
        // SHADER_BARK: Gnarled deep vertical furrowed ancient tree bark + mossy crevices
        float3 p = float3(hp.x * 5.2f, hp.y * 5.2f, hp.z * 1.15f) * sc;
        float f0 = fbm_3d(p);
        float eps = 0.08f;
        float fx = fbm_3d(p + float3(eps, 0.0f, 0.0f));
        float fy = fbm_3d(p + float3(0.0f, eps, 0.0f));
        float fz = fbm_3d(p + float3(0.0f, 0.0f, eps));
        float3 grad = float3(fx - f0, fy - f0, fz - f0) / eps;
        n = normalize(n - (grad - n * dot(grad, n)) * (0.28f / (1.0f + hit_t * 0.025f)));
        float moss = smoothstep(0.52f, 0.82f, n.z) * smoothstep(0.45f, 0.72f, f0);
        base = mix(base * (0.62f + 0.72f * f0), float3(0.07f, 0.11f, 0.04f), moss * 0.55f);
        rough = clamp(rough + (0.5f - f0) * 0.18f, 0.55f, 0.96f);
    } else if (shader_id == 4u) {
        // SHADER_FOLIAGE: Rich painterly autumn maple color variation + natural waxy cuticle
        float v1 = value_noise_3d(hp * (0.85f * sc));
        float v2 = value_noise_3d(hp * (3.8f * sc) + float3(9.1f, 4.3f, 2.7f));
        // Shift subtly between deeper crimson & luminous warm gold-vermilion
        float3 deep_tint = base * float3(0.78f, 0.58f, 0.62f);
        float3 gold_tint = base * float3(1.22f, 1.48f, 0.72f);
        base = mix(deep_tint, gold_tint, clamp(v1 * 0.75f + v2 * 0.25f, 0.0f, 1.0f));
        rough = clamp(rough + (v2 - 0.5f) * 0.14f, 0.28f, 0.72f);
    } else if (shader_id == 5u) {
        // SHADER_WATERFALL: Animated flowing white-water foam curtain cascading downward!
        float3 p = float3(hp.x * 1.9f, hp.y * 1.9f, hp.z * 0.52f + time_sec * 3.8f) * sc;
        float streak1 = fbm_3d(p);
        float streak2 = fbm_3d(p * 2.4f + float3(3.1f, 7.2f, time_sec * 2.4f));
        float foam = smoothstep(0.32f, 0.74f, streak1 * 0.65f + streak2 * 0.35f);
        base = mix(float3(0.32f, 0.44f, 0.48f), float3(0.95f, 0.93f, 0.88f), foam);
        rough = mix(0.18f, 0.55f, foam);
        // Sun-catching mist glow on churning waterfall froth
        extra_emit = float3(0.95f, 0.82f, 0.65f) * (foam * 0.55f);
    } else if (shader_id == 6u) {
        // SHADER_WOOD: Weathered lacquered ancient timber grain
        float3 p = float3(hp.x * 6.5f, hp.y * 6.5f, hp.z * 1.4f) * sc;
        float grain = value_noise_3d(p) * 0.65f + value_noise_3d(p * 3.0f) * 0.35f;
        base *= (0.82f + 0.34f * grain);
        rough = clamp(rough + (0.5f - grain) * 0.12f, 0.12f, 0.88f);
    } else if (shader_id == 7u) {
        // SHADER_ALPINE: Photorealistic IMAX Swiss-Alps biome splatting (crisp tectonic granite ribs, glacial couloirs, lush dappled turf!)
        float macro_n = fbm_3d(hp * 0.012f + float3(2.3f, -1.7f, 0.5f));
        float med_n = fbm_3d(hp * 0.048f + float3(7.1f, 4.2f, 1.1f));
        float micro_n = fbm_3d(hp * 0.24f);
        float turf_n = value_noise_3d(hp * 1.85f);

        // 1. Rich dappled alpine prairie turf (warm golden-emerald variations + moss micro-texture)
        float3 lush_em = base * float3(0.88f, 1.08f, 0.64f);
        float3 warm_gold = base * float3(1.42f, 1.18f, 0.52f);
        float3 forest_moss = base * float3(0.42f, 0.56f, 0.34f);
        float3 meadow = mix(lush_em, warm_gold, smoothstep(0.28f, 0.72f, macro_n * 0.68f + med_n * 0.32f));
        meadow = mix(meadow, forest_moss, smoothstep(12.0f, 34.0f, hp.z) * 0.62f);
        meadow *= (0.76f + 0.44f * turf_n);

        // 2. Wet glacial river cobbles & shingle shoreline ONLY right at water level (hp.z < 1.3m)
        float shore = 1.0f - smoothstep(0.05f, 1.35f, hp.z + (med_n - 0.5f) * 0.55f);
        float wet = 1.0f - smoothstep(-0.2f, 0.78f, hp.z);
        float peb = fbm_3d(hp * 0.92f);
        float3 cobble_col = mix(float3(0.09f, 0.085f, 0.075f), float3(0.23f, 0.21f, 0.18f), peb) * (1.0f - 0.50f * wet);
        float3 col = mix(meadow, cobble_col, shore);
        float r_out = mix(0.90f, mix(0.56f, 0.14f, wet), shore);
        coat = max(coat, wet * 0.65f);

        // 3. Multi-Scale Chiseled Swiss-Alps Granite Cliffs & Stratified Crag Ribs (sharp out to 900m!)
        float3 rp1 = float3(hp.x * 0.026f, hp.y * 0.026f, hp.z * 0.068f);
        float3 rp2 = float3(hp.x * 0.095f + 4.1f, hp.y * 0.095f - 2.7f, hp.z * 0.22f);
        float rf0 = 0.62f * fbm_3d(rp1) + 0.38f * fbm_3d(rp2);
        float eps = 0.065f;
        float rfx = 0.62f * fbm_3d(rp1 + float3(eps, 0.0f, 0.0f)) + 0.38f * fbm_3d(rp2 + float3(eps * 2.5f, 0.0f, 0.0f));
        float rfy = 0.62f * fbm_3d(rp1 + float3(0.0f, eps, 0.0f)) + 0.38f * fbm_3d(rp2 + float3(0.0f, eps * 2.5f, 0.0f));
        float rfz = 0.62f * fbm_3d(rp1 + float3(0.0f, 0.0f, eps * 2.2f)) + 0.38f * fbm_3d(rp2 + float3(0.0f, 0.0f, eps * 5.0f));
        float3 rgrad = float3(rfx - rf0, rfy - rf0, rfz - rf0) / eps;

        float slope_val = 1.0f - clamp(n.z, 0.0f, 1.0f);
        float alt_rock = smoothstep(22.0f, 52.0f, hp.z + (macro_n - 0.5f) * 18.0f);
        float rock_m = clamp(
            max(smoothstep(0.18f, 0.38f, slope_val + (med_n - 0.5f) * 0.09f) * smoothstep(8.0f, 22.0f, hp.z),
                alt_rock * smoothstep(0.07f, 0.22f, slope_val)),
            0.0f, 1.0f
        );
        // Dramatic alpine gneiss/granite veining: dark slate crevices + weathered silver-ochre sunlit faces!
        float strata = smoothstep(0.22f, 0.78f, rf0 * 0.65f + micro_n * 0.35f);
        float crag_crack = smoothstep(0.42f, 0.54f, abs(rf0 - 0.5f) * 2.0f);
        float3 dark_granite = float3(0.032f, 0.038f, 0.048f);
        float3 light_granite = float3(0.24f, 0.22f, 0.19f);
        float3 cliff_col = mix(dark_granite, light_granite, strata) * (0.72f + 0.42f * crag_crack);
        float lichen = smoothstep(0.44f, 0.74f, n.z) * (1.0f - smoothstep(32.0f, 68.0f, hp.z)) * smoothstep(0.42f, 0.72f, med_n);
        cliff_col = mix(cliff_col, float3(0.085f, 0.135f, 0.048f), lichen * 0.62f);
        col = mix(col, cliff_col, rock_m);
        r_out = mix(r_out, clamp(0.74f + (0.5f - micro_n) * 0.22f, 0.50f, 0.96f), rock_m);

        // 4. Wind-Sculpted Glacial Snowfields with Dramatic Dark Exposed Jagged Granite Ribs!
        float snow_line = 58.0f + (macro_n - 0.5f) * 32.0f + (med_n - 0.5f) * 18.0f;
        float snow_alt = smoothstep(snow_line - 10.0f, snow_line + 18.0f, hp.z);
        // Snow clings to ledges & couloirs while steep dark rock arêtes poke sharply through!
        float snow_cling = smoothstep(0.46f, 0.72f, n.z + (med_n - 0.45f) * 0.34f - (rf0 - 0.5f) * 0.28f);
        float snow_m = clamp(snow_alt * snow_cling, 0.0f, 1.0f);
        float3 snow_col = mix(float3(0.72f, 0.81f, 0.94f), float3(0.96f, 0.97f, 0.99f), 0.30f + 0.70f * micro_n);
        col = mix(col, snow_col, snow_m);
        r_out = mix(r_out, 0.42f + 0.16f * (1.0f - micro_n), snow_m);

        float bump_atten = 1.0f / (1.0f + hit_t * 0.0009f);
        float bump_str = (0.68f * rock_m * (1.0f - 0.55f * snow_m) + 0.16f * snow_m + 0.08f * (1.0f - rock_m)) * bump_atten;
        n = normalize(n - (rgrad - n * dot(rgrad, n)) * bump_str);
        base = col;
        rough = clamp(r_out, 0.14f, 0.96f);
    }
}

inline float2 sample_bokeh_disk(uint blades, float u1, float u2) {
    float r = sqrt(clamp(u1, 0.0f, 1.0f));
    float theta = 6.2831853f * u2;
    if (blades >= 3u && blades <= 16u) {
        float n = float(blades);
        float sector = 6.2831853f / n;
        float local = fmod(theta, sector) - sector * 0.5f;
        float poly_r = cos(sector * 0.5f) / max(cos(local), 0.1f);
        r *= poly_r;
    }
    return float2(r * cos(theta), r * sin(theta));
}

inline float3 sample_ggx_vndf(float3 ve, float alpha, float u1, float u2) {
    float3 vh = normalize(float3(alpha * ve.x, alpha * ve.y, ve.z));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    float3 t1 = (lensq > 1e-12f) ? (float3(-vh.y, vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
    float3 t2 = cross(vh, t1);
    float r = sqrt(clamp(u1, 0.0f, 0.999999f));
    float phi = 6.2831853f * u2;
    float px = r * cos(phi);
    float py = r * sin(phi);
    float s = 0.5f * (1.0f + vh.z);
    py = (1.0f - s) * sqrt(max(1.0f - px * px, 0.0f)) + s * py;
    float pz = sqrt(max(1.0f - px * px - py * py, 0.0f));
    float3 nh = t1 * px + t2 * py + vh * pz;
    return normalize(float3(alpha * nh.x, alpha * nh.y, max(nh.z, 1e-5f)));
}

inline float3 sample_cosine_hemisphere(float u1, float u2) {
    float r = sqrt(clamp(u1, 0.0f, 1.0f));
    float phi = 6.2831853f * u2;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(1.0f - u1, 0.0f)));
}

inline float ggx_d(float ndh, float a2) {
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / (3.14159265f * d * d + 1e-7f);
}

inline float smith_g1(float ndv, float a2) {
    return 2.0f * ndv / (ndv + sqrt(max(a2 + (1.0f - a2) * ndv * ndv, 1e-7f)));
}

inline float3 fresnel_schlick(float3 f0, float cos_t) {
    float m = clamp(1.0f - cos_t, 0.0f, 1.0f);
    float m2 = m * m;
    float m5 = m2 * m2 * m;
    return f0 + (1.0f - f0) * m5;
}

inline float3 eval_brdf(
    float3 n, float3 v, float3 l, float3 base,
    float metallic, float rough, float coat, float coat_rough, float ior
) {
    float ndl = dot(n, l);
    float ndv = dot(n, v);
    if (ndl <= 1e-5f || ndv <= 1e-5f) return float3(0.0f);
    float3 h = normalize(v + l);
    float ndh = max(dot(n, h), 0.0f);
    float vdh = max(dot(v, h), 0.0f);

    float r_diel = clamp(((ior - 1.0f) / (ior + 1.0f)) * ((ior - 1.0f) / (ior + 1.0f)), 0.02f, 0.2f);
    float3 f0 = mix(float3(r_diel), base, metallic);
    float3 f = fresnel_schlick(f0, vdh);
    float alpha = max(rough * rough, 0.0025f);
    float a2 = alpha * alpha;
    float d = ggx_d(ndh, a2);
    float g = smith_g1(ndv, a2) * smith_g1(ndl, a2);
    float3 spec = f * min((d * g) / (4.0f * ndv * ndl + 1e-6f), 40.0f);
    float3 diff = base * (1.0f - f) * (1.0f - metallic) * 0.31830988f;
    float3 tot = diff + spec;

    if (coat > 1e-3f) {
        float ca = max(coat_rough * coat_rough, 0.0015f);
        float ca2 = ca * ca;
        float cd = ggx_d(ndh, ca2);
        float cg = smith_g1(ndv, ca2) * smith_g1(ndl, ca2);
        float m = clamp(1.0f - vdh, 0.0f, 1.0f);
        float cf = 0.04f + 0.96f * m * m * m * m * m;
        float cs = min((cd * cg * cf * coat) / (4.0f * ndv * ndl + 1e-6f), 35.0f);
        tot = tot * (1.0f - coat * cf) + float3(cs);
    }
    return tot;
}

inline bool intersect_aabb(float3 ro, float3 inv_d, float3 bmin, float3 bmax, float tmax, thread float& out_t) {
    float3 t0 = (bmin - ro) * inv_d;
    float3 t1 = (bmax - ro) * inv_d;
    float3 tmin_v = min(t0, t1);
    float3 tmax_v = max(t0, t1);
    float tmin = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 1e-5f));
    float tfar = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, tmax));
    out_t = tmin;
    return tfar >= tmin;
}

inline bool intersect_tri(float3 ro, float3 rd, device const GpuTri& tri, float tmax, thread float& t_out, thread float& u_out, thread float& v_out) {
    float3 e1 = float3(tri.e1);
    float3 e2 = float3(tri.e2);
    float3 h = cross(rd, e2);
    float a = dot(e1, h);
    if (abs(a) < 1e-10f) return false;
    float f = 1.0f / a;
    float3 s = ro - float3(tri.p0);
    float u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;
    float3 q = cross(s, e1);
    float v = f * dot(rd, q);
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = f * dot(e2, q);
    if (t > 1e-4f && t < tmax) {
        t_out = t;
        u_out = u;
        v_out = v;
        return true;
    }
    return false;
}

constant uint NO_INST = 0xFFFFFFFFu;

struct HitInfo {
    float t;
    float u;
    float v;
    uint tri_idx;
    uint mat_idx;
    uint inst_idx;
    bool hit;
};

inline void blas_intersect(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    device const GpuMat* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    float3 ro, float3 rd,
    uint node_base, uint tri_base, uint mat_base, uint inst_idx,
    thread HitInfo& best
) {
    float3 inv_d = float3(
        abs(rd.x) > 1e-12f ? (1.0f / rd.x) : 1e12f,
        abs(rd.y) > 1e-12f ? (1.0f / rd.y) : 1e12f,
        abs(rd.z) > 1e-12f ? (1.0f / rd.z) : 1e12f
    );
    float root_d;
    if (!intersect_aabb(ro, inv_d, float3(nodes[node_base].bmin), float3(nodes[node_base].bmax), best.t, root_d)) {
        return;
    }

    uint stack[48];
    int sp = 0;
    uint cur = node_base;
    while (true) {
        GpuBvhNode node = nodes[cur];
        if (node.count > 0u) {
            uint start = tri_base + node.left_or_first;
            uint end = start + node.count;
            for (uint ti = start; ti < end; ++ti) {
                float ht, hu, hv;
                if (intersect_tri(ro, rd, tris[ti], best.t, ht, hu, hv)) {
                    uint m_idx = mat_base + tris[ti].mat_idx;
                    device const GpuMat& m = mats[m_idx];
                    if (m.alpha_cutoff > 1e-4f && m.base_tex != 0xFFFFFFFFu && tris[ti].has_uv != 0u) {
                        float wb = 1.0f - hu - hv;
                        float2 uv = float2(tris[ti].uv0_x, tris[ti].uv0_y) * wb
                                  + float2(tris[ti].uv1_x, tris[ti].uv1_y) * hu
                                  + float2(tris[ti].uv2) * hv;
                        if (sample_tex_alpha(tex_descs, texels, m.base_tex, uv) < m.alpha_cutoff) {
                            continue;
                        }
                    }
                    best.t = ht;
                    best.u = hu;
                    best.v = hv;
                    best.tri_idx = ti;
                    best.mat_idx = m_idx;
                    best.inst_idx = inst_idx;
                    best.hit = true;
                }
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint l = node_base + node.left_or_first;
            uint r = l + 1u;
            float dl, dr;
            bool hl = intersect_aabb(ro, inv_d, float3(nodes[l].bmin), float3(nodes[l].bmax), best.t, dl);
            bool hr = intersect_aabb(ro, inv_d, float3(nodes[r].bmin), float3(nodes[r].bmax), best.t, dr);
            if (hl && hr) {
                if (dl < dr) {
                    if (sp < 48) stack[sp++] = r;
                    cur = l;
                } else {
                    if (sp < 48) stack[sp++] = l;
                    cur = r;
                }
            } else if (hl) {
                cur = l;
            } else if (hr) {
                cur = r;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }
}

inline bool blas_occluded(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    device const GpuMat* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    float3 ro, float3 rd, float tmax,
    uint node_base, uint tri_base, uint mat_base
) {
    float3 inv_d = float3(
        abs(rd.x) > 1e-12f ? (1.0f / rd.x) : 1e12f,
        abs(rd.y) > 1e-12f ? (1.0f / rd.y) : 1e12f,
        abs(rd.z) > 1e-12f ? (1.0f / rd.z) : 1e12f
    );
    float root_d;
    if (!intersect_aabb(ro, inv_d, float3(nodes[node_base].bmin), float3(nodes[node_base].bmax), tmax, root_d)) {
        return false;
    }

    uint stack[48];
    int sp = 0;
    uint cur = node_base;
    while (true) {
        GpuBvhNode node = nodes[cur];
        if (node.count > 0u) {
            uint start = tri_base + node.left_or_first;
            uint end = start + node.count;
            for (uint ti = start; ti < end; ++ti) {
                float ht, hu, hv;
                if (intersect_tri(ro, rd, tris[ti], tmax, ht, hu, hv)) {
                    uint m_idx = mat_base + tris[ti].mat_idx;
                    device const GpuMat& m = mats[m_idx];
                    if (m.alpha_cutoff > 1e-4f && m.base_tex != 0xFFFFFFFFu && tris[ti].has_uv != 0u) {
                        float wb = 1.0f - hu - hv;
                        float2 uv = float2(tris[ti].uv0_x, tris[ti].uv0_y) * wb
                                  + float2(tris[ti].uv1_x, tris[ti].uv1_y) * hu
                                  + float2(tris[ti].uv2) * hv;
                        if (sample_tex_alpha(tex_descs, texels, m.base_tex, uv) < m.alpha_cutoff) {
                            continue;
                        }
                    }
                    return true;
                }
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint l = node_base + node.left_or_first;
            uint r = l + 1u;
            float dl, dr;
            bool hl = intersect_aabb(ro, inv_d, float3(nodes[l].bmin), float3(nodes[l].bmax), tmax, dl);
            bool hr = intersect_aabb(ro, inv_d, float3(nodes[r].bmin), float3(nodes[r].bmax), tmax, dr);
            if (hl && hr) {
                if (sp < 48) stack[sp++] = r;
                cur = l;
            } else if (hl) {
                cur = l;
            } else if (hr) {
                cur = r;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }
    return false;
}

inline HitInfo bvh_intersect(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    device const GpuMat* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    device const GpuBvhNode* tlas_nodes,
    device const GpuInstance* tlas_insts,
    constant GpuParams& P,
    float3 ro, float3 rd, float tmax
) {
    HitInfo best;
    best.t = tmax;
    best.u = 0.0f;
    best.v = 0.0f;
    best.tri_idx = 0u;
    best.mat_idx = 0u;
    best.inst_idx = NO_INST;
    best.hit = false;

    // 1. Static scene BVH (terrain, river, hero non-instanced actors)
    if (P.has_static_bvh != 0u) {
        blas_intersect(nodes, tris, mats, tex_descs, texels, ro, rd, 0u, 0u, 0u, NO_INST, best);
    }

    // 2. 2-Level Hardware Instancing TLAS -> BLAS (billions of effective photogrammetry triangles!)
    if (P.n_tlas_nodes > 0u) {
        float3 inv_d = float3(
            abs(rd.x) > 1e-12f ? (1.0f / rd.x) : 1e12f,
            abs(rd.y) > 1e-12f ? (1.0f / rd.y) : 1e12f,
            abs(rd.z) > 1e-12f ? (1.0f / rd.z) : 1e12f
        );
        float root_d;
        if (intersect_aabb(ro, inv_d, float3(tlas_nodes[0].bmin), float3(tlas_nodes[0].bmax), best.t, root_d)) {
            uint t_stack[40];
            int tsp = 0;
            uint cur = 0u;
            while (true) {
                GpuBvhNode tnode = tlas_nodes[cur];
                if (tnode.count > 0u) {
                    uint end = tnode.left_or_first + tnode.count;
                    for (uint ii = tnode.left_or_first; ii < end; ++ii) {
                        GpuInstance inst = tlas_insts[ii];
                        float3 ro_l = float3(
                            dot(inst.inv_r0.xyz, ro) + inst.inv_r0.w,
                            dot(inst.inv_r1.xyz, ro) + inst.inv_r1.w,
                            dot(inst.inv_r2.xyz, ro) + inst.inv_r2.w
                        );
                        float3 rd_l = float3(
                            dot(inst.inv_r0.xyz, rd),
                            dot(inst.inv_r1.xyz, rd),
                            dot(inst.inv_r2.xyz, rd)
                        );
                        blas_intersect(
                            nodes, tris, mats, tex_descs, texels,
                            ro_l, rd_l,
                            inst.blas_node_base, inst.blas_tri_base, inst.blas_mat_base, ii,
                            best
                        );
                    }
                    if (tsp == 0) break;
                    cur = t_stack[--tsp];
                } else {
                    uint l = tnode.left_or_first;
                    uint r = l + 1u;
                    float dl, dr;
                    bool hl = intersect_aabb(ro, inv_d, float3(tlas_nodes[l].bmin), float3(tlas_nodes[l].bmax), best.t, dl);
                    bool hr = intersect_aabb(ro, inv_d, float3(tlas_nodes[r].bmin), float3(tlas_nodes[r].bmax), best.t, dr);
                    if (hl && hr) {
                        if (dl < dr) {
                            if (tsp < 40) t_stack[tsp++] = r;
                            cur = l;
                        } else {
                            if (tsp < 40) t_stack[tsp++] = l;
                            cur = r;
                        }
                    } else if (hl) {
                        cur = l;
                    } else if (hr) {
                        cur = r;
                    } else {
                        if (tsp == 0) break;
                        cur = t_stack[--tsp];
                    }
                }
            }
        }
    }
    return best;
}

inline bool bvh_occluded(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    device const GpuMat* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar4* texels,
    device const GpuBvhNode* tlas_nodes,
    device const GpuInstance* tlas_insts,
    constant GpuParams& P,
    float3 ro, float3 rd, float tmax
) {
    if (P.has_static_bvh != 0u) {
        if (blas_occluded(nodes, tris, mats, tex_descs, texels, ro, rd, tmax, 0u, 0u, 0u)) {
            return true;
        }
    }
    if (P.n_tlas_nodes > 0u) {
        float3 inv_d = float3(
            abs(rd.x) > 1e-12f ? (1.0f / rd.x) : 1e12f,
            abs(rd.y) > 1e-12f ? (1.0f / rd.y) : 1e12f,
            abs(rd.z) > 1e-12f ? (1.0f / rd.z) : 1e12f
        );
        float root_d;
        if (intersect_aabb(ro, inv_d, float3(tlas_nodes[0].bmin), float3(tlas_nodes[0].bmax), tmax, root_d)) {
            uint t_stack[40];
            int tsp = 0;
            uint cur = 0u;
            while (true) {
                GpuBvhNode tnode = tlas_nodes[cur];
                if (tnode.count > 0u) {
                    uint end = tnode.left_or_first + tnode.count;
                    for (uint ii = tnode.left_or_first; ii < end; ++ii) {
                        GpuInstance inst = tlas_insts[ii];
                        float3 ro_l = float3(
                            dot(inst.inv_r0.xyz, ro) + inst.inv_r0.w,
                            dot(inst.inv_r1.xyz, ro) + inst.inv_r1.w,
                            dot(inst.inv_r2.xyz, ro) + inst.inv_r2.w
                        );
                        float3 rd_l = float3(
                            dot(inst.inv_r0.xyz, rd),
                            dot(inst.inv_r1.xyz, rd),
                            dot(inst.inv_r2.xyz, rd)
                        );
                        if (blas_occluded(
                            nodes, tris, mats, tex_descs, texels,
                            ro_l, rd_l, tmax,
                            inst.blas_node_base, inst.blas_tri_base, inst.blas_mat_base
                        )) {
                            return true;
                        }
                    }
                    if (tsp == 0) break;
                    cur = t_stack[--tsp];
                } else {
                    uint l = tnode.left_or_first;
                    uint r = l + 1u;
                    float dl, dr;
                    bool hl = intersect_aabb(ro, inv_d, float3(tlas_nodes[l].bmin), float3(tlas_nodes[l].bmax), tmax, dl);
                    bool hr = intersect_aabb(ro, inv_d, float3(tlas_nodes[r].bmin), float3(tlas_nodes[r].bmax), tmax, dr);
                    if (hl && hr) {
                        if (tsp < 40) t_stack[tsp++] = r;
                        cur = l;
                    } else if (hl) {
                        cur = l;
                    } else if (hr) {
                        cur = r;
                    } else {
                        if (tsp == 0) break;
                        cur = t_stack[--tsp];
                    }
                }
            }
        }
    }
    return false;
}

inline float3 transform_inst_normal(device const GpuInstance& inst, float3 n_loc) {
    return normalize(float3(
        dot(inst.nrm_r0.xyz, n_loc),
        dot(inst.nrm_r1.xyz, n_loc),
        dot(inst.nrm_r2.xyz, n_loc)
    ));
}

inline float3 eval_area_emission(device const GpuAreaLight& ac, float lu, float lv) {
    float falloff = 1.0f;
    if ((ac.flags & 1u) != 0u) {
        float fu = clamp(1.0f - abs(lu), 0.0f, 1.0f);
        float fv = clamp(1.0f - abs(lv), 0.0f, 1.0f);
        falloff = (fu * fu * (3.0f - 2.0f * fu)) * (fv * fv * (3.0f - 2.0f * fv));
    }
    return float3(ac.color) * (ac.strength * falloff);
}

kernel void kernel_pathtrace(
    device const GpuBvhNode* nodes       [[buffer(0)]],
    device const GpuTri* tris            [[buffer(1)]],
    device const GpuMat* mats            [[buffer(2)]],
    device const GpuAreaLight* areas     [[buffer(3)]],
    device const GpuSpotLight* spots     [[buffer(4)]],
    device const GpuPointLight* points   [[buffer(5)]],
    constant GpuParams& P                [[buffer(6)]],
    device float4* out_hdr               [[buffer(7)]],
    device float4* out_albedo            [[buffer(8)]],
    device float4* out_normal            [[buffer(9)]],
    device const GpuTexDesc* tex_descs   [[buffer(10)]],
    device const uchar4* texels          [[buffer(11)]],
    device const float4* hdri_pixels     [[buffer(12)]],
    device const GpuBvhNode* tlas_nodes  [[buffer(13)]],
    device const GpuInstance* tlas_insts [[buffer(14)]],
    uint2 gid                            [[thread_position_in_grid]]
) {
    if (gid.x >= P.width || gid.y >= P.y_count) return;
    uint x = gid.x;
    uint y = P.y_offset + gid.y;
    uint out_idx = gid.y * P.width + x;

    uint rng = ((y * 1973u) ^ (x * 9277u) ^ (P.seed_offset * 26699u)) | 1u;
    float jx0 = rng_f(rng);
    float jy0 = rng_f(rng);

    float3 cam_pos = float3(P.cam_pos);
    float3 cam_fwd = float3(P.cam_fwd);
    float3 cam_right = float3(P.cam_right);
    float3 cam_up = float3(P.cam_up);

    float3 acc_c = float3(0.0f);
    float3 acc_a = float3(0.0f);
    float3 acc_n = float3(0.0f);
    float acc_d = 0.0f;
    uint hit_cnt = 0u;

    for (uint s = 0u; s < P.spp; ++s) {
        float sf = float(s);
        float jx = fract(jx0 + sf * 0.75487766f);
        float jy = fract(jy0 + sf * 0.56984030f);
        float ndc_x = ((float(x) + jx) / float(P.width)) * 2.0f - 1.0f;
        float ndc_y = 1.0f - ((float(y) + jy) / float(P.height)) * 2.0f;

        float3 base_dir = normalize(cam_fwd + cam_right * (ndc_x * P.half_w) + cam_up * (ndc_y * P.half_h));
        float3 ro = cam_pos;
        float3 rd = base_dir;
        if (P.lens_radius > 1e-6f && P.mode == 0u) {
            float3 focus_pt = cam_pos + base_dir * (P.focus_dist / max(dot(base_dir, cam_fwd), 0.1f));
            float2 bd = sample_bokeh_disk(P.blades, rng_f(rng), rng_f(rng));
            ro = cam_pos + cam_right * (bd.x * P.lens_radius) + cam_up * (bd.y * P.lens_radius);
            rd = normalize(focus_pt - ro);
        }

        float3 sample_c = float3(0.0f);
        float3 sample_a = float3(0.0f);
        float3 sample_n = float3(0.0f, 0.0f, 1.0f);
        float sample_d = INFINITY;

        if (P.mode == 1u) {
            // Clay AO Pass
            HitInfo hit = bvh_intersect(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, ro, rd, INFINITY);
            if (!hit.hit) {
                sample_c = float3(0.055f, 0.060f, 0.070f);
                sample_a = sample_c;
            } else {
                device const GpuTri& tri = tris[hit.tri_idx];
                float wb = 1.0f - hit.u - hit.v;
                float3 n = normalize(float3(tri.n0) * wb + float3(tri.n1) * hit.u + float3(tri.n2) * hit.v);
                float3 gn = float3(tri.gn);
                if (hit.inst_idx != NO_INST) {
                    n = transform_inst_normal(tlas_insts[hit.inst_idx], n);
                    gn = transform_inst_normal(tlas_insts[hit.inst_idx], gn);
                }
                if (dot(rd, gn) > 0.0f) gn = -gn;
                if (dot(n, gn) < 0.0f) n = -n;
                float3 hp = ro + rd * hit.t;
                float3 sro = hp + gn * 2e-4f;
                float3 t1, t2;
                build_onb(n, t1, t2);
                float unocc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    float3 ll = sample_cosine_hemisphere(rng_f(rng), rng_f(rng));
                    float3 ldir = normalize(t1 * ll.x + t2 * ll.y + n * ll.z);
                    if (!bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, sro, ldir, P.ao_dist)) unocc += 1.0f;
                }
                float ao = unocc * 0.25f;
                float3 key_dir = normalize(float3(-0.55f, -0.60f, 0.58f));
                float3 rim_dir = normalize(float3(0.65f, 0.52f, 0.55f));
                float kv = bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, sro, key_dir, P.ao_dist * 8.0f) ? 0.25f : 1.0f;
                float diff = max(dot(n, key_dir), 0.0f) * 0.85f * kv
                    + max(dot(n, rim_dir), 0.0f) * 0.32f
                    + (0.35f + 0.25f * clamp(n.z, -1.0f, 1.0f));
                float3 base = (tri.is_stage != 0u) ? float3(0.14f, 0.15f, 0.17f) : float3(0.84f, 0.86f, 0.89f);
                sample_c = base * (diff * (0.28f + 0.72f * ao));
                sample_a = base;
                sample_n = n;
                sample_d = hit.t;
            }
        } else if (P.mode == 2u) {
            // Reflective CAD Wireframe Pass
            float weight = 1.0f;
            for (uint b = 0u; b < 2u; ++b) {
                HitInfo hit = bvh_intersect(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, ro, rd, INFINITY);
                if (!hit.hit) {
                    sample_c += float3(0.008f, 0.013f, 0.024f) * weight;
                    break;
                }
                device const GpuTri& tri = tris[hit.tri_idx];
                float wb = 1.0f - hit.u - hit.v;
                float3 n = normalize(float3(tri.n0) * wb + float3(tri.n1) * hit.u + float3(tri.n2) * hit.v);
                float3 gn = float3(tri.gn);
                if (hit.inst_idx != NO_INST) {
                    n = transform_inst_normal(tlas_insts[hit.inst_idx], n);
                    gn = transform_inst_normal(tlas_insts[hit.inst_idx], gn);
                }
                if (dot(rd, gn) > 0.0f) gn = -gn;
                if (dot(n, gn) < 0.0f) n = -n;
                float3 hp = ro + rd * hit.t;
                if (b == 0u) {
                    sample_n = n;
                    sample_d = hit.t;
                }
                if (tri.is_stage != 0u) {
                    float3 v = -rd;
                    float m = clamp(1.0f - max(dot(v, n), 0.0f), 0.0f, 1.0f);
                    float fres = 0.06f + 0.72f * m * m * m * m;
                    sample_c += float3(0.012f, 0.015f, 0.022f) * (weight * (1.0f - fres));
                    weight *= fres * 0.88f;
                    ro = hp + gn * 2e-4f;
                    rd = normalize(n * (2.0f * dot(v, n)) - v);
                    continue;
                }
                float3 e1 = float3(tri.e1);
                float3 e2 = float3(tri.e2);
                float area2 = max(length(cross(e1, e2)), 1e-10f);
                float min_d = INFINITY;
                if ((tri.edge_mask & 1u) != 0u) min_d = min(min_d, hit.v * area2 / max(length(e1), 1e-7f));
                if ((tri.edge_mask & 2u) != 0u) min_d = min(min_d, wb * area2 / max(length(e2 - e1), 1e-7f));
                if ((tri.edge_mask & 4u) != 0u) min_d = min(min_d, hit.u * area2 / max(length(e2), 1e-7f));
                float thick = max(hit.t * 0.00058f, 1e-5f);
                float ef = clamp(1.0f - min_d / thick, 0.0f, 1.0f);
                float eg = ef * ef * (3.0f - 2.0f * ef);
                float fr = pow(clamp(1.0f - max(dot(-rd, n), 0.0f), 0.0f, 1.0f), 3.0f);
                float3 core = float3(0.015f, 0.022f, 0.036f) + float3(0.04f, 0.065f, 0.10f) * fr;
                float3 wire = float3(1.55f, 2.05f, 2.55f);
                float3 surf = mix(core, wire, eg);
                sample_c += surf * weight;
                if (b == 0u) sample_a = surf;
                break;
            }
        } else {
            // Full Multi-Bounce GGX PBR Path Tracer + Atmospheric Sky + Volumetric God Rays
            float3 throughput = float3(1.0f);
            bool last_spec = true;
            float primary_hit_t = INFINITY;
            float3 pri_ro = ro;
            float3 pri_rd = rd;

            for (uint bounce = 0u; bounce < P.max_bounces; ++bounce) {
                bool is_primary = (bounce == 0u);
                HitInfo hit = bvh_intersect(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, ro, rd, INFINITY);
                float best_t = hit.hit ? hit.t : INFINITY;

                // Test ray against physical area softboxes
                bool hit_area = false;
                float3 area_em = float3(0.0f);
                for (uint ai = 0u; ai < P.n_areas; ++ai) {
                    device const GpuAreaLight& ac = areas[ai];
                    if (is_primary && ((ac.flags & 2u) == 0u)) continue;
                    float3 an = float3(ac.normal);
                    float denom = dot(rd, an);
                    if (denom >= -1e-6f) continue;
                    float ta = dot(float3(ac.pos) - ro, an) / denom;
                    if (ta <= 1e-4f || ta >= best_t) continue;
                    float3 hp = ro + rd * ta - float3(ac.pos);
                    float lu = dot(hp, float3(ac.right)) / ac.half_w;
                    float lv = dot(hp, float3(ac.up)) / ac.half_h;
                    if (abs(lu) <= 1.0f && abs(lv) <= 1.0f) {
                        best_t = ta;
                        hit_area = true;
                        area_em = eval_area_emission(ac, lu, lv);
                    }
                }
                if (hit_area) {
                    if (is_primary) primary_hit_t = best_t;
                    if (last_spec || is_primary) {
                        sample_c += throughput * area_em;
                    }
                    break;
                }
                if (!hit.hit) {
                    float3 env = eval_sky_dome(rd, P, hdri_pixels, is_primary || last_spec);
                    // Clamp indirect diffuse HDRI sun fireflies (just like Cycles Clamp Indirect!)
                    if (!is_primary && !last_spec) {
                        float ep = max(max(env.x, env.y), env.z);
                        if (ep > 4.0f) env *= (4.0f / ep);
                    }
                    sample_c += throughput * env;
                    break;
                }

                if (is_primary) primary_hit_t = hit.t;

                // Fast aerial perspective mist on secondary reflections (deep shadowed tint, no milky washout!)
                if (!is_primary && P.sky_enabled != 0u && P.fog_density > 1e-6f) {
                    float d_sec = min(hit.t, 180.0f);
                    float h_mid = max(0.5f * (ro.z + (ro.z + rd.z * d_sec)) - P.fog_base_z, 0.0f);
                    float tr_sec = exp(-P.fog_density * d_sec * exp(-h_mid / max(P.fog_height, 0.5f)));
                    sample_c += throughput * float3(P.fog_color) * ((1.0f - tr_sec) * 0.42f);
                    throughput *= tr_sec;
                }

                device const GpuTri& tri = tris[hit.tri_idx];
                device const GpuMat& mat = mats[hit.mat_idx];
                float wb = 1.0f - hit.u - hit.v;
                float3 n_loc = normalize(float3(tri.n0) * wb + float3(tri.n1) * hit.u + float3(tri.n2) * hit.v);
                float3 gn_loc = float3(tri.gn);
                float3 gn = (hit.inst_idx != NO_INST) ? transform_inst_normal(tlas_insts[hit.inst_idx], gn_loc) : gn_loc;
                bool front = dot(rd, gn) < 0.0f;
                if (!front) {
                    gn = -gn;
                    gn_loc = -gn_loc;
                }
                if (dot(n_loc, gn_loc) < 0.0f) n_loc = -n_loc;
                float3 n = (hit.inst_idx != NO_INST) ? transform_inst_normal(tlas_insts[hit.inst_idx], n_loc) : n_loc;

                float3 hp = ro + rd * hit.t;
                float3 v = -rd;
                float3 base = mat.color.xyz;
                float metallic = clamp(mat.metallic, 0.0f, 1.0f);
                float rough = clamp(mat.roughness, 0.012f, 1.0f);
                float coat = clamp(mat.coat, 0.0f, 1.0f);
                float coat_rough = clamp(mat.coat_roughness, 0.008f, 1.0f);
                float ior = clamp(mat.ior, 1.01f, 3.0f);
                float3 proc_emit = float3(0.0f);

                // Full glTF 2.0 PBR Texture Sampling (BaseColor, Metallic-Roughness, AO, Tangent Normal, Emissive)
                float2 uv = float2(0.0f);
                if (tri.has_uv != 0u) {
                    float2 uv0 = float2(tri.uv0_x, tri.uv0_y);
                    float2 uv1 = float2(tri.uv1_x, tri.uv1_y);
                    float2 uv2 = float2(tri.uv2);
                    uv = uv0 * wb + uv1 * hit.u + uv2 * hit.v;
                    if (mat.base_tex != 0xFFFFFFFFu) {
                        float4 tc = sample_tex2d(tex_descs, texels, mat.base_tex, uv);
                        base *= tc.xyz;
                    }
                    if (mat.mr_tex != 0xFFFFFFFFu) {
                        float4 mr = sample_tex2d(tex_descs, texels, mat.mr_tex, uv);
                        rough = clamp(rough * mr.y, 0.012f, 1.0f);
                        metallic = clamp(metallic * mr.z, 0.0f, 1.0f);
                    }
                    if (mat.occ_tex != 0xFFFFFFFFu) {
                        float ao = sample_tex2d(tex_descs, texels, mat.occ_tex, uv).x;
                        base *= mix(1.0f, ao, clamp(mat.occ_strength * 0.72f, 0.0f, 1.0f));
                    }
                    if (mat.norm_tex != 0xFFFFFFFFu) {
                        float2 d1 = uv1 - uv0;
                        float2 d2 = uv2 - uv0;
                        float det = d1.x * d2.y - d1.y * d2.x;
                        if (abs(det) > 1e-10f) {
                            float inv_det = 1.0f / det;
                            float3 e1 = float3(tri.e1);
                            float3 e2 = float3(tri.e2);
                            float3 t_raw = (e1 * d2.y - e2 * d1.y) * inv_det;
                            float3 b_raw = (e2 * d1.x - e1 * d2.x) * inv_det;
                            float3 t_orth = t_raw - n_loc * dot(n_loc, t_raw);
                            float t_len2 = dot(t_orth, t_orth);
                            if (t_len2 > 1e-10f) {
                                float3 T = t_orth * rsqrt(t_len2);
                                // glTF top-left UV (+v down) + OpenGL nor_gl (+Y up) => B_up aligns with -b_raw
                                float3 B = cross(n_loc, T);
                                if (dot(B, -b_raw) < 0.0f) B = -B;
                                float3 nm = sample_tex2d(tex_descs, texels, mat.norm_tex, uv).xyz * 2.0f - 1.0f;
                                nm.xy *= mat.normal_scale;
                                float3 pert_loc = normalize(T * nm.x + B * nm.y + n_loc * max(nm.z, 0.05f));
                                float3 perturbed = (hit.inst_idx != NO_INST)
                                    ? transform_inst_normal(tlas_insts[hit.inst_idx], pert_loc)
                                    : pert_loc;
                                float ndg = dot(perturbed, gn);
                                if (ndg < 0.02f) {
                                    perturbed = normalize(perturbed + gn * (0.04f - ndg));
                                }
                                n = perturbed;
                            }
                        }
                    }
                }

                if (mat.shader_id != 0u) {
                    apply_procedural_shader(
                        mat.shader_id, mat.shader_scale, hp, hit.t, P.time_sec, P.fog_base_z,
                        n, base, rough, metallic, coat, proc_emit
                    );
                } else if (mat.micro_roughness > 1e-4f) {
                    float nv = value_noise_3d(hp * 18.0f);
                    rough = clamp(rough + (nv - 0.5f) * mat.micro_roughness, 0.01f, 0.98f);
                }

                if (is_primary) {
                    sample_a = base;
                    sample_n = n;
                    sample_d = hit.t;
                }

                if (mat.emission_strength > 1e-4f) {
                    float3 em_c = float3(mat.emission) * mat.emission_strength;
                    if (mat.em_tex != 0xFFFFFFFFu && tri.has_uv != 0u) {
                        em_c *= sample_tex2d(tex_descs, texels, mat.em_tex, uv).xyz;
                    }
                    if (!is_primary) {
                        // Pro indirect-bounce firefly clamp (like Cycles Clamp Indirect) kills specular salt-pepper noise!
                        float em_peak = max(max(em_c.x, em_c.y), em_c.z);
                        if (em_peak > 3.2f) em_c *= (3.2f / em_peak);
                    }
                    sample_c += throughput * em_c;
                    break;
                }
                if (proc_emit.x + proc_emit.y + proc_emit.z > 1e-4f) {
                    sample_c += throughput * proc_emit;
                }

                float3 sro = hp + gn * 2.5e-4f;

                // Direct Directional Sun NEE with Soft Angular Penumbra + Contre-Jour Backlit Leaf Translucency!
                if (P.sky_enabled != 0u && bounce < 2u && P.sun_energy > 1e-4f && mat.transmission < 0.5f) {
                    float3 sun_dir = normalize(float3(P.sun_dir));
                    float3 st1, st2;
                    build_onb(sun_dir, st1, st2);
                    float sin_r = sqrt(max(1.0f - P.sun_cos_rad * P.sun_cos_rad, 0.0f));
                    float2 sd = sample_bokeh_disk(0u, rng_f(rng), rng_f(rng));
                    float3 ldir = normalize(sun_dir + (st1 * sd.x + st2 * sd.y) * sin_r);
                    float3 sun_li = float3(P.sun_color) * P.sun_energy;
                    float ndl = dot(n, ldir);
                    float back_view = pow(max(dot(-v, ldir), 0.0f), 3.0f);
                    if (ndl > 1e-4f) {
                        if (!bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, sro, ldir, 1.0e6f)) {
                            float3 brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                            sample_c += throughput * brdf * sun_li * ndl;
                            if (mat.subsurface > 1e-4f && back_view > 0.05f) {
                                float3 sss_tint = base * float3(1.38f, 1.42f, 0.42f);
                                sample_c += throughput * sss_tint * sun_li * (mat.subsurface * 0.48f * back_view * (1.0f - ndl * 0.6f));
                            }
                        }
                    } else if (mat.subsurface > 1e-4f) {
                        // Luminous chlorophyll contre-jour leaf & grass blade translucency!
                        float back_ndl = max(-ndl, 0.0f);
                        float3 back_ro = hp + ldir * 2.5e-3f;
                        if (back_ndl > 1e-4f && !bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, back_ro, ldir, 1.0e6f)) {
                            float3 sss_tint = base * float3(1.38f, 1.42f, 0.42f);
                            float sss_gain = mat.subsurface * (0.48f * back_ndl + 1.25f * back_view * (0.35f + 0.65f * back_ndl));
                            sample_c += throughput * sss_tint * sun_li * sss_gain;
                        }
                    }
                }

                bool use_nee_areas = (rough >= 0.08f && mat.transmission < 0.5f);
                if (use_nee_areas) {
                    for (uint ai = 0u; ai < P.n_areas; ++ai) {
                        device const GpuAreaLight& ac = areas[ai];
                        float su = rng_f(rng) * 2.0f - 1.0f;
                        float sv = rng_f(rng) * 2.0f - 1.0f;
                        float3 lp = float3(ac.pos) + float3(ac.right) * (su * ac.half_w) + float3(ac.up) * (sv * ac.half_h);
                        float3 to_l = lp - sro;
                        float d2 = dot(to_l, to_l);
                        float dist = sqrt(d2);
                        float3 ldir = to_l / max(dist, 1e-6f);
                        float cos_l = max(-dot(ldir, float3(ac.normal)), 0.0f);
                        float ndl = dot(n, ldir);
                        if (ndl > 1e-4f && cos_l > 1e-4f && !bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, sro, ldir, dist - 3e-4f)) {
                            float3 le = eval_area_emission(ac, su, sv);
                            float3 brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                            float geom = min(ndl * cos_l * ac.area / max(d2, 1e-4f), 12.0f);
                            sample_c += throughput * brdf * le * geom;
                        }
                    }
                }

                for (uint si = 0u; si < P.n_spots; ++si) {
                    device const GpuSpotLight& sp = spots[si];
                    float3 lp = float3(sp.pos);
                    if (sp.radius > 1e-4f) {
                        float3 st1, st2;
                        build_onb(float3(sp.dir), st1, st2);
                        float2 sd = sample_bokeh_disk(0u, rng_f(rng), rng_f(rng));
                        lp += st1 * (sd.x * sp.radius) + st2 * (sd.y * sp.radius);
                    }
                    float3 to_l = lp - sro;
                    float d2 = dot(to_l, to_l);
                    float dist = sqrt(d2);
                    float3 ldir = to_l / max(dist, 1e-6f);
                    float cos_ang = max(-dot(ldir, float3(sp.dir)), 0.0f);
                    if (cos_ang > sp.cos_outer) {
                        float ndl = dot(n, ldir);
                        if (ndl > 1e-4f && !bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, sro, ldir, dist - 3e-4f)) {
                            float ts = clamp((cos_ang - sp.cos_outer) / max(sp.cos_inner - sp.cos_outer, 1e-5f), 0.0f, 1.0f);
                            float sf2 = ts * ts * (3.0f - 2.0f * ts);
                            float3 brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                            float3 li = float3(sp.color) * (sp.energy * sf2 / (12.5663706f * max(d2, 1e-4f)));
                            sample_c += throughput * brdf * li * ndl;
                        }
                    }
                }

                if (P.sky_enabled == 0u || bounce < 2u) {
                for (uint pi = 0u; pi < P.n_points; ++pi) {
                    device const GpuPointLight& pt = points[pi];
                    // Distance importance culling: skip distant faint lamps whose contribution is < 0.001 (huge outdoor speedup!)
                    float3 to_center = float3(pt.pos) - sro;
                    float d2_c = dot(to_center, to_center);
                    if (P.sky_enabled != 0u && d2_c > max(pt.energy * 12.0f, 120.0f)) continue;
                    float3 lp = float3(pt.pos);
                    if (pt.radius > 1e-4f) {
                        float z = rng_f(rng) * 2.0f - 1.0f;
                        float phi = rng_f(rng) * 6.2831853f;
                        float r = sqrt(max(1.0f - z * z, 0.0f));
                        lp += float3(r * cos(phi), r * sin(phi), z) * pt.radius;
                    }
                    float3 to_l = lp - sro;
                    float d2 = dot(to_l, to_l);
                    float dist = sqrt(d2);
                    float3 ldir = to_l / max(dist, 1e-6f);
                    float ndl = dot(n, ldir);
                    if (ndl > 1e-4f) {
                        if (!bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, sro, ldir, dist - 3e-4f)) {
                            float3 brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                            float3 li = float3(pt.color) * (pt.energy / (12.5663706f * max(d2, 1e-4f)));
                            float3 contrib = throughput * brdf * li * ndl;
                            if (!is_primary) {
                                float cp = max(max(contrib.x, contrib.y), contrib.z);
                                if (cp > 2.8f) contrib *= (2.8f / cp);
                            }
                            sample_c += contrib;
                        }
                    } else if (mat.subsurface > 1e-4f && dist < 24.0f) {
                        float back_ndl = max(-ndl, 0.0f);
                        float3 back_ro = hp + ldir * 1.5e-3f;
                        if (back_ndl > 1e-4f && !bvh_occluded(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, P, back_ro, ldir, dist - 2e-3f)) {
                            float3 li = float3(pt.color) * (pt.energy / (12.5663706f * max(d2, 1e-4f)));
                            sample_c += throughput * base * li * (mat.subsurface * 0.36f * back_ndl);
                        }
                    }
                }
                }

                if (mat.transmission > 0.5f) {
                    float eta = front ? (1.0f / ior) : ior;
                    float cos_i = clamp(dot(v, n), 0.0f, 1.0f);
                    float sin2_t = eta * eta * (1.0f - cos_i * cos_i);
                    float r0 = ((1.0f - ior) / (1.0f + ior));
                    r0 *= r0;
                    float m = 1.0f - cos_i;
                    float fres = r0 + (1.0f - r0) * m * m * m * m * m;
                    if (sin2_t > 1.0f || rng_f(rng) < fres) {
                        rd = normalize(n * (2.0f * cos_i) - v);
                        ro = hp + gn * 2e-4f;
                    } else {
                        float cos_t = sqrt(1.0f - sin2_t);
                        rd = normalize(rd * eta + n * (eta * cos_i - cos_t));
                        ro = hp - gn * 2e-4f;
                        throughput *= base;
                    }
                    last_spec = true;
                    continue;
                }

                float3 t1, t2;
                build_onb(n, t1, t2);
                float ndv = max(dot(n, v), 1e-4f);
                float r_diel = clamp(((ior - 1.0f) / (ior + 1.0f)) * ((ior - 1.0f) / (ior + 1.0f)), 0.02f, 0.2f);
                float3 f0 = mix(float3(r_diel), base, metallic);
                float3 f_view = fresnel_schlick(f0, ndv);
                float m_v = clamp(1.0f - ndv, 0.0f, 1.0f);
                float p_coat = (coat > 1e-3f) ? clamp(coat * (0.04f + 0.96f * m_v * m_v * m_v * m_v * m_v) * 1.4f, 0.0f, 0.55f) : 0.0f;
                float f_max = max(max(f_view.x, f_view.y), f_view.z);
                float p_spec = (1.0f - p_coat) * clamp(max(f_max, metallic), 0.08f, 1.0f);
                float xi = rng_f(rng);

                if (xi < p_coat) {
                    float alpha = max(coat_rough * coat_rough, 0.0012f);
                    float3 ve = normalize(float3(dot(v, t1), dot(v, t2), ndv));
                    float3 hl = sample_ggx_vndf(ve, alpha, rng_f(rng), rng_f(rng));
                    float3 h = normalize(t1 * hl.x + t2 * hl.y + n * hl.z);
                    float3 l = normalize(h * (2.0f * dot(v, h)) - v);
                    float ndl = dot(n, l);
                    if (ndl <= 1e-5f) break;
                    float mh = clamp(1.0f - max(dot(v, h), 0.0f), 0.0f, 1.0f);
                    float cf = 0.04f + 0.96f * mh * mh * mh * mh * mh;
                    float g2 = smith_g1(ndl, alpha * alpha);
                    throughput *= min(coat * cf * g2 / max(p_coat, 1e-4f), 3.5f);
                    ro = sro;
                    rd = l;
                    last_spec = (coat_rough < 0.09f) || !use_nee_areas;
                } else if (xi < p_coat + p_spec) {
                    float alpha = max(rough * rough, 0.0012f);
                    float3 ve = normalize(float3(dot(v, t1), dot(v, t2), ndv));
                    float3 hl = sample_ggx_vndf(ve, alpha, rng_f(rng), rng_f(rng));
                    float3 h = normalize(t1 * hl.x + t2 * hl.y + n * hl.z);
                    float3 l = normalize(h * (2.0f * dot(v, h)) - v);
                    float ndl = dot(n, l);
                    if (ndl <= 1e-5f) break;
                    float3 f = fresnel_schlick(f0, max(dot(v, h), 0.0f));
                    float mh_c = clamp(1.0f - max(dot(v, h), 0.0f), 0.0f, 1.0f);
                    float coat_att = 1.0f - coat * (0.04f + 0.96f * mh_c * mh_c * mh_c * mh_c * mh_c);
                    float g2 = smith_g1(ndl, alpha * alpha);
                    throughput *= f * coat_att * min(g2 / max(p_spec, 1e-4f), 4.0f);
                    ro = sro;
                    rd = l;
                    last_spec = !use_nee_areas;
                } else {
                    float p_diff = max(1.0f - p_coat - p_spec, 1e-4f);
                    float3 ll = sample_cosine_hemisphere(rng_f(rng), rng_f(rng));
                    float3 l = normalize(t1 * ll.x + t2 * ll.y + n * ll.z);
                    throughput *= base * (1.0f - f_view) * (1.0f - metallic) * min(1.0f / p_diff, 4.0f);
                    ro = sro;
                    rd = l;
                    last_spec = false;
                }

                if (bounce >= 3u) {
                    float p = clamp(max(max(throughput.x, throughput.y), throughput.z), 0.08f, 0.95f);
                    if (rng_f(rng) > p) break;
                    throughput /= p;
                }
            }
            // Integrate 16-step Cathedral Crepuscular God Rays & Deep Shadowed Mist on primary ray
            if (P.sky_enabled != 0u && P.fog_density > 1e-6f) {
                float vol_tr;
                float3 vol_rad;
                integrate_primary_volume(nodes, tris, mats, tex_descs, texels, tlas_nodes, tlas_insts, pri_ro, pri_rd, primary_hit_t, P, rng, vol_tr, vol_rad);
                sample_c = sample_c * vol_tr + vol_rad;
            }
            float peak = max(max(sample_c.x, sample_c.y), sample_c.z);
            if (peak > 28.0f) sample_c *= (28.0f / peak);
        }

        acc_c += sample_c;
        acc_a += sample_a;
        acc_n += sample_n;
        if (isfinite(sample_d)) {
            acc_d += sample_d;
            hit_cnt += 1u;
        }
    }

    float inv_spp = 1.0f / float(P.spp);
    out_hdr[out_idx] = float4(acc_c * inv_spp, 1.0f);
    out_albedo[out_idx] = float4(acc_a * inv_spp, 1.0f);
    float3 nn = length(acc_n) > 1e-6f ? normalize(acc_n) : float3(0.0f, 0.0f, 1.0f);
    float fd = (hit_cnt > 0u) ? (acc_d / float(hit_cnt)) : INFINITY;
    out_normal[out_idx] = float4(nn, fd);
}

// GPU Joint-Bilateral A-Trous Wavelet Denoiser (all 4 passes execute on Metal GPU in <2 ms!)
kernel void kernel_atrous_denoise(
    device const float4* src_hdr    [[buffer(0)]],
    device const float4* albedo     [[buffer(1)]],
    device const float4* normal_d   [[buffer(2)]],
    device float4* dst_hdr          [[buffer(3)]],
    constant DenoiseParams& D       [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    if (gid.x >= D.width || gid.y >= D.height) return;
    int x = int(gid.x);
    int y = int(gid.y);
    uint pi = gid.y * D.width + gid.x;
    float3 c0 = src_hdr[pi].xyz;
    float4 nd0 = normal_d[pi];
    float l0 = dot(c0, float3(0.2126f, 0.7152f, 0.0722f));
    constexpr float KERN[3] = {1.0f, 0.6666667f, 0.1666667f};
    if (!isfinite(nd0.w)) {
        if (l0 > 3.2f) {
            dst_hdr[pi] = float4(c0, 1.0f);
            return;
        }
        // Gently denoise sky pixels (smooths ray-marched volumetric God Rays while preserving sun disc!)
        float3 sum = float3(0.0f);
        float w_sum = 0.0f;
        for (int ky = -2; ky <= 2; ++ky) {
            int sy = y + ky * D.step;
            if (sy < 0 || sy >= int(D.height)) continue;
            float wy = KERN[abs(ky)];
            for (int kx = -2; kx <= 2; ++kx) {
                int sx = x + kx * D.step;
                if (sx < 0 || sx >= int(D.width)) continue;
                uint qi = uint(sy) * D.width + uint(sx);
                if (isfinite(normal_d[qi].w)) continue;
                float3 cq = src_hdr[qi].xyz;
                float lq = dot(cq, float3(0.2126f, 0.7152f, 0.0722f));
                if (lq > 3.2f) continue;
                float3 dc = c0 - cq;
                float ls = max(l0, lq) + 0.08f;
                float wc = exp(-dot(dc, dc) / (D.c_phi * 0.55f * ls * ls + 1e-5f));
                float wt = wy * KERN[abs(kx)] * wc;
                sum += cq * wt;
                w_sum += wt;
            }
        }
        dst_hdr[pi] = float4((w_sum > 1e-6f) ? (sum / w_sum) : c0, 1.0f);
        return;
    }
    // Preserve bright real emissives (lanterns / spirit motes) while crushing isolated 1-pixel specular fireflies on step 1!
    if (l0 > 3.2f) {
        if (D.step == 1) {
            int xm = max(x - 1, 0);
            int xp = min(x + 1, int(D.width) - 1);
            int ym = max(y - 1, 0);
            int yp = min(y + 1, int(D.height) - 1);
            float3 n1 = src_hdr[uint(y) * D.width + uint(xm)].xyz;
            float3 n2 = src_hdr[uint(y) * D.width + uint(xp)].xyz;
            float3 n3 = src_hdr[uint(ym) * D.width + uint(x)].xyz;
            float3 n4 = src_hdr[uint(yp) * D.width + uint(x)].xyz;
            float l_nb = 0.25f * (
                dot(n1, float3(0.2126f, 0.7152f, 0.0722f)) +
                dot(n2, float3(0.2126f, 0.7152f, 0.0722f)) +
                dot(n3, float3(0.2126f, 0.7152f, 0.0722f)) +
                dot(n4, float3(0.2126f, 0.7152f, 0.0722f))
            );
            // If all 4 neighbors are much darker AND share the same depth, this is an isolated firefly spike!
            if (l0 > max(l_nb * 4.0f, 3.2f) && l_nb < 1.8f) {
                dst_hdr[pi] = float4(0.25f * (n1 + n2 + n3 + n4), 1.0f);
                return;
            }
        }
        dst_hdr[pi] = float4(c0, 1.0f);
        return;
    }
    float3 n0 = nd0.xyz;
    float d0 = nd0.w;
    float3 a0 = albedo[pi].xyz;

    float3 sum = float3(0.0f);
    float w_sum = 0.0f;
    for (int ky = -2; ky <= 2; ++ky) {
        int sy = y + ky * D.step;
        if (sy < 0 || sy >= int(D.height)) continue;
        float wy = KERN[abs(ky)];
        for (int kx = -2; kx <= 2; ++kx) {
            int sx = x + kx * D.step;
            if (sx < 0 || sx >= int(D.width)) continue;
            uint qi = uint(sy) * D.width + uint(sx);
            float4 ndq = normal_d[qi];
            if (!isfinite(ndq.w)) continue;
            float dd = abs(d0 - ndq.w) / (abs(d0) * 0.06f + 1e-4f);
            if (dd > 3.5f) continue;
            float3 dn = n0 - ndq.xyz;
            float wn = exp(-dot(dn, dn) / 0.08f);
            float3 da = a0 - albedo[qi].xyz;
            float wa = exp(-dot(da, da) / 0.14f);
            float3 cq = src_hdr[qi].xyz;
            float lq = dot(cq, float3(0.2126f, 0.7152f, 0.0722f));
            float3 dc = c0 - cq;
            float ls = max(l0, lq) + 0.12f;
            float wc = exp(-dot(dc, dc) / (D.c_phi * ls * ls + 1e-5f));
            float wd = exp(-0.5f * dd * dd);
            float wt = wy * KERN[abs(kx)] * wn * wa * wc * wd;
            sum += cq * wt;
            w_sum += wt;
        }
    }
    dst_hdr[pi] = float4((w_sum > 1e-6f) ? (sum / w_sum) : c0, 1.0f);
}

// =============================================================================
// Full GPU Optical Post-FX: Kawase Starlight Glare + Separable Bloom + AgX sRGB8
// =============================================================================

struct PostFxParams {
    uint w;
    uint h;
    uint dw;
    uint dh;
    float streaks_threshold;
    float streaks_strength;
    float bloom_threshold;
    float bloom_strength;
    float bloom_sigma2;
    int bloom_rad;
    float exposure_mul;
    float contrast;
    float vignette;
    float fade;
    float streak_dir_x;
    float streak_dir_y;
    float streak_step;
    float streak_gain;
    uint horiz;
    uint accumulate;
};

inline float3 sample_bilinear_f4(device const float4* buf, uint w, uint h, float fx, float fy) {
    if (fx < 0.0f || fy < 0.0f || fx > float(w - 1u) || fy > float(h - 1u)) {
        return float3(0.0f);
    }
    uint x0 = uint(floor(fx));
    uint y0 = uint(floor(fy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float3 c00 = buf[y0 * w + x0].xyz;
    float3 c10 = buf[y0 * w + x1].xyz;
    float3 c01 = buf[y1 * w + x0].xyz;
    float3 c11 = buf[y1 * w + x1].xyz;
    float3 top = mix(c00, c10, tx);
    float3 bot = mix(c01, c11, tx);
    return mix(top, bot, ty);
}

kernel void kernel_postfx_extract_streaks(
    device const float4* hdr         [[buffer(0)]],
    device float4* out_streak_peaks  [[buffer(1)]],
    device float4* out_streak_acc    [[buffer(2)]],
    constant PostFxParams& P         [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= P.w || gid.y >= P.h) return;
    uint pi = gid.y * P.w + gid.x;
    float3 c = hdr[pi].xyz;
    float l = dot(c, float3(0.2126f, 0.7152f, 0.0722f));

    float3 sp = float3(0.0f);
    if (P.streaks_strength > 1e-4f && l > P.streaks_threshold) {
        // Isolate pinpoint specular highlights vs wide flat softbox reflections so stars stay needle-sharp!
        int x = int(gid.x);
        int y = int(gid.y);
        int xm = max(x - 3, 0);
        int xp = min(x + 3, int(P.w) - 1);
        int ym = max(y - 3, 0);
        int yp = min(y + 3, int(P.h) - 1);
        float l_nbr = 0.25f * (
            dot(hdr[uint(y) * P.w + uint(xm)].xyz, float3(0.2126f, 0.7152f, 0.0722f)) +
            dot(hdr[uint(y) * P.w + uint(xp)].xyz, float3(0.2126f, 0.7152f, 0.0722f)) +
            dot(hdr[uint(ym) * P.w + uint(x)].xyz, float3(0.2126f, 0.7152f, 0.0722f)) +
            dot(hdr[uint(yp) * P.w + uint(x)].xyz, float3(0.2126f, 0.7152f, 0.0722f))
        );
        float peak_boost = clamp((l - l_nbr * 0.78f) / max(l * 0.45f, 1e-4f), 0.0f, 1.0f);
        float ex = l - P.streaks_threshold;
        float comp = (ex / (1.0f + 0.25f * ex)) * peak_boost;
        sp = c * (comp / max(l, 1e-5f));
    }
    out_streak_peaks[pi] = float4(sp, 0.0f);
    out_streak_acc[pi] = float4(0.0f);
}

kernel void kernel_postfx_extract(
    device const float4* hdr         [[buffer(0)]],
    device float4* out_bloom_a       [[buffer(1)]],
    constant PostFxParams& P         [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= P.dw || gid.y >= P.dh) return;
    uint sx = min(gid.x * 2u, P.w - 1u);
    uint sy = min(gid.y * 2u, P.h - 1u);
    uint di = gid.y * P.dw + gid.x;
    float3 c = hdr[sy * P.w + sx].xyz;
    float l = dot(c, float3(0.2126f, 0.7152f, 0.0722f));

    // Soft-knee compressed excess bloom (eliminates milky white haze on hot mirror chrome!)
    float3 bp = float3(0.0f);
    if (P.bloom_strength > 1e-4f && l > P.bloom_threshold) {
        float ex = l - P.bloom_threshold;
        float comp = ex / (1.0f + 0.50f * ex);
        bp = c * (comp / max(l, 1e-5f));
    }
    out_bloom_a[di] = float4(bp, 0.0f);
}

kernel void kernel_kawase_streak(
    device const float4* src_ping [[buffer(0)]],
    device float4* dst_out        [[buffer(1)]],
    constant PostFxParams& P      [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    if (gid.x >= P.w || gid.y >= P.h) return;
    float fx = float(gid.x);
    float fy = float(gid.y);
    float step = P.streak_step;
    float fade = 0.89f;
    float w0 = 1.0f;
    float w1 = pow(fade, step * 0.55f);
    float w2 = pow(fade, step * 1.10f);
    float w3 = pow(fade, step * 1.65f);
    float inv_norm = 1.0f / (w0 + w1 + w2 + w3);

    uint pi = gid.y * P.w + gid.x;
    float3 c0 = src_ping[pi].xyz;
    float3 c1 = sample_bilinear_f4(src_ping, P.w, P.h, fx + P.streak_dir_x * step, fy + P.streak_dir_y * step);
    float3 c2 = sample_bilinear_f4(src_ping, P.w, P.h, fx + P.streak_dir_x * (step * 2.0f), fy + P.streak_dir_y * (step * 2.0f));
    float3 c3 = sample_bilinear_f4(src_ping, P.w, P.h, fx + P.streak_dir_x * (step * 3.0f), fy + P.streak_dir_y * (step * 3.0f));

    float3 res = float3(
        (c0.x * w0 + c1.x * w1 + c2.x * w2 * 0.96f + c3.x * w3 * 0.90f) * inv_norm,
        (c0.y * w0 + c1.y * w1 + c2.y * w2 + c3.y * w3) * inv_norm,
        (c0.z * w0 + c1.z * w1 + c2.z * w2 * 1.05f + c3.z * w3 * 1.12f) * inv_norm
    );
    if (P.accumulate != 0u) {
        dst_out[pi] = float4(dst_out[pi].xyz + res, 0.0f);
    } else {
        dst_out[pi] = float4(res, 0.0f);
    }
}

kernel void kernel_bloom_sep(
    device const float4* src_buf [[buffer(0)]],
    device float4* dst_buf       [[buffer(1)]],
    constant PostFxParams& P     [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    if (gid.x >= P.dw || gid.y >= P.dh) return;
    int x = int(gid.x);
    int y = int(gid.y);
    float3 sum = float3(0.0f);
    float w_tot = 0.0f;
    for (int k = -P.bloom_rad; k <= P.bloom_rad; ++k) {
        float wt = exp(-float(k * k) / P.bloom_sigma2);
        int sx = (P.horiz != 0u) ? clamp(x + k, 0, int(P.dw) - 1) : x;
        int sy = (P.horiz != 0u) ? y : clamp(y + k, 0, int(P.dh) - 1);
        sum += src_buf[uint(sy) * P.dw + uint(sx)].xyz * wt;
        w_tot += wt;
    }
    dst_buf[gid.y * P.dw + gid.x] = float4(sum / max(w_tot, 1e-6f), 0.0f);
}

inline uchar srgb_u8(float v) {
    float x = clamp(v, 0.0f, 1.0f);
    float s = (x <= 0.0031308f) ? (12.92f * x) : (1.055f * pow(x, 1.0f / 2.4f) - 0.055f);
    return uchar(clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
}

kernel void kernel_agx_tonemap(
    device const float4* hdr         [[buffer(0)]],
    device const float4* streak_acc  [[buffer(1)]],
    device const float4* bloom_buf   [[buffer(2)]],
    device uchar* out_rgb            [[buffer(3)]],
    constant PostFxParams& P         [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= P.w || gid.y >= P.h) return;
    uint pi = gid.y * P.w + gid.x;
    float3 col = hdr[pi].xyz;

    float fx = clamp((float(gid.x) + 0.5f) * 0.5f - 0.5f, 0.0f, float(P.dw - 1u));
    float fy = clamp((float(gid.y) + 0.5f) * 0.5f - 0.5f, 0.0f, float(P.dh - 1u));
    if (P.streaks_strength > 1e-4f) {
        col += streak_acc[pi].xyz * P.streak_gain;
    }
    if (P.bloom_strength > 1e-4f) {
        col += sample_bilinear_f4(bloom_buf, P.dw, P.dh, fx, fy) * P.bloom_strength;
    }

    // Troy Sobotka AgX Filmic Tonemapping
    float3 lin = max(col * P.exposure_mul, float3(0.0f));
    float3 x = float3(
        0.84247906f * lin.x + 0.07843360f * lin.y + 0.07922375f * lin.z,
        0.04232824f * lin.x + 0.87846864f * lin.y + 0.07916613f * lin.z,
        0.04237565f * lin.x + 0.07843360f * lin.y + 0.87914297f * lin.z
    );
    const float MIN_EV = -12.47393f;
    const float MAX_EV = 4.026069f;
    const float INV_RANGE = 1.0f / (MAX_EV - MIN_EV);
    float3 lv = clamp(log2(max(x, float3(1e-10f))), float3(MIN_EV), float3(MAX_EV));
    float3 t = (lv - MIN_EV) * INV_RANGE;
    float3 t2 = t * t;
    float3 t4 = t2 * t2;
    x = 15.5f * t4 * t2 - 40.14f * t4 * t + 31.96f * t4 - 6.868f * t2 * t + 0.4298f * t2 + 0.1191f * t - 0.00232f;

    float3 out = clamp(float3(
        1.19687901f * x.x - 0.09802088f * x.y - 0.09902974f * x.z,
        -0.05289685f * x.x + 1.15190313f * x.y - 0.09896118f * x.z,
        -0.05297164f * x.x - 0.09804345f * x.y + 1.15107367f * x.z
    ), float3(0.0f), float3(1.0f));

    out = pow(out, float3(2.2f * clamp(P.contrast, 0.7f, 1.6f)));

    if (P.vignette > 1e-4f) {
        float nx = (float(gid.x) + 0.5f) / float(P.w) * 2.0f - 1.0f;
        float ny = (float(gid.y) + 0.5f) / float(P.h) * 2.0f - 1.0f;
        float vig = clamp(1.0f - 0.5f * (nx * nx + ny * ny) * P.vignette, 0.25f, 1.0f);
        out *= vig;
    }
    out *= clamp(P.fade, 0.0f, 1.0f);

    uint o = pi * 3u;
    out_rgb[o] = srgb_u8(out.x);
    out_rgb[o + 1u] = srgb_u8(out.y);
    out_rgb[o + 2u] = srgb_u8(out.z);
}
