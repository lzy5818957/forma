#include <metal_stdlib>
using namespace metal;

struct GpuBvhNode {
    packed_float3 bmin;
    uint left_or_first;
    packed_float3 bmax;
    uint count;
};

struct GpuTri {
    packed_float3 p0;
    uint mat_idx;
    packed_float3 e1;
    uint edge_mask;
    packed_float3 e2;
    uint is_stage;
    packed_float3 n0;
    float _p0;
    packed_float3 n1;
    float _p1;
    packed_float3 n2;
    float _p2;
    packed_float3 gn;
    float _p3;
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
    float _pad;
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

struct HitInfo {
    float t;
    float u;
    float v;
    uint tri_idx;
    bool hit;
};

inline HitInfo bvh_intersect(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    float3 ro, float3 rd, float tmax
) {
    HitInfo best;
    best.t = tmax;
    best.u = 0.0f;
    best.v = 0.0f;
    best.tri_idx = 0u;
    best.hit = false;

    float3 inv_d = float3(
        abs(rd.x) > 1e-12f ? (1.0f / rd.x) : 1e12f,
        abs(rd.y) > 1e-12f ? (1.0f / rd.y) : 1e12f,
        abs(rd.z) > 1e-12f ? (1.0f / rd.z) : 1e12f
    );

    uint stack[40];
    int sp = 0;
    uint cur = 0u;
    while (true) {
        GpuBvhNode node = nodes[cur];
        if (node.count > 0u) {
            uint end = node.left_or_first + node.count;
            for (uint ti = node.left_or_first; ti < end; ++ti) {
                float ht, hu, hv;
                if (intersect_tri(ro, rd, tris[ti], best.t, ht, hu, hv)) {
                    best.t = ht;
                    best.u = hu;
                    best.v = hv;
                    best.tri_idx = ti;
                    best.hit = true;
                }
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint l = node.left_or_first;
            uint r = l + 1u;
            float dl, dr;
            bool hl = intersect_aabb(ro, inv_d, float3(nodes[l].bmin), float3(nodes[l].bmax), best.t, dl);
            bool hr = intersect_aabb(ro, inv_d, float3(nodes[r].bmin), float3(nodes[r].bmax), best.t, dr);
            if (hl && hr) {
                if (dl < dr) {
                    if (sp < 40) stack[sp++] = r;
                    cur = l;
                } else {
                    if (sp < 40) stack[sp++] = l;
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
    return best;
}

inline bool bvh_occluded(
    device const GpuBvhNode* nodes,
    device const GpuTri* tris,
    float3 ro, float3 rd, float tmax
) {
    float3 inv_d = float3(
        abs(rd.x) > 1e-12f ? (1.0f / rd.x) : 1e12f,
        abs(rd.y) > 1e-12f ? (1.0f / rd.y) : 1e12f,
        abs(rd.z) > 1e-12f ? (1.0f / rd.z) : 1e12f
    );
    uint stack[40];
    int sp = 0;
    uint cur = 0u;
    while (true) {
        GpuBvhNode node = nodes[cur];
        if (node.count > 0u) {
            uint end = node.left_or_first + node.count;
            for (uint ti = node.left_or_first; ti < end; ++ti) {
                float ht, hu, hv;
                if (intersect_tri(ro, rd, tris[ti], tmax, ht, hu, hv)) return true;
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint l = node.left_or_first;
            uint r = l + 1u;
            float dl, dr;
            bool hl = intersect_aabb(ro, inv_d, float3(nodes[l].bmin), float3(nodes[l].bmax), tmax, dl);
            bool hr = intersect_aabb(ro, inv_d, float3(nodes[r].bmin), float3(nodes[r].bmax), tmax, dr);
            if (hl && hr) {
                if (sp < 40) stack[sp++] = r;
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
    float3 world_col = float3(P.world_col);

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
            HitInfo hit = bvh_intersect(nodes, tris, ro, rd, INFINITY);
            if (!hit.hit) {
                sample_c = float3(0.055f, 0.060f, 0.070f);
                sample_a = sample_c;
            } else {
                device const GpuTri& tri = tris[hit.tri_idx];
                float wb = 1.0f - hit.u - hit.v;
                float3 n = normalize(float3(tri.n0) * wb + float3(tri.n1) * hit.u + float3(tri.n2) * hit.v);
                float3 gn = float3(tri.gn);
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
                    if (!bvh_occluded(nodes, tris, sro, ldir, P.ao_dist)) unocc += 1.0f;
                }
                float ao = unocc * 0.25f;
                float3 key_dir = normalize(float3(-0.55f, -0.60f, 0.58f));
                float3 rim_dir = normalize(float3(0.65f, 0.52f, 0.55f));
                float kv = bvh_occluded(nodes, tris, sro, key_dir, P.ao_dist * 8.0f) ? 0.25f : 1.0f;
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
                HitInfo hit = bvh_intersect(nodes, tris, ro, rd, INFINITY);
                if (!hit.hit) {
                    sample_c += float3(0.008f, 0.013f, 0.024f) * weight;
                    break;
                }
                device const GpuTri& tri = tris[hit.tri_idx];
                float wb = 1.0f - hit.u - hit.v;
                float3 n = normalize(float3(tri.n0) * wb + float3(tri.n1) * hit.u + float3(tri.n2) * hit.v);
                float3 gn = float3(tri.gn);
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
            // Full Multi-Bounce GGX PBR Path Tracer
            float3 throughput = float3(1.0f);
            bool last_spec = true;

            for (uint bounce = 0u; bounce < P.max_bounces; ++bounce) {
                bool is_primary = (bounce == 0u);
                HitInfo hit = bvh_intersect(nodes, tris, ro, rd, INFINITY);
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
                    if (last_spec || is_primary) {
                        sample_c += throughput * area_em;
                    }
                    break;
                }
                if (!hit.hit) {
                    sample_c += throughput * world_col;
                    break;
                }

                device const GpuTri& tri = tris[hit.tri_idx];
                device const GpuMat& mat = mats[tri.mat_idx];
                float wb = 1.0f - hit.u - hit.v;
                float3 n = normalize(float3(tri.n0) * wb + float3(tri.n1) * hit.u + float3(tri.n2) * hit.v);
                float3 gn = float3(tri.gn);
                bool front = dot(rd, gn) < 0.0f;
                if (!front) gn = -gn;
                if (dot(n, gn) < 0.0f) n = -n;

                float3 hp = ro + rd * hit.t;
                float3 v = -rd;
                float3 base = mat.color.xyz;
                float metallic = clamp(mat.metallic, 0.0f, 1.0f);
                float rough = clamp(mat.roughness, 0.012f, 1.0f);
                if (mat.micro_roughness > 1e-4f) {
                    float nv = value_noise_3d(hp * 18.0f);
                    rough = clamp(rough + (nv - 0.5f) * mat.micro_roughness, 0.01f, 0.98f);
                }
                float coat = clamp(mat.coat, 0.0f, 1.0f);
                float coat_rough = clamp(mat.coat_roughness, 0.008f, 1.0f);
                float ior = clamp(mat.ior, 1.01f, 3.0f);

                if (is_primary) {
                    sample_a = base;
                    sample_n = n;
                    sample_d = hit.t;
                }

                if (mat.emission_strength > 1e-4f) {
                    sample_c += throughput * float3(mat.emission) * mat.emission_strength;
                    break;
                }

                float3 sro = hp + gn * 2e-4f;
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
                        if (ndl > 1e-4f && cos_l > 1e-4f && !bvh_occluded(nodes, tris, sro, ldir, dist - 3e-4f)) {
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
                        if (ndl > 1e-4f && !bvh_occluded(nodes, tris, sro, ldir, dist - 3e-4f)) {
                            float ts = clamp((cos_ang - sp.cos_outer) / max(sp.cos_inner - sp.cos_outer, 1e-5f), 0.0f, 1.0f);
                            float sf2 = ts * ts * (3.0f - 2.0f * ts);
                            float3 brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                            float3 li = float3(sp.color) * (sp.energy * sf2 / (12.5663706f * max(d2, 1e-4f)));
                            sample_c += throughput * brdf * li * ndl;
                        }
                    }
                }

                for (uint pi = 0u; pi < P.n_points; ++pi) {
                    device const GpuPointLight& pt = points[pi];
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
                    if (ndl > 1e-4f && !bvh_occluded(nodes, tris, sro, ldir, dist - 3e-4f)) {
                        float3 brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                        float3 li = float3(pt.color) * (pt.energy / (12.5663706f * max(d2, 1e-4f)));
                        sample_c += throughput * brdf * li * ndl;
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
    if (!isfinite(nd0.w) || l0 > 3.2f) {
        dst_hdr[pi] = float4(c0, 1.0f);
        return;
    }
    float3 n0 = nd0.xyz;
    float d0 = nd0.w;
    float3 a0 = albedo[pi].xyz;
    constexpr float KERN[3] = {1.0f, 0.6666667f, 0.1666667f};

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
