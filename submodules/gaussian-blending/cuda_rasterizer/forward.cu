#include "forward.h"
#include "vec_math.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// ---------------- Round 7 unified DMM debug statistics ----------------
// In DMM modes (dmm_mode>0) the out_window buffer (float [P,2], zero-initialised) is reused
// as an array of double counters at its beginning. Only compiled when DMM_STATS=1.
#ifndef DMM_STATS
#define DMM_STATS 0
#endif
enum DmmStat {
    DmmStatVisits = 0, DmmStatPairs = 1, DmmStatPendingA = 2, DmmStatASkip = 3, DmmStatAUnder = 4,
    DmmStatANonFinite = 5, DmmStatBSkip = 6, DmmStatBUnder = 7, DmmStatBNonFinite = 8, DmmStatFlush = 9,
    DmmStatEarly = 10, DmmStatAABLo = 11, DmmStatAABHi = 12, DmmStatWBNeg = 13, DmmStatWeighted = 14,
    DmmStatPsdCalls = 15, DmmStatEtaShrink = 16, DmmStatEtaFallback = 17, DmmStatEtaHalvings = 18,
    DmmStatEtaSum = 19, DmmStatG1Steps = 20, DmmStatBlendAttempts = 21, DmmStatBlendReject = 22,
    DmmStatMassNeg = 23, DmmStatHEarlyA = 24, DmmStatWeakSingle = 25, DmmStatStrongPairs = 26,
    DmmStatLookaheadMissing = 27, DmmStatLookaheadChecks = 28, DmmStatLookaheadWeak = 29,
    DmmStatSpareA = 30, DmmStatSpareB = 31, DmmStatCount = 32
};
// Counters are accumulated per-thread in a local array (no global atomics per visit) and
// flushed once per pixel thread at the end of renderCUDA as doubles into out_window.
// DmmStatEtaSum is stored scaled by 10000 (integer micro-eta units) to keep integer counters.
#if DMM_STATS
#define DMM_INC(out_window, idx) (dmm_lcnt[(idx)]++)
#define DMM_ADD(out_window, idx, val) (dmm_lcnt[(idx)] += (unsigned int)lrintf((float)(val) * 10000.0f))
#else
#define DMM_INC(out_window, idx) ((void)0)
#define DMM_ADD(out_window, idx, val) ((void)0)
#endif

#ifndef DMM_HIST
#define DMM_HIST 0
#endif
#define DMM_HIST_BASE 64
#define DMM_HIST_BINS 11
#define DMM_HIST_N (5 * DMM_HIST_BINS)
#if DMM_HIST
// bins: 0 (=0 or NaN), 1 <1e-6, 2 <1e-4, 3 <1e-2, 4 <0.05, 5 <0.1, 6 <0.2, 7 <0.35, 8 <0.5, 9 <0.75, 10 >=0.75
__device__ __forceinline__ int dmm_hist_bin(float v) {
    if (!(v > 0.0f)) return 0;
    if (v < 1e-6f) return 1;
    if (v < 1e-4f) return 2;
    if (v < 1e-2f) return 3;
    if (v < 0.05f) return 4;
    if (v < 0.1f) return 5;
    if (v < 0.2f) return 6;
    if (v < 0.35f) return 7;
    if (v < 0.5f) return 8;
    if (v < 0.75f) return 9;
    return 10;
}
#endif

__device__ __forceinline__ float3 sat_psd_clamp(float3 M, float fl) {
    const float a = M.x, b = M.y, c = M.z;
    const float tr = a + c;
    const float disc = sqrtf(fmaxf(0.0f, 0.25f * tr * tr - (a * c - b * b)));
    const float l1 = 0.5f * tr + disc;
    const float l2 = 0.5f * tr - disc;
    const float CAP = 1e7f;                                  
    const float c1 = fminf(fmaxf(l1, fl), CAP), c2 = fminf(fmaxf(l2, fl), CAP);
    if (fabsf(b) < 1e-12f)
        return make_float3(fminf(fmaxf(a, fl), CAP), 0.0f, fminf(fmaxf(c, fl), CAP));
    float vx = b, vy = l1 - a;                       
    const float inv_n = rsqrtf(vx * vx + vy * vy);
    vx *= inv_n; vy *= inv_n;
    const float vxx = vx * vx, vxy = vx * vy, vyy = vy * vy;
    return make_float3(c1 * vxx + c2 * (1.0f - vxx),  
                       c1 * vxy - c2 * vxy,
                       c1 * vyy + c2 * (1.0f - vyy));
}


__device__ __forceinline__ void dmm_inv2(float a, float b, float c, float &ia, float &ib, float &ic) {
    const float det = fmaxf(a * c - b * b, 1e-24f);
    const float id = 1.0f / det;
    ia = c * id; ib = -b * id; ic = a * id;
}
__device__ __forceinline__ void dmm_single_stats(
    float mwx, float mwy, float swxx, float swxy, float swyy,
    float mx, float my, float sxx, float sxy, float syy, float o,
    float &mass, float &dmx, float &dmy, float &cxx, float &cxy, float &cyy) {
    const float px = mx - mwx, py = my - mwy;
    const float dsum = fmaxf((swxx + sxx) * (swyy + syy) - (swxy + sxy) * (swxy + sxy), 1e-24f);
    const float dets = fmaxf(sxx * syy - sxy * sxy, 1e-24f);
    float isx, isy, isz; dmm_inv2(swxx + sxx, swxy + sxy, swyy + syy, isx, isy, isz);
    const float q = px * (isx * px + isy * py) + py * (isy * px + isz * py);
    mass = o * sqrtf(dets / dsum) * __expf(-0.5f * fmaxf(q, 0.0f));
    float iwxx, iwxy, iwyy, iaxx, iaxy, iayy;
    dmm_inv2(swxx, swxy, swyy, iwxx, iwxy, iwyy);
    dmm_inv2(sxx, sxy, syy, iaxx, iaxy, iayy);
    const float pxx = iwxx + iaxx, pxy = iwxy + iaxy, pyy = iwyy + iayy;
    dmm_inv2(pxx, pxy, pyy, cxx, cxy, cyy);
    const float bx = iaxx * px + iaxy * py, by = iaxy * px + iayy * py;
    dmx = cxx * bx + cxy * by; dmy = cxy * bx + cyy * by;
}

// One ordered single-Gaussian moment step starting from prior state (M0, mw, Sw) and a posterior
// (mass a, mean offset dmx/dmy relative to prior mean, covariance Cxx..). Writes the new state.
__device__ __forceinline__ void dmm_seq_apply(
    float M0, float mwx, float mwy, float swxx, float swxy, float swyy,
    float a, float dx, float dy, float cxx, float cxy, float cyy,
    float &M1, float &m1x, float &m1y, float &s1xx, float &s1xy, float &s1yy) {
    const float oma = fmaxf(1.0f - a, 1e-6f);
    const float inv1 = 1.0f / oma;
    M1 = M0 * oma;
    const float nx = -a * dx * inv1, ny = -a * dy * inv1;
    const float nxx = (swxx - a * (cxx + dx * dx)) * inv1 - nx * nx;
    const float nxy = (swxy - a * (cxy + dx * dy)) * inv1 - nx * ny;
    const float nyy = (swyy - a * (cyy + dy * dy)) * inv1 - ny * ny;
    const float3 sn = sat_psd_clamp(make_float3(nxx, nxy, nyy), 1e-4f);
    m1x = mwx + nx; m1y = mwy + ny;
    s1xx = sn.x; s1xy = sn.y; s1yy = sn.z;
}

// Official hybrid-window single-Gaussian coverage a (box window projection, optional power gamma for CTW)
// and the official hybrid posterior (Gaussian product with the splat, mean offset relative to prior mean).
__device__ __forceinline__ void dmm_hybrid_single(
    float mwx, float mwy, float swxx, float swxy, float swyy,
    float mx, float my, float sxx, float sxy, float syy, float o,
    float sig1, float sig2, float e1x, float e1y, float e2x, float e2y,
    float gamma,
    float &a, float &dmx, float &dmy, float &cxx, float &cxy, float &cyy) {
    const float dmu_x = mwx - mx, dmu_y = mwy - my;
    const float u = dmu_x * e1x + dmu_y * e1y;
    const float v = dmu_x * e2x + dmu_y * e2y;
    const float vw1 = e1x * e1x * swxx + 2.0f * e1x * e1y * swxy + e1y * e1y * swyy;
    const float vw2 = e2x * e2x * swxx + 2.0f * e2x * e2y * swxy + e2y * e2y * swyy;
    const float h1 = sqrtf(3.0f * fmaxf(vw1, 1e-12f));
    const float h2 = sqrtf(3.0f * fmaxf(vw2, 1e-12f));
    const float is1 = safe_inverse(sig1), is2 = safe_inverse(sig2);
    const float U2 = (u + h1) * is1, U1 = (u - h1) * is1;
    const float V2 = (v + h2) * is2, V1 = (v - h2) * is2;
    const float intU = sig1 * (float)M_SQRT_PI_2 * (erff(U2 * (float)M_INV_SQRT_2) - erff(U1 * (float)M_INV_SQRT_2));
    const float intV = sig2 * (float)M_SQRT_PI_2 * (erff(V2 * (float)M_INV_SQRT_2) - erff(V1 * (float)M_INV_SQRT_2));
    const float Kbox = intU * intV / fmaxf(4.0f * h1 * h2, 1e-20f);
    const float Kg = powf(fmaxf(Kbox, 1e-20f), gamma);
    a = fminf(o * fminf(Kg, 1.0f), 0.99f);
    const float3 conic = inverse(make_float3(sxx, sxy, syy));
    const float3 Siw_inv = inverse(make_float3(swxx, swxy, swyy));
    const float3 A = make_float3(Siw_inv.x + conic.x, Siw_inv.y + conic.y, Siw_inv.z + conic.z);
    const float3 Sig3 = inverse(A);
    cxx = Sig3.x; cxy = Sig3.y; cyy = Sig3.z;
    const float px = mx - mwx, py = my - mwy;
    const float tx = conic.x * px + conic.y * py;
    const float ty = conic.y * px + conic.z * py;
    dmx = Sig3.x * tx + Sig3.y * ty;
    dmy = Sig3.y * tx + Sig3.z * ty;
}

// Exact replica of the official hybrid-window single-Gaussian step: box coverage a (optionally
// power gamma = CTW), Gaussian-product posterior, moment-conserving update, psd floor 1e-4 and the
// same M0n<1e-4 early stop. The state is passed by reference so eta=0 can reproduce M0 exactly
// (same operation order / expressions as the official forward.cu hybrid branch).
__device__ __forceinline__ void dmm_hybrid_official_step(
    float &M0, float &mwx, float &mwy, float &sxx, float &sxy, float &syy,
    float mx, float my, float ssxx, float ssxy, float ssyy, float o,
    float sigma1, float sigma2, float e1x, float e1y, float e2x, float e2y,
    float gamma, float &w_out, bool &stop)
{
    w_out = 0.0f; stop = false;
    const float2 mu_s = { mx, my };
    const float3 Sig_s = make_float3(ssxx, ssxy, ssyy);
    const float3 Sig_w = make_float3(sxx, sxy, syy);
    const float2 dmu = { mwx - mu_s.x, mwy - mu_s.y };
    const float3 conic = inverse(Sig_s);
    const float u = dmu.x * e1x + dmu.y * e1y;
    const float v = dmu.x * e2x + dmu.y * e2y;
    const float vw1 = e1x * e1x * sxx + 2.0f * e1x * e1y * sxy + e1y * e1y * syy;
    const float vw2 = e2x * e2x * sxx + 2.0f * e2x * e2y * sxy + e2y * e2y * syy;
    const float h1 = sqrtf(3.0f * fmaxf(vw1, 1e-12f));
    const float h2 = sqrtf(3.0f * fmaxf(vw2, 1e-12f));
    const float is1 = safe_inverse(sigma1), is2 = safe_inverse(sigma2);
    const float U2 = (u + h1) * is1, U1 = (u - h1) * is1;
    const float V2 = (v + h2) * is2, V1 = (v - h2) * is2;
    const float intU = sigma1 * (float)M_SQRT_PI_2 * (erff(U2 * (float)M_INV_SQRT_2) - erff(U1 * (float)M_INV_SQRT_2));
    const float intV = sigma2 * (float)M_SQRT_PI_2 * (erff(V2 * (float)M_INV_SQRT_2) - erff(V1 * (float)M_INV_SQRT_2));
    const float Kbox = intU * intV / fmaxf(4.0f * h1 * h2, 1e-20f);
    float Kg = Kbox;
    if (gamma != 1.0f) Kg = powf(fmaxf(Kbox, 1e-20f), gamma);
    const float a = fminf(o * fminf(Kg, 1.0f), 0.99f);
    const float w = M0 * a;
    w_out = w;
    const float3 Siw_inv = inverse(Sig_w);
    const float3 A = make_float3(Siw_inv.x + conic.x, Siw_inv.y + conic.y, Siw_inv.z + conic.z);
    const float3 Sig3 = inverse(A);
    const float2 tt = { Siw_inv.x * mwx + Siw_inv.y * mwy + conic.x * mu_s.x + conic.y * mu_s.y,
                        Siw_inv.y * mwx + Siw_inv.z * mwy + conic.y * mu_s.x + conic.z * mu_s.y };
    const float2 mu3 = { Sig3.x * tt.x + Sig3.y * tt.y, Sig3.y * tt.x + Sig3.z * tt.y };
    const float M0n = M0 * (1.0f - a);
    if (M0n < 0.0001f) { M0 = M0n; stop = true; return; }
    const float inv1 = 1.0f / (1.0f - a);
    const float2 mu_wn = { (mwx - a * mu3.x) * inv1, (mwy - a * mu3.y) * inv1 };
    const float2 da = { mwx - mu_wn.x, mwy - mu_wn.y };
    const float2 db = { mu3.x - mu_wn.x, mu3.y - mu_wn.y };
    const float invM0n = 1.0f / M0n;
    float3 Sig_wn = make_float3(
        (M0 * (sxx + da.x * da.x) - M0 * a * (Sig3.x + db.x * db.x)) * invM0n,
        (M0 * (sxy + da.x * da.y) - M0 * a * (Sig3.y + db.x * db.y)) * invM0n,
        (M0 * (syy + da.y * da.y) - M0 * a * (Sig3.z + db.y * db.y)) * invM0n);
    Sig_wn = sat_psd_clamp(Sig_wn, 1e-4f);
    sxx = Sig_wn.x; sxy = Sig_wn.y; syy = Sig_wn.z;
    mwx = mu_wn.x; mwy = mu_wn.y; M0 = M0n;
}

// Physical-consistency checks for a blended H2 local update: finite, wA>=0, wB>=0, Q0>=0,
// mass conservation wA+wB+Q0=M0 and positive-semidefinite covariance from raw moments.
__device__ __forceinline__ bool dmm_blend_valid(
    float M0, float wA, float wB, float Q0, float Q1x, float Q1y,
    float Q2xx, float Q2xy, float Q2yy) {
    if (!isfinite(wA) || !isfinite(wB) || !isfinite(Q0) || !isfinite(Q1x) || !isfinite(Q1y) ||
        !isfinite(Q2xx) || !isfinite(Q2xy) || !isfinite(Q2yy)) return false;
    if (wA < 0.0f || wB < 0.0f || Q0 < 0.0f) return false;
    if (fabsf(wA + wB + Q0 - M0) > 1e-3f * fmaxf(M0, 1.0f)) return false;
    if (Q0 > 1e-12f) {
        const float ux = Q1x / Q0, uy = Q1y / Q0;
        const float axx = Q2xx / Q0 - ux * ux;
        const float axy = Q2xy / Q0 - ux * uy;
        const float ayy = Q2yy / Q0 - uy * uy;
        const float tr = axx + ayy;
        const float dd = fmaxf(tr * tr - 4.0f * (axx * ayy - axy * axy), 0.0f);
        const float lmin = 0.5f * (tr - sqrtf(dd));
        if (!isfinite(lmin)) return false;
        if (lmin < -1e-3f * fmaxf(tr, 1e-6f)) return false;
    }
    return true;
}

__device__ glm::vec3 computeColorFromSH(
    const int idx,
    const int deg,
    const int max_coeffs,
    const glm::vec3* means,
    const glm::vec3 campos,
    const float* shs,
    bool* clamped
) {

    glm::vec3 pos = means[idx];
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);

    glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
    glm::vec3 result = SH_C0 * sh[0];

    if (deg > 0) {
        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

        if (deg > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * sh[4] +
                SH_C2[1] * yz * sh[5] +
                SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
                SH_C2[3] * xz * sh[7] +
                SH_C2[4] * (xx - yy) * sh[8];

            if (deg > 2) {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
                    SH_C3[1] * xy * z * sh[10] +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
                    SH_C3[5] * z * (xx - yy) * sh[14] +
                    SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
            }
        }
    }
    result += 0.5f;

    clamped[3 * idx + 0] = (result.x < 0);
    clamped[3 * idx + 1] = (result.y < 0);
    clamped[3 * idx + 2] = (result.z < 0);
    return glm::max(result, 0.0f);
}

__device__ float3 computeCov2D(
    const float3& mean,
    float focal_x,
    float focal_y,
    float tan_fovx,
    float tan_fovy,
    const float* cov3D,
    const float* viewmatrix
) {

    float3 t = transformPoint4x3(mean, viewmatrix);

    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;

    glm::mat3 J = glm::mat3(
        focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
        0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
        0.0f, 0.0f, 0.0f);

    glm::mat3 W = glm::mat3(
        viewmatrix[0], viewmatrix[4], viewmatrix[8],
        viewmatrix[1], viewmatrix[5], viewmatrix[9],
        viewmatrix[2], viewmatrix[6], viewmatrix[10]);

    glm::mat3 T = W * J;

    glm::mat3 Vrk = glm::mat3(
        cov3D[0], cov3D[1], cov3D[2],
        cov3D[1], cov3D[3], cov3D[4],
        cov3D[2], cov3D[4], cov3D[5]);

    glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

    return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

__device__ void computeCov3D(
    const glm::vec3 scale,
    float mod,
    const glm::vec4 rot,
    float* cov3D
) {
    
    glm::mat3 S = glm::mat3(1.0f);
    S[0][0] = mod * scale.x;
    S[1][1] = mod * scale.y;
    S[2][2] = mod * scale.z;

    glm::vec4 q = rot / glm::length(rot);
    float r = q.x;
    float x = q.y;
    float y = q.z;
    float z = q.w;

    glm::mat3 R = glm::mat3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
    );

    glm::mat3 M = S * R;

    glm::mat3 Sigma = glm::transpose(M) * M;

    cov3D[0] = Sigma[0][0];
    cov3D[1] = Sigma[0][1];
    cov3D[2] = Sigma[0][2];
    cov3D[3] = Sigma[1][1];
    cov3D[4] = Sigma[1][2];
    cov3D[5] = Sigma[2][2];
}

template<int C>
__global__ void preprocessCUDA(
    const dim3 grid,
    const int P, int D, int M,
    const int W, int H,
    const float tan_fovx, float tan_fovy,
    const float focal_x, float focal_y,
    const float* __restrict__ orig_points,
    const glm::vec3* __restrict__ scales,
    const float scale_modifier,
    const glm::vec4* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ shs,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ colors_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ projmatrix,
    const glm::vec3* __restrict__ cam_pos,
    int* __restrict__ radii,
    bool* __restrict__ clamped,
    float3* __restrict__ points_xy_image,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    float4* __restrict__ cov_opacity,
    float2* __restrict__ lambdas,
    float4* __restrict__ nv1_nv2,
    bool prefiltered
) {
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P)
        return;

    radii[idx] = 0;

    float3 p_view;
    if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
        return;

    const float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
    const float4 p_hom = transformPoint4x4(p_orig, projmatrix);
    const float p_w = 1.0f / (p_hom.w + 0.0000001f);
    const float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

    const float* cov3D;
    if (cov3D_precomp != nullptr) {
        cov3D = cov3D_precomp + idx * 6;
    } else {
        computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
        cov3D = cov3Ds + idx * 6;
    }

    const float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);

    const float det = determinant(cov);
    if (det < 1e-12f)
        return;

    const float half_trace = 0.5f * (cov.x + cov.z);
    const float root = half_trace * half_trace - det;
    const float root_sqrt = sqrtf(max(0.0f, root));
    const float lambda1 = half_trace + root_sqrt;
    const float lambda2 = half_trace - root_sqrt;
    const float lambda1_ = half_trace + sqrt(max(0.1f, root));
    const float lambda2_ = half_trace - sqrt(max(0.1f, root));
    const float3 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H), root_sqrt};

    uint2 rect_min, rect_max;
    getRectTight(point_image, cov.x, cov.z, rect_min, rect_max, grid);
    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
        return;

    const int my_radius = ceil(sqrtf(-2.0f * logf(MIN_ALPHA)) * sqrtf(max(0.0f, max(lambda1_, lambda2_))));

    float2 v1 = {cov.y, lambda1 - cov.x};
    float2 v2 = {lambda2 - cov.z, cov.y};
    if (length(v1) < 1e-6f || length(v2) < 1e-6f) {
        v1 = {1.0f, 0.0f};
        v2 = {0.0f, 1.0f};
    } else {
        v1 = normalize(v1);
        v2 = normalize(v2);
    }

    if (colors_precomp == nullptr) {
        glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
        rgb[idx * C + 0] = result.x;
        rgb[idx * C + 1] = result.y;
        rgb[idx * C + 2] = result.z;
    }

    depths[idx] = p_view.z;
    radii[idx] = my_radius;
    points_xy_image[idx] = point_image;
    
    cov_opacity[idx] = { cov.x, cov.y, cov.z, opacities[idx] };
    lambdas[idx] = {lambda1, lambda2};
    nv1_nv2[idx] = {v1.x, v1.y, v2.x, v2.y};
}

template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
    const int W, int H,
    const float* __restrict__ bg_color,
    const float* __restrict__ features,
    const uint32_t* __restrict__ point_list,
    const float3* __restrict__ points_xy_image,
    const float4* __restrict__ cov_opacity,
    const float2* __restrict__ lambdas,
    const float4* __restrict__ nv1_nv2,
    const uint2* __restrict__ ranges,
    uint32_t* __restrict__ n_contrib,
    float* __restrict__ final_color,
    float* __restrict__ out_color,
    float* __restrict__ out_window,
    const bool gaussian_window,
    const bool hybrid_window,
    const bool footprint_floor,
    const bool depth_coupled,
    const bool exact_window_grad,
    const bool adaptive_window,
    const float aniso_tau,
    const bool point_sample,
    const int dmm_mode,
    const float dmm_eta,
    const float dmm_gamma
) {
    
    const auto block = cg::this_thread_block();
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
    const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
    const uint32_t pix_id = W * pix.y + pix.x;
    const float2 pixf = { (float)pix.x, (float)pix.y };

    const bool inside = pix.x < W && pix.y < H;
    
    bool done = !inside;
#if DMM_STATS
    unsigned int dmm_lcnt[DmmStatCount];
    if (dmm_mode > 0) { for (int k = 0; k < DmmStatCount; ++k) dmm_lcnt[k] = 0u; }
#endif

    const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;

    __shared__ uint32_t alpha_id[BLOCK_SIZE];
    __shared__ float2 alpha_xy[BLOCK_SIZE];
    __shared__ float4 alpha_cov_o[BLOCK_SIZE];
    __shared__ float2 alpha_sigma[BLOCK_SIZE];
    __shared__ float4 alpha_nv1_nv2[BLOCK_SIZE];
#if DMM_HIST
    __shared__ unsigned int dmm_shist[DMM_HIST_N];
#endif

    float T_val = 1.0f; 
    float2 T_xy = pixf;
    float2 T_wh = {1.0f, 1.0f};
    
    float sat_M0 = 1.0f;
    float sat_mux = 0.0f, sat_muy = 0.0f;
    float sat_sxx = 1.0f / 12.0f, sat_sxy = 0.0f, sat_syy = 1.0f / 12.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float C[CHANNELS] = { 0.0f };
    bool dmm_pending = false;
    uint32_t dmm_pending_contrib = 0;
    float dmm_aA = 0.0f, dmm_oA = 0.0f;
    float dmm_CAxx = 0.0f, dmm_CAxy = 0.0f, dmm_CAyy = 0.0f;
    float dmm_IAxx = 0.0f, dmm_IAxy = 0.0f, dmm_IAyy = 0.0f;
    float dmm_pAx = 0.0f, dmm_pAy = 0.0f;
    float dmm_lAx = 0.0f, dmm_lAy = 0.0f; // original A splat mean minus prior window mean (NOT posterior mean)
    float dmm_cA[CHANNELS];
    for (int ch = 0; ch < CHANNELS; ch++) dmm_cA[ch] = 0.0f;
    // Round7 unified: pending-A raw data kept for mode 4 (Hybrid DMM H2)
    float dmm_Asxx = 0.0f, dmm_Asxy = 0.0f, dmm_Asyy = 0.0f;
    float dmm_Asig1 = 0.0f, dmm_Asig2 = 0.0f;
    float dmm_Ae1x = 0.0f, dmm_Ae1y = 0.0f, dmm_Ae2x = 0.0f, dmm_Ae2y = 0.0f;
    bool dmm_offset_started = false;   // P1 (dmm_mode 5): first candidate already single-stepped
#if DMM_HIST
    float dmm_lh_absdw = 0.0f, dmm_lh_m0 = 0.0f, dmm_lh_absdww = 0.0f, dmm_lh_dw = 0.0f, dmm_lh_wbj = 0.0f;
#endif
    // mode 8: persistent two-component (bimodal) window state (m/2 each at start of the pixel thread)
    float bmM[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float bmmx[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bmmy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float bmsxx[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bmsxy[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bmsyy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool dmm_bm_split = false;
    const float gaussian_max_radius = sqrtf(-2.0f * logf(MIN_ALPHA));

#if DMM_HIST
    if (dmm_mode > 0) {
        for (int k = (int)block.thread_rank(); k < DMM_HIST_N; k += BLOCK_SIZE) dmm_shist[k] = 0u;
        block.sync();
    }
#endif

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE) {
        
        int num_done = __syncthreads_count(done);
        if (num_done == BLOCK_SIZE)
            break;

        const int progress = range.x + i * BLOCK_SIZE + block.thread_rank();
        if (progress < range.y) {
            uint32_t coll_id = point_list[progress];
            alpha_id[block.thread_rank()] = coll_id;
            float3 alpha_xy_sqrtrt = points_xy_image[coll_id];
            alpha_xy[block.thread_rank()] = {alpha_xy_sqrtrt.x, alpha_xy_sqrtrt.y};
            alpha_cov_o[block.thread_rank()] = cov_opacity[coll_id];
            float2 l1_l2 = lambdas[coll_id];
            alpha_sigma[block.thread_rank()] = {sqrtf(l1_l2.x), sqrtf(abs(l1_l2.y))};
            alpha_nv1_nv2[block.thread_rank()] = nv1_nv2[coll_id];
        }
        block.sync();

        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++) {
            contributor++;
            const float4 cov_o = alpha_cov_o[j];
            if(cov_o.w < MIN_ALPHA) continue; 
            const float2 xy = alpha_xy[j];

            if (dmm_mode > 0) {
                // ================= Round 7 unified DMM branch =================
                // modes: 1 G1 matched, 2 G2 sequential, 3 G2 joint, 4 Hybrid DMM H2
                const float oo = cov_o.w;
                const float mAxx = cov_o.x, mAxy = cov_o.y, mAyy = cov_o.z;
                const float bx = xy.x - pixf.x, by = xy.y - pixf.y;
                DMM_INC(out_window, DmmStatVisits);

                if (dmm_mode == 5 && !dmm_offset_started) {
                    // ===== P1 offset pairing: A is handled by one official hybrid single step, then (B,C),(D,E),... =====
                    dmm_offset_started = true;
                    float wS = 0.0f; bool stopS = false;
                    const float2 sgS = alpha_sigma[j]; const float4 nvS = alpha_nv1_nv2[j];
                    dmm_hybrid_official_step(sat_M0, sat_mux, sat_muy, sat_sxx, sat_sxy, sat_syy,
                                             bx, by, mAxx, mAxy, mAyy, oo,
                                             sgS.x, sgS.y, nvS.x, nvS.y, nvS.z, nvS.w,
                                             dmm_gamma, wS, stopS);
                    DMM_INC(out_window, DmmStatPsdCalls);
                    for (int ch = 0; ch < CHANNELS; ch++) C[ch] += features[alpha_id[j] * CHANNELS + ch] * wS;
                    last_contributor = contributor;
                    if (wS > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    if (stopS) { DMM_INC(out_window, DmmStatEarly); done = true; break; }
                    continue;
                }

                if (dmm_mode == 8) {
                    // ============ persistent bimodal transmittance window pilot ============
                    // Initial moment-conserving split of the isotropic initial window (1/12 I):
                    //   m/2 at mu +/- delta, cov = Sig - delta delta^T, delta = beta*sqrt(lambda)*v
                    // beta = aniso_tau kernel argument. beta=0 -> two identical half-mass windows ->
                    // exactly the single-window official hybrid/CTW path (degradation check).
                    if (!dmm_bm_split) {
                        dmm_bm_split = true;
                        const float beta = aniso_tau;
                        const float dlt = beta * sqrtf(1.0f / 12.0f);
                        const float base4 = fmaxf(1.0f / 12.0f - dlt * dlt, 1e-4f);
                        for (int cc = 0; cc < 4; ++cc) {
                            const float sx = (cc & 1) ? dlt : -dlt;
                            const float sy = (cc & 2) ? dlt : -dlt;
                            bmM[cc] = 0.25f * sat_M0;
                            bmmx[cc] = sat_mux + sx;
                            bmmy[cc] = sat_muy + sy;
                            bmsxx[cc] = base4; bmsxy[cc] = 0.0f; bmsyy[cc] = base4;
                        }
                        DMM_INC(out_window, DmmStatSpareB);
                    }
                    const float2 sg8 = alpha_sigma[j]; const float4 nv8 = alpha_nv1_nv2[j];
                    for (int cc = 0; cc < 4; ++cc) {
                        if (!(bmM[cc] > 0.0f)) continue;
                        float wS = 0.0f; bool stopS = false;
                        dmm_hybrid_official_step(bmM[cc], bmmx[cc], bmmy[cc], bmsxx[cc], bmsxy[cc], bmsyy[cc],
                                                 bx, by, mAxx, mAxy, mAyy, oo,
                                                 sg8.x, sg8.y, nv8.x, nv8.y, nv8.z, nv8.w,
                                                 dmm_gamma, wS, stopS);
                        DMM_INC(out_window, DmmStatPsdCalls);
                        if (wS > 0.0f) {
                            for (int ch = 0; ch < CHANNELS; ch++) C[ch] += features[alpha_id[j] * CHANNELS + ch] * wS;
                            last_contributor = contributor;
                            DMM_INC(out_window, DmmStatWeighted);
                        }
                        if (stopS) bmM[cc] = 0.0f;   // component exhausted
                        if (!isfinite(bmM[cc]) || !isfinite(bmmx[cc]) || !isfinite(bmmy[cc]) ||
                            !isfinite(bmsxx[cc]) || !isfinite(bmsxy[cc]) || !isfinite(bmsyy[cc])) {
                            bmM[cc] = 0.0f;
                            DMM_INC(out_window, DmmStatSpareA);
                        }
                    }
                    const float totalM = bmM[0] + bmM[1] + bmM[2] + bmM[3];
                    sat_M0 = totalM;
                    if (totalM < 0.0001f) { DMM_INC(out_window, DmmStatEarly); done = true; break; }
                    continue;
                }

                if (dmm_mode == 1) {
                    // ---- G1 matched: one single-Gaussian moment match per Gaussian, same G2 math/guards ----
                    float a, dmx, dmy, cxx, cxy, cyy;
                    dmm_single_stats(sat_mux, sat_muy, sat_sxx, sat_sxy, sat_syy, bx, by,
                                     mAxx, mAxy, mAyy, oo, a, dmx, dmy, cxx, cxy, cyy);
                    if (!(a >= 1e-8f) || !isfinite(dmx) || !isfinite(dmy) ||
                        !isfinite(cxx) || !isfinite(cxy) || !isfinite(cyy)) {
                        DMM_INC(out_window, DmmStatASkip);
                        if (!(a >= 1e-8f)) DMM_INC(out_window, DmmStatAUnder); else DMM_INC(out_window, DmmStatANonFinite);
                        continue;
                    }
                    const float w = sat_M0 * a;
                    for (int ch = 0; ch < CHANNELS; ch++) C[ch] += features[alpha_id[j] * CHANNELS + ch] * w;
                    last_contributor = contributor;
                    if (w > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    DMM_INC(out_window, DmmStatG1Steps);
                    const float Mnew1 = sat_M0 * (1.0f - a);
                    if (Mnew1 < 0.01f) {
                        sat_M0 = fmaxf(Mnew1, 0.0f);
                        DMM_INC(out_window, DmmStatEarly);
                        done = true; break;
                    }
                    float M1, m1x, m1y, s1xx, s1xy, s1yy;
                    dmm_seq_apply(sat_M0, sat_mux, sat_muy, sat_sxx, sat_sxy, sat_syy, a, dmx, dmy,
                                  cxx, cxy, cyy, M1, m1x, m1y, s1xx, s1xy, s1yy);
                    DMM_INC(out_window, DmmStatPsdCalls);
                    sat_M0 = M1; sat_mux = m1x; sat_muy = m1y;
                    sat_sxx = s1xx; sat_sxy = s1xy; sat_syy = s1yy;
                    continue;
                }

                // ---- modes 2,3,4 share the pending-A / pair structure ----
                if (!dmm_pending) {
                    dmm_pending = true; dmm_pending_contrib = contributor; dmm_oA = oo;
                    for (int ch = 0; ch < CHANNELS; ch++) dmm_cA[ch] = features[alpha_id[j] * CHANNELS + ch];
                    dmm_Asxx = mAxx; dmm_Asxy = mAxy; dmm_Asyy = mAyy;
                    float dmx, dmy;
                    dmm_single_stats(sat_mux, sat_muy, sat_sxx, sat_sxy, sat_syy, bx, by,
                                     mAxx, mAxy, mAyy, oo, dmm_aA, dmx, dmy,
                                     dmm_CAxx, dmm_CAxy, dmm_CAyy);
                    dmm_pAx = dmx; dmm_pAy = dmy;
                    dmm_lAx = bx - sat_mux; dmm_lAy = by - sat_muy;
                    dmm_inv2(mAxx, mAxy, mAyy, dmm_IAxx, dmm_IAxy, dmm_IAyy);
                    if (dmm_mode >= 4) {
                        const float2 sg = alpha_sigma[j];
                        const float4 nv = alpha_nv1_nv2[j];
                        dmm_Asig1 = sg.x; dmm_Asig2 = sg.y;
                        dmm_Ae1x = nv.x; dmm_Ae1y = nv.y; dmm_Ae2x = nv.z; dmm_Ae2y = nv.w;
                    }
                    if (dmm_mode < 4) {
                        if (!(dmm_aA >= 1e-8f) || !isfinite(dmx) || !isfinite(dmy) ||
                            !isfinite(dmm_CAxx) || !isfinite(dmm_CAxy) || !isfinite(dmm_CAyy) ||
                            !isfinite(dmm_IAxx) || !isfinite(dmm_IAxy) || !isfinite(dmm_IAyy) ||
                            !isfinite(dmm_lAx) || !isfinite(dmm_lAy)) {
                            dmm_pending = false;
                            DMM_INC(out_window, DmmStatASkip);
                            if (!(dmm_aA >= 1e-8f)) DMM_INC(out_window, DmmStatAUnder); else DMM_INC(out_window, DmmStatANonFinite);
                        } else {
                            DMM_INC(out_window, DmmStatPendingA);
                        }
                    } else {
                        // H2: do NOT drop small-a Gaussians -- P_H is the official hybrid sequential
                        // path (which has no a<1e-8 guard). Invalid Gaussian stats simply make the
                        // blend invalid and the pair locally falls back to P_H.
                        DMM_INC(out_window, DmmStatPendingA);
                    }
                    continue;
                }

                // ---- B arrives: all local updates below use the SAME prior still in sat_* ----
                const float swxx = sat_sxx, swxy = sat_sxy, swyy = sat_syy, M0 = sat_M0;
                const float mwx = sat_mux, mwy = sat_muy;
                const float wA_G = M0 * dmm_aA;            // same for G1 sequential and G2 joint (aA against prior)
                const float pAx = dmm_pAx, pAy = dmm_pAy;  // WA posterior mean relative to prior mean
                const float locAx = dmm_lAx, locAy = dmm_lAy;
                const float pBx = bx - mwx, pBy = by - mwy;
                float aB, dBx, dBy, CBxx, CBxy, CByy;
                dmm_single_stats(mwx, mwy, swxx, swxy, swyy, bx, by, mAxx, mAxy, mAyy, oo,
                                 aB, dBx, dBy, CBxx, CBxy, CByy);
                if (dmm_mode < 4 && (!(aB >= 1e-8f) || !isfinite(dBx) || !isfinite(dBy) ||
                    !isfinite(CBxx) || !isfinite(CBxy) || !isfinite(CByy))) {
                    DMM_INC(out_window, DmmStatBSkip);
                    if (!(aB >= 1e-8f)) DMM_INC(out_window, DmmStatBUnder); else DMM_INC(out_window, DmmStatBNonFinite);
                    continue;   // negligible/invalid B: keep pending A, do not touch prior state
                }
                // H2 family: no Gaussian small-a skip; invalid blend values -> local fallback to P_H.
                if (dmm_mode >= 4) {
                    if (!isfinite(dmm_aA) || !isfinite(aB) || !isfinite(dBx) || !isfinite(dBy) ||
                        !isfinite(CBxx) || !isfinite(CBxy) || !isfinite(CByy) ||
                        !isfinite(dmm_pAx) || !isfinite(dmm_pAy) || !isfinite(dmm_CAxx) ||
                        !isfinite(dmm_CAxy) || !isfinite(dmm_CAyy))
                        DMM_INC(out_window, DmmStatSpareA);
                }

                if (dmm_mode == 6 || dmm_mode == 7) {
                    // -------- adaptive pairing decision (P2 threshold on min(aA,aB); P3 limited lookahead) --------
                    bool weak = false;
                    if (dmm_mode == 6) {
                        // P2: importance-aware. score1 = min(aA, aB) against prior; tau = aniso_tau argument.
                        DMM_INC(out_window, DmmStatLookaheadChecks);
                        const float score1 = fminf(dmm_aA, aB);
                        if (score1 < aniso_tau) weak = true;
                    } else {
                        // P3: compare AB vs BC (limited to next effective candidate in this tile batch).
                        const float scoreAB = fminf(dmm_aA, aB);
                        int kk = -1;
                        const int jmax = min(BLOCK_SIZE, toDo);
                        for (int k = j + 1; k < jmax; ++k) {
                            if (alpha_cov_o[k].w >= MIN_ALPHA) { kk = k; break; }
                        }
                        if (kk >= 0) {
                            DMM_INC(out_window, DmmStatLookaheadChecks);
                            const float4 covC = alpha_cov_o[kk];
                            const float2 xyC = alpha_xy[kk];
                            float aC, dCx, dCy, cCxx, cCxy, cCyy;
                            dmm_single_stats(mwx, mwy, swxx, swxy, swyy, xyC.x - pixf.x, xyC.y - pixf.y,
                                             covC.x, covC.y, covC.z, covC.w, aC, dCx, dCy, cCxx, cCxy, cCyy);
                            const float scoreBC = fminf(aB, aC);
                            if (scoreAB < scoreBC) weak = true;
                        } else {
                            DMM_INC(out_window, DmmStatLookaheadMissing);
                        }
                    }
                    if (weak) {
                        if (dmm_mode == 6) DMM_INC(out_window, DmmStatWeakSingle); else DMM_INC(out_window, DmmStatLookaheadWeak);
                        // 1) official single hybrid step for A (full CTW coverage / contribution)
                        float wS = 0.0f; bool stopS = false;
                        dmm_hybrid_official_step(sat_M0, sat_mux, sat_muy, sat_sxx, sat_sxy, sat_syy,
                                                 mwx + locAx, mwy + locAy, dmm_Asxx, dmm_Asxy, dmm_Asyy, dmm_oA,
                                                 dmm_Asig1, dmm_Asig2, dmm_Ae1x, dmm_Ae1y, dmm_Ae2x, dmm_Ae2y,
                                                 dmm_gamma, wS, stopS);
                        DMM_INC(out_window, DmmStatPsdCalls);
                        for (int ch = 0; ch < CHANNELS; ch++) C[ch] += dmm_cA[ch] * wS;
                        last_contributor = dmm_pending_contrib;
                        if (wS > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                        if (stopS) { dmm_pending = false; DMM_INC(out_window, DmmStatEarly); done = true; break; }
                        // 2) B becomes the new pending A; Gaussian stats recomputed against the updated window
                        dmm_pending = true; dmm_pending_contrib = contributor; dmm_oA = oo;
                        for (int ch = 0; ch < CHANNELS; ch++) dmm_cA[ch] = features[alpha_id[j] * CHANNELS + ch];
                        dmm_Asxx = mAxx; dmm_Asxy = mAxy; dmm_Asyy = mAyy;
                        float dmx2, dmy2;
                        dmm_single_stats(sat_mux, sat_muy, sat_sxx, sat_sxy, sat_syy, bx, by,
                                         mAxx, mAxy, mAyy, oo, dmm_aA, dmx2, dmy2,
                                         dmm_CAxx, dmm_CAxy, dmm_CAyy);
                        dmm_pAx = dmx2; dmm_pAy = dmy2;
                        dmm_lAx = bx - sat_mux; dmm_lAy = by - sat_muy;
                        dmm_inv2(mAxx, mAxy, mAyy, dmm_IAxx, dmm_IAxy, dmm_IAyy);
                        const float2 sgP = alpha_sigma[j]; const float4 nvP = alpha_nv1_nv2[j];
                        dmm_Asig1 = sgP.x; dmm_Asig2 = sgP.y;
                        dmm_Ae1x = nvP.x; dmm_Ae1y = nvP.y; dmm_Ae2x = nvP.z; dmm_Ae2y = nvP.w;
                        DMM_INC(out_window, DmmStatPendingA);
                        continue;
                    } else {
                        DMM_INC(out_window, DmmStatStrongPairs);
                    }
                }

                if (dmm_mode == 3) {
                    // ================= G2 joint: true K=2 delayed moment matching =================
                    float IBxx, IBxy, IByy; dmm_inv2(mAxx, mAxy, mAyy, IBxx, IBxy, IByy);
                    float IWxx, IWxy, IWyy; dmm_inv2(swxx, swxy, swyy, IWxx, IWxy, IWyy);
                    const float Pxx = IWxx + dmm_IAxx + IBxx, Pxy = IWxy + dmm_IAxy + IBxy, Pyy = IWyy + dmm_IAyy + IByy;
                    const float detP = fmaxf(Pxx * Pyy - Pxy * Pxy, 1e-24f);
                    const float detW = fmaxf(swxx * swyy - swxy * swxy, 1e-24f);
                    float CABxx, CABxy, CAByy; dmm_inv2(Pxx, Pxy, Pyy, CABxx, CABxy, CAByy);
                    const float bxAB = dmm_IAxx * locAx + dmm_IAxy * locAy + IBxx * pBx + IBxy * pBy;
                    const float byAB = dmm_IAxy * locAx + dmm_IAyy * locAy + IBxy * pBx + IByy * pBy;
                    const float mxAB = CABxx * bxAB + CABxy * byAB, myAB = CABxy * bxAB + CAByy * byAB;
                    const float cexp = locAx * (dmm_IAxx * locAx + dmm_IAxy * locAy) + locAy * (dmm_IAxy * locAx + dmm_IAyy * locAy)
                                     + pBx * (IBxx * pBx + IBxy * pBy) + pBy * (IBxy * pBx + IByy * pBy);
                    float aAB = fmaxf(dmm_oA * oo / sqrtf(fmaxf(detW * detP, 1e-30f)) * __expf(-0.5f * fmaxf(cexp - (bxAB * mxAB + byAB * myAB), 0.0f)), 0.0f);
                    const float aAB_lo = fmaxf(0.0f, dmm_aA + aB - 1.0f);
                    const float aAB_hi = fminf(dmm_aA, aB);
                    if (aAB < aAB_lo) { aAB = aAB_lo; DMM_INC(out_window, DmmStatAABLo); }
                    else if (aAB > aAB_hi) { aAB = aAB_hi; DMM_INC(out_window, DmmStatAABHi); }
                    const float wA = wA_G;
                    float wB = M0 * (aB - aAB);
                    if (wB < 0.0f) { wB = 0.0f; DMM_INC(out_window, DmmStatWBNeg); }
                    for (int ch = 0; ch < CHANNELS; ch++) C[ch] += dmm_cA[ch] * wA + features[alpha_id[j] * CHANNELS + ch] * wB;
                    last_contributor = contributor;
                    if (wA > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    if (wB > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    float Mnew = M0 * (1.0f - dmm_aA - aB + aAB);
                    dmm_pending = false;
                    DMM_INC(out_window, DmmStatPairs);
                    if (Mnew < 0.01f) { sat_M0 = fmaxf(Mnew, 0.0f); DMM_INC(out_window, DmmStatEarly); done = true; break; }
                    if (Mnew < 0.0f) DMM_INC(out_window, DmmStatMassNeg);
                    const float M1x = -M0 * (dmm_aA * pAx + aB * dBx - aAB * mxAB);
                    const float M1y = -M0 * (dmm_aA * pAy + aB * dBy - aAB * myAB);
                    const float q2xx = M0 * (swxx - dmm_aA * (dmm_CAxx + pAx * pAx) - aB * (CBxx + dBx * dBx) + aAB * (CABxx + mxAB * mxAB));
                    const float q2xy = M0 * (swxy - dmm_aA * (dmm_CAxy + pAx * pAy) - aB * (CBxy + dBx * dBy) + aAB * (CABxy + mxAB * myAB));
                    const float q2yy = M0 * (swyy - dmm_aA * (dmm_CAyy + pAy * pAy) - aB * (CByy + dBy * dBy) + aAB * (CAByy + myAB * myAB));
                    const float dmx = M1x / Mnew, dmy = M1y / Mnew;
                    const float nxx = q2xx / Mnew - dmx * dmx, nxy = q2xy / Mnew - dmx * dmy, nyy = q2yy / Mnew - dmy * dmy;
                    float3 Sn = sat_psd_clamp(make_float3(nxx, nxy, nyy), 1e-4f);
                    DMM_INC(out_window, DmmStatPsdCalls);
                    sat_M0 = Mnew; sat_mux = mwx + dmx; sat_muy = mwy + dmy;
                    sat_sxx = Sn.x; sat_sxy = Sn.y; sat_syy = Sn.z;
                    continue;
                }

                if (dmm_mode == 2) {
                    // ================= G2 sequential: same pending/pair structure, two ordered single-Gaussian updates =================
                    float Mg1, mg1x, mg1y, sg1xx, sg1xy, sg1yy;
                    dmm_seq_apply(M0, mwx, mwy, swxx, swxy, swyy, dmm_aA, pAx, pAy,
                                  dmm_CAxx, dmm_CAxy, dmm_CAyy, Mg1, mg1x, mg1y, sg1xx, sg1xy, sg1yy);
                    DMM_INC(out_window, DmmStatPsdCalls);
                    float aB2, dB2x, dB2y, CB2xx, CB2xy, CB2yy;
                    dmm_single_stats(mg1x, mg1y, sg1xx, sg1xy, sg1yy, bx, by, mAxx, mAxy, mAyy, oo,
                                     aB2, dB2x, dB2y, CB2xx, CB2xy, CB2yy);
                    if (!(aB2 >= 1e-8f) || !isfinite(dB2x) || !isfinite(dB2y) ||
                        !isfinite(CB2xx) || !isfinite(CB2xy) || !isfinite(CB2yy)) {
                        DMM_INC(out_window, DmmStatBSkip);
                        if (!(aB2 >= 1e-8f)) DMM_INC(out_window, DmmStatBUnder); else DMM_INC(out_window, DmmStatBNonFinite);
                        continue;   // keep pending A, do not touch prior state
                    }
                    float M2, m2x, m2y, s2xx, s2xy, s2yy;
                    dmm_seq_apply(Mg1, mg1x, mg1y, sg1xx, sg1xy, sg1yy, aB2, dB2x, dB2y,
                                  CB2xx, CB2xy, CB2yy, M2, m2x, m2y, s2xx, s2xy, s2yy);
                    DMM_INC(out_window, DmmStatPsdCalls);
                    const float wB2 = Mg1 * aB2;
                    for (int ch = 0; ch < CHANNELS; ch++) C[ch] += dmm_cA[ch] * wA_G + features[alpha_id[j] * CHANNELS + ch] * wB2;
                    last_contributor = contributor;
                    if (wA_G > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    if (wB2 > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    dmm_pending = false;
                    DMM_INC(out_window, DmmStatPairs);
                    DMM_INC(out_window, DmmStatG1Steps);
                    if (M2 < 0.01f) { sat_M0 = fmaxf(M2, 0.0f); DMM_INC(out_window, DmmStatEarly); done = true; break; }
                    sat_M0 = M2; sat_mux = m2x; sat_muy = m2y; sat_sxx = s2xx; sat_sxy = s2xy; sat_syy = s2yy;
                    continue;
                }

                // ================= dmm_mode == 4: Hybrid DMM H2 =================
                // P_H = HybridSequential(P,A,B): exact official hybrid steps (CTW when dmm_gamma != 1)
                const float gamma = dmm_gamma;
                float hM0 = M0, hmx = mwx, hmy = mwy, hsxx = swxx, hsxy = swxy, hsyy = swyy;
                float wAH = 0.0f; bool stopH = false;
                dmm_hybrid_official_step(hM0, hmx, hmy, hsxx, hsxy, hsyy,
                                         mwx + locAx, mwy + locAy, dmm_Asxx, dmm_Asxy, dmm_Asyy, dmm_oA,
                                         dmm_Asig1, dmm_Asig2, dmm_Ae1x, dmm_Ae1y, dmm_Ae2x, dmm_Ae2y,
                                         gamma, wAH, stopH);
                DMM_INC(out_window, DmmStatPsdCalls);
                if (stopH) {
                    // official hybrid would early-stop after A: apply only A's hybrid weight and terminate
                    for (int ch = 0; ch < CHANNELS; ch++) C[ch] += dmm_cA[ch] * wAH;
                    last_contributor = dmm_pending_contrib;
                    if (wAH > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    sat_M0 = fmaxf(hM0, 0.0f);
                    dmm_pending = false;
                    DMM_INC(out_window, DmmStatHEarlyA);
                    DMM_INC(out_window, DmmStatEarly);
                    done = true; break;
                }
                const float2 sigB = alpha_sigma[j]; const float4 nvB = alpha_nv1_nv2[j];
                float wBH = 0.0f; bool stopH2 = false;
                dmm_hybrid_official_step(hM0, hmx, hmy, hsxx, hsxy, hsyy,
                                         bx, by, mAxx, mAxy, mAyy, oo,
                                         sigB.x, sigB.y, nvB.x, nvB.y, nvB.z, nvB.w,
                                         gamma, wBH, stopH2);
                DMM_INC(out_window, DmmStatPsdCalls);
                if (dmm_eta == 0.0f) {
                    // exact P_H path: exactly reproduce official hybrid (and CTW) accumulation order
                    for (int ch = 0; ch < CHANNELS; ch++) {
                        C[ch] += dmm_cA[ch] * wAH;
                        C[ch] += features[alpha_id[j] * CHANNELS + ch] * wBH;
                    }
                    last_contributor = contributor;
                    if (wAH > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    if (wBH > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    dmm_pending = false;
                    DMM_INC(out_window, DmmStatPairs);
                    if (stopH2) { sat_M0 = fmaxf(hM0, 0.0f); DMM_INC(out_window, DmmStatEarly); done = true; break; }
                    sat_M0 = hM0; sat_mux = hmx; sat_muy = hmy; sat_sxx = hsxx; sat_sxy = hsxy; sat_syy = hsyy;
                    continue;
                }
                if (stopH2) {
                    // PH alone early-stops at B: official hybrid would stop here; use PH only
                    for (int ch = 0; ch < CHANNELS; ch++) {
                        C[ch] += dmm_cA[ch] * wAH;
                        C[ch] += features[alpha_id[j] * CHANNELS + ch] * wBH;
                    }
                    last_contributor = contributor;
                    if (wAH > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    if (wBH > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                    dmm_pending = false;
                    DMM_INC(out_window, DmmStatPairs);
                    DMM_INC(out_window, DmmStatEarly);
                    sat_M0 = fmaxf(hM0, 0.0f);
                    done = true; break;
                }
                const float M2H = hM0;

                // P_G1 = GaussianSequential(P,A,B)
                float Mg1, mg1x, mg1y, sg1xx, sg1xy, sg1yy;
                dmm_seq_apply(M0, mwx, mwy, swxx, swxy, swyy, dmm_aA, pAx, pAy,
                              dmm_CAxx, dmm_CAxy, dmm_CAyy, Mg1, mg1x, mg1y, sg1xx, sg1xy, sg1yy);
                DMM_INC(out_window, DmmStatPsdCalls);
                float aB1, dB1x, dB1y, CB1xx, CB1xy, CB1yy;
                dmm_single_stats(mg1x, mg1y, sg1xx, sg1xy, sg1yy, bx, by, mAxx, mAxy, mAyy, oo,
                                 aB1, dB1x, dB1y, CB1xx, CB1xy, CB1yy);
                float Mg12, mg12x, mg12y, sg12xx, sg12xy, sg12yy;
                dmm_seq_apply(Mg1, mg1x, mg1y, sg1xx, sg1xy, sg1yy, aB1, dB1x, dB1y,
                              CB1xx, CB1xy, CB1yy, Mg12, mg12x, mg12y, sg12xx, sg12xy, sg12yy);
                DMM_INC(out_window, DmmStatPsdCalls);
                const float wAG1 = wA_G;
                const float wBG1 = Mg1 * aB1;

                // P_G2 = GaussianJoint(P,A,B)
                float IBxx, IBxy, IByy; dmm_inv2(mAxx, mAxy, mAyy, IBxx, IBxy, IByy);
                float IWxx, IWxy, IWyy; dmm_inv2(swxx, swxy, swyy, IWxx, IWxy, IWyy);
                const float Pxx = IWxx + dmm_IAxx + IBxx, Pxy = IWxy + dmm_IAxy + IBxy, Pyy = IWyy + dmm_IAyy + IByy;
                const float detP = fmaxf(Pxx * Pyy - Pxy * Pxy, 1e-24f);
                const float detW = fmaxf(swxx * swyy - swxy * swxy, 1e-24f);
                float CABxx, CABxy, CAByy; dmm_inv2(Pxx, Pxy, Pyy, CABxx, CABxy, CAByy);
                const float bxAB = dmm_IAxx * locAx + dmm_IAxy * locAy + IBxx * pBx + IBxy * pBy;
                const float byAB = dmm_IAxy * locAx + dmm_IAyy * locAy + IBxy * pBx + IByy * pBy;
                const float mxAB = CABxx * bxAB + CABxy * byAB, myAB = CABxy * bxAB + CAByy * byAB;
                const float cexp = locAx * (dmm_IAxx * locAx + dmm_IAxy * locAy) + locAy * (dmm_IAxy * locAx + dmm_IAyy * locAy)
                                 + pBx * (IBxx * pBx + IBxy * pBy) + pBy * (IBxy * pBx + IByy * pBy);
                float aAB = fmaxf(dmm_oA * oo / sqrtf(fmaxf(detW * detP, 1e-30f)) * __expf(-0.5f * fmaxf(cexp - (bxAB * mxAB + byAB * myAB), 0.0f)), 0.0f);
                const float aAB_lo = fmaxf(0.0f, dmm_aA + aB - 1.0f);
                const float aAB_hi = fminf(dmm_aA, aB);
                if (aAB < aAB_lo) { aAB = aAB_lo; DMM_INC(out_window, DmmStatAABLo); }
                else if (aAB > aAB_hi) { aAB = aAB_hi; DMM_INC(out_window, DmmStatAABHi); }
                const float wAG2 = wA_G;
                float wBG2 = M0 * (aB - aAB);
                if (wBG2 < 0.0f) { wBG2 = 0.0f; DMM_INC(out_window, DmmStatWBNeg); }
                const float M2G = M0 * (1.0f - dmm_aA - aB + aAB);
                const float Q1G2x = -M0 * (dmm_aA * pAx + aB * dBx - aAB * mxAB);
                const float Q1G2y = -M0 * (dmm_aA * pAy + aB * dBy - aAB * myAB);
                const float Q2G2xx = M0 * (swxx - dmm_aA * (dmm_CAxx + pAx * pAx) - aB * (CBxx + dBx * dBx) + aAB * (CABxx + mxAB * mxAB));
                const float Q2G2xy = M0 * (swxy - dmm_aA * (dmm_CAxy + pAx * pAy) - aB * (CBxy + dBx * dBy) + aAB * (CABxy + mxAB * myAB));
                const float Q2G2yy = M0 * (swyy - dmm_aA * (dmm_CAyy + pAy * pAy) - aB * (CByy + dBy * dBy) + aAB * (CAByy + myAB * myAB));

                // raw moments of P_H and P_G1 in prior-mean-local coordinates
                const float dHx = hmx - mwx, dHy = hmy - mwy;
                const float Q1Hx = M2H * dHx, Q1Hy = M2H * dHy;
                const float Q2Hxx = M2H * (hsxx + dHx * dHx), Q2Hxy = M2H * (hsxy + dHx * dHy), Q2Hyy = M2H * (hsyy + dHy * dHy);
                const float dGx = mg12x - mwx, dGy = mg12y - mwy;
                const float Q1G1x = Mg12 * dGx, Q1G1y = Mg12 * dGy;
                const float Q2G1xx = Mg12 * (sg12xx + dGx * dGx), Q2G1xy = Mg12 * (sg12xy + dGx * dGy), Q2G1yy = Mg12 * (sg12yy + dGy * dGy);

#if DMM_HIST
                {
                    const float hminab = fminf(dmm_aA, aB);
                    atomicAdd(&dmm_shist[0 * DMM_HIST_BINS + dmm_hist_bin(dmm_aA)], 1u);
                    atomicAdd(&dmm_shist[1 * DMM_HIST_BINS + dmm_hist_bin(aB)], 1u);
                    atomicAdd(&dmm_shist[2 * DMM_HIST_BINS + dmm_hist_bin(hminab)], 1u);
                    atomicAdd(&dmm_shist[3 * DMM_HIST_BINS + dmm_hist_bin(aAB)], 1u);
                    atomicAdd(&dmm_shist[4 * DMM_HIST_BINS + dmm_hist_bin(fabsf(wBG2 - wBG1))], 1u);
                }
#endif

                // P_new = P_H + eta*(P_G2 - P_G1); shrink eta locally until physical constraints hold
                float eta = dmm_eta;
                bool okblend = false;
                float wAnew = 0.0f, wBnew = 0.0f, Q0new = 0.0f, Q1xnew = 0.0f, Q1ynew = 0.0f, Q2xxnew = 0.0f, Q2xynew = 0.0f, Q2yynew = 0.0f;
                for (int it = 0; it < 8; ++it) {
                    wAnew = wAH + eta * (wAG2 - wAG1);
                    wBnew = wBH + eta * (wBG2 - wBG1);
                    Q0new = M2H + eta * (M2G - Mg12);
                    Q1xnew = Q1Hx + eta * (Q1G2x - Q1G1x);
                    Q1ynew = Q1Hy + eta * (Q1G2y - Q1G1y);
                    Q2xxnew = Q2Hxx + eta * (Q2G2xx - Q2G1xx);
                    Q2xynew = Q2Hxy + eta * (Q2G2xy - Q2G1xy);
                    Q2yynew = Q2Hyy + eta * (Q2G2yy - Q2G1yy);
                    if (dmm_blend_valid(M0, wAnew, wBnew, Q0new, Q1xnew, Q1ynew, Q2xxnew, Q2xynew, Q2yynew)) { okblend = true; break; }
                    DMM_INC(out_window, DmmStatBlendReject);
                    DMM_INC(out_window, DmmStatEtaHalvings);
                    eta *= 0.5f;
                }
                DMM_INC(out_window, DmmStatBlendAttempts);
                if (!okblend) {
                    DMM_INC(out_window, DmmStatEtaFallback);
                    eta = 0.0f;
                    wAnew = wAH; wBnew = wBH; Q0new = M2H;
                    Q1xnew = Q1Hx; Q1ynew = Q1Hy; Q2xxnew = Q2Hxx; Q2xynew = Q2Hxy; Q2yynew = Q2Hyy;
                } else if (eta < dmm_eta) {
                    DMM_INC(out_window, DmmStatEtaShrink);
                }
                DMM_ADD(out_window, DmmStatEtaSum, eta);
#if DMM_HIST
                dmm_lh_absdw += fabsf(wBnew - wBH);
                dmm_lh_m0 += M0;
                dmm_lh_absdww += fabsf(wBnew - wBH) * M0;
                dmm_lh_dw += (wBnew - wBH);
                dmm_lh_wbj += wBG2;
#endif
                for (int ch = 0; ch < CHANNELS; ch++) C[ch] += dmm_cA[ch] * wAnew + features[alpha_id[j] * CHANNELS + ch] * wBnew;
                last_contributor = contributor;
                if (wAnew > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                if (wBnew > 0.0f) DMM_INC(out_window, DmmStatWeighted);
                dmm_pending = false;
                DMM_INC(out_window, DmmStatPairs);
                if (Q0new < 0.0001f) { sat_M0 = fmaxf(Q0new, 0.0f); DMM_INC(out_window, DmmStatEarly); done = true; break; }
                const float invQ = 1.0f / Q0new;
                const float dmx = Q1xnew * invQ, dmy = Q1ynew * invQ;
                const float nxx = Q2xxnew * invQ - dmx * dmx;
                const float nxy = Q2xynew * invQ - dmx * dmy;
                const float nyy = Q2yynew * invQ - dmy * dmy;
                float3 Sn = sat_psd_clamp(make_float3(nxx, nxy, nyy), 1e-4f);
                DMM_INC(out_window, DmmStatPsdCalls);
                sat_M0 = Q0new; sat_mux = mwx + dmx; sat_muy = mwy + dmy;
                sat_sxx = Sn.x; sat_sxy = Sn.y; sat_syy = Sn.z;
                continue;
            }

            if (point_sample) {
                
                const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
                const float3 con = inverse(make_float3(cov_o.x, cov_o.y, cov_o.z));
                const float power = -0.5f * (con.x * d.x * d.x + con.z * d.y * d.y) - con.y * d.x * d.y;
                if (power > 0.0f) continue;
                const float alpha = fminf(0.99f, cov_o.w * __expf(power));
                if (alpha < MIN_ALPHA) continue;
                const float weight = T_val * alpha;
                for (int ch = 0; ch < CHANNELS; ch++)
                    C[ch] += features[alpha_id[j] * CHANNELS + ch] * weight;
                last_contributor = contributor;
                T_val = T_val - weight;
                if (T_val < 0.0001f) { done = true; break; }
                continue;
            }

            if (gaussian_window || hybrid_window || adaptive_window) {

                const float2 mu_s = { xy.x - pixf.x, xy.y - pixf.y };
                const float3 Sig_s = make_float3(cov_o.x, cov_o.y, cov_o.z); 
                const float o = cov_o.w;
                const float3 Sig_w = make_float3(sat_sxx, sat_sxy, sat_syy);
                const float2 dmu = { sat_mux - mu_s.x, sat_muy - mu_s.y };

                bool path_hybrid = hybrid_window;
                bool path_iso = false;
                if (adaptive_window) {
                    const float tr = Sig_s.x + Sig_s.z;
                    const float det = Sig_s.x * Sig_s.z - Sig_s.y * Sig_s.y;
                    const float disc = sqrtf(fmaxf(tr * tr - 4.0f * det, 0.0f));
                    const float l1 = 0.5f * (tr + disc), l2 = 0.5f * (tr - disc);
                    const float rho = l1 / fmaxf(l2, 1e-12f);
                    path_hybrid = (rho > aniso_tau);   
                    path_iso = !path_hybrid;           
                }
                float a;
                float3 conic;
                if (path_iso) {
                    
                    const float ss = sqrtf(0.5f * (Sig_s.x + Sig_s.z));
                    const float inv_ss2 = safe_inverse(ss * ss);
                    conic = make_float3(inv_ss2, 0.0f, inv_ss2);
                    const float h1 = sqrtf(3.0f * fmaxf(sat_sxx, 1e-12f));
                    const float h2 = sqrtf(3.0f * fmaxf(sat_syy, 1e-12f));
                    const float is = safe_inverse(ss);
                    const float U2 = (dmu.x + h1) * is, U1 = (dmu.x - h1) * is;
                    const float V2 = (dmu.y + h2) * is, V1 = (dmu.y - h2) * is;
                    const float intU = ss * (float)M_SQRT_PI_2 * (erff(U2 * (float)M_INV_SQRT_2) - erff(U1 * (float)M_INV_SQRT_2));
                    const float intV = ss * (float)M_SQRT_PI_2 * (erff(V2 * (float)M_INV_SQRT_2) - erff(V1 * (float)M_INV_SQRT_2));
                    const float Kbox = intU * intV / fmaxf(4.0f * h1 * h2, 1e-20f);
                    a = fminf(o * fminf(Kbox, 1.0f), 0.99f);
                } else if (path_hybrid) {
                    conic = inverse(Sig_s);

                    const float sigma1 = alpha_sigma[j].x, sigma2 = alpha_sigma[j].y;
                    const float2 e1 = { alpha_nv1_nv2[j].x, alpha_nv1_nv2[j].y };
                    const float2 e2 = { alpha_nv1_nv2[j].z, alpha_nv1_nv2[j].w };
                    const float u = dmu.x * e1.x + dmu.y * e1.y;
                    const float v = dmu.x * e2.x + dmu.y * e2.y;
                    const float vw1 = e1.x * e1.x * sat_sxx + 2.0f * e1.x * e1.y * sat_sxy + e1.y * e1.y * sat_syy;
                    const float vw2 = e2.x * e2.x * sat_sxx + 2.0f * e2.x * e2.y * sat_sxy + e2.y * e2.y * sat_syy;
                    const float h1 = sqrtf(3.0f * fmaxf(vw1, 1e-12f));
                    const float h2 = sqrtf(3.0f * fmaxf(vw2, 1e-12f));
                    const float is1 = safe_inverse(sigma1), is2 = safe_inverse(sigma2);
                    const float U2 = (u + h1) * is1, U1 = (u - h1) * is1;
                    const float V2 = (v + h2) * is2, V1 = (v - h2) * is2;
                    const float intU = sigma1 * (float)M_SQRT_PI_2 * (erff(U2 * (float)M_INV_SQRT_2) - erff(U1 * (float)M_INV_SQRT_2));
                    const float intV = sigma2 * (float)M_SQRT_PI_2 * (erff(V2 * (float)M_INV_SQRT_2) - erff(V1 * (float)M_INV_SQRT_2));
                    const float Kbox = intU * intV / fmaxf(4.0f * h1 * h2, 1e-20f);
                    if (dmm_gamma != 1.0f) {
                        const float Kboxg = powf(fmaxf(Kbox, 1e-20f), dmm_gamma);
                        a = fminf(o * fminf(Kboxg, 1.0f), 0.99f);
                    } else {
                        a = fminf(o * fminf(Kbox, 1.0f), 0.99f);
                    }
                } else {
                    conic = inverse(Sig_s);
                    
                    const float3 S = make_float3(sat_sxx + Sig_s.x, sat_sxy + Sig_s.y, sat_syy + Sig_s.z);
                    const float3 Sinv = inverse(S);
                    const float qf = fmaxf(Sinv.x * dmu.x * dmu.x + 2.0f * Sinv.y * dmu.x * dmu.y + Sinv.z * dmu.y * dmu.y, 0.0f);
                    const float detprod = fmaxf(determinant(conic) * determinant(S), 1e-20f);
                    float K = __expf(-0.5f * qf) * rsqrtf(detprod);
                    K = fminf(K, 1.0f);
                    a = fminf(o * K, 0.99f);   
                }
                const float w = sat_M0 * a;

                {
                    const float wtr = sat_sxx + sat_syy;
                    const float wdet = sat_sxx * sat_syy - sat_sxy * sat_sxy;
                    const float wdisc = sqrtf(fmaxf(wtr * wtr - 4.0f * wdet, 0.0f));
                    const float wl1 = 0.5f * (wtr + wdisc), wl2 = 0.5f * (wtr - wdisc);
                    const float aniso = wl1 / fmaxf(wl2, 1e-12f);
                    const uint32_t gid = alpha_id[j];
                    atomicAdd(&out_window[2 * gid + 0], w * aniso);
                    atomicAdd(&out_window[2 * gid + 1], w);
                }
                last_contributor = contributor;
                for (int ch = 0; ch < CHANNELS; ch++)
                    C[ch] += features[alpha_id[j] * CHANNELS + ch] * w;
                const float3 Siw_inv = inverse(Sig_w);
                const float3 A = make_float3(Siw_inv.x + conic.x, Siw_inv.y + conic.y, Siw_inv.z + conic.z);
                const float3 Sig3 = inverse(A);
                const float2 tt = { Siw_inv.x * sat_mux + Siw_inv.y * sat_muy + conic.x * mu_s.x + conic.y * mu_s.y,
                                    Siw_inv.y * sat_mux + Siw_inv.z * sat_muy + conic.y * mu_s.x + conic.z * mu_s.y };
                const float2 mu3 = { Sig3.x * tt.x + Sig3.y * tt.y, Sig3.y * tt.x + Sig3.z * tt.y };
                const float M0n = sat_M0 * (1.0f - a);
                if (M0n < 0.0001f) { sat_M0 = M0n; done = true; break; } 
                const float inv1 = 1.0f / (1.0f - a);
                const float2 mu_wn = { (sat_mux - a * mu3.x) * inv1, (sat_muy - a * mu3.y) * inv1 };
                const float2 da = { sat_mux - mu_wn.x, sat_muy - mu_wn.y };
                const float2 db = { mu3.x - mu_wn.x, mu3.y - mu_wn.y };
                const float invM0n = 1.0f / M0n;
                float3 Sig_wn = make_float3(
                    (sat_M0 * (sat_sxx + da.x * da.x) - sat_M0 * a * (Sig3.x + db.x * db.x)) * invM0n,
                    (sat_M0 * (sat_sxy + da.x * da.y) - sat_M0 * a * (Sig3.y + db.x * db.y)) * invM0n,
                    (sat_M0 * (sat_syy + da.y * da.y) - sat_M0 * a * (Sig3.z + db.y * db.y)) * invM0n);
                Sig_wn = sat_psd_clamp(Sig_wn, footprint_floor ? (1.0f / 12.0f) : 1e-4f); 
                sat_sxx = Sig_wn.x; sat_sxy = Sig_wn.y; sat_syy = Sig_wn.z;
                sat_mux = mu_wn.x; sat_muy = mu_wn.y; sat_M0 = M0n;
                continue;
            }

            const float2 d = T_xy - xy;
            const float2 nv1 = {alpha_nv1_nv2[j].x, alpha_nv1_nv2[j].y}, nv2 = {alpha_nv1_nv2[j].z, alpha_nv1_nv2[j].w};
            const float sigma1 = alpha_sigma[j].x, sigma2 = alpha_sigma[j].y;

            const float2 uv = {dot(d, nv1), dot(d, nv2)};
            const float2 uv_length = (abs(nv1.x) > abs(nv1.y)) ? T_wh : reverse(T_wh); 
            if (uv.x + 0.5f * uv_length.x < -gaussian_max_radius * sigma1 || uv.x - 0.5f * uv_length.x > gaussian_max_radius * sigma1 || uv.y + 0.5f * uv_length.y < -gaussian_max_radius * sigma2 || uv.y - 0.5f * uv_length.y > gaussian_max_radius * sigma2)
                continue;

            const float inv_sigma1 = safe_inverse(sigma1);
            const float inv_sigma2 = safe_inverse(sigma2);
            const float U2 = (uv.x + 0.5f * uv_length.x) * inv_sigma1, U1 = (uv.x - 0.5f * uv_length.x) * inv_sigma1;
            const float V2 = (uv.y + 0.5f * uv_length.y) * inv_sigma2, V1 = (uv.y - 0.5f * uv_length.y) * inv_sigma2;

            if (U2 - U1 < MIN_UV_DIFF || V2 - V1 < MIN_UV_DIFF || U2 - U1 > MAX_UV_DIFF || V2 - V1 > MAX_UV_DIFF)
            {
                const float3 conic = inverse(make_float3(cov_o));
                const float power = -0.5f * (conic.x * d.x * d.x + conic.z * d.y * d.y) - conic.y * d.x * d.y;
                if(power > 0.0f) continue;
                const float alpha = min(0.99f, cov_o.w * exp(power));
                if(alpha < MIN_ALPHA) continue; 
                const float weight = T_val * alpha;

                for (int ch = 0; ch < CHANNELS; ch++)
                    C[ch] += features[alpha_id[j] * CHANNELS + ch] * weight;
                last_contributor = contributor;
                T_val = T_val - weight;
                if (T_val < 0.0001f) {
                    done = true;
                    break;
                }
                continue;
            }

            const float inv_area = 1.0f / (T_wh.x * T_wh.y);

            const float erf_U2 = erff(U2 * (float)M_INV_SQRT_2);
            const float erf_U1 = erff(U1 * (float)M_INV_SQRT_2);
            const float erf_V2 = erff(V2 * (float)M_INV_SQRT_2);
            const float erf_V1 = erff(V1 * (float)M_INV_SQRT_2);
            const float exp_U2 = __expf(-0.5f * U2 * U2);
            const float exp_U1 = __expf(-0.5f * U1 * U1);
            const float exp_V2 = __expf(-0.5f * V2 * V2);
            const float exp_V1 = __expf(-0.5f * V1 * V1);

            const float intU_0th = sigma1 * (float)M_SQRT_PI_2 * (erf_U2 - erf_U1);
            const float intV_0th = sigma2 * (float)M_SQRT_PI_2 * (erf_V2 - erf_V1);
            const float average_alpha = min(0.99f, cov_o.w * intU_0th * intV_0th * inv_area);
            if(average_alpha < MIN_ALPHA) continue; 

            const float weight = T_val * average_alpha;

            for (int ch = 0; ch < CHANNELS; ch++)
                C[ch] += features[alpha_id[j] * CHANNELS + ch] * weight;
            last_contributor = contributor;

            const float intU_1st = sigma1 * sigma1 * ((exp_U1 - exp_U2) - 0.0f);  
            const float intV_1st = sigma2 * sigma2 * ((exp_V1 - exp_V2) - 0.0f);

            const float intU_2nd = sigma1 * sigma1 * sigma1 * ((float)M_SQRT_PI_2 * (erf_U2 - erf_U1) - exp_U2 * U2 + exp_U1 * U1);
            const float intV_2nd = sigma2 * sigma2 * sigma2 * ((float)M_SQRT_PI_2 * (erf_V2 - erf_V1) - exp_V2 * V2 + exp_V1 * V1);

            const float T_oia = T_val * cov_o.w * inv_area;
            const float m_0 = T_val - weight;
            const float2 m_1 = make_float2(T_val * uv.x - T_oia * intU_1st * intV_0th,
                                          T_val * uv.y - T_oia * intU_0th * intV_1st);
            const float2 m_2 = make_float2(T_val * (uv.x * uv.x + (uv_length.x * uv_length.x) / 12.0f) - T_oia * intU_2nd * intV_0th,
                                          T_val * (uv.y * uv.y + (uv_length.y * uv_length.y) / 12.0f) - T_oia * intU_0th * intV_2nd);
            const float inv_m_0 = safe_inverse(m_0);
            
            T_val = m_0;
            T_xy = xy + m_1.x * inv_m_0 * nv1 + m_1.y * inv_m_0 * nv2;
            const float2 T_var = fmaxf(m_2 * inv_m_0 - m_1 * m_1 * inv_m_0 * inv_m_0, make_float2(0.001f, 0.001f));
            T_wh = (abs(nv1.x) > abs(nv1.y)) ? sqrtf(12.0f * T_var) : sqrtf(12.0f * reverse(T_var));
            if (T_val < 0.0001f) {
                done = true;
                break;
            }
        }
    }

    if (dmm_pending && !done) {
        if (dmm_mode >= 4) {
            // Odd trailing A for Hybrid DMM: exact official hybrid single step on the prior window.
            float wA = 0.0f; bool stop = false;
            dmm_hybrid_official_step(sat_M0, sat_mux, sat_muy, sat_sxx, sat_sxy, sat_syy,
                                     sat_mux + dmm_lAx, sat_muy + dmm_lAy, dmm_Asxx, dmm_Asxy, dmm_Asyy, dmm_oA,
                                     dmm_Asig1, dmm_Asig2, dmm_Ae1x, dmm_Ae1y, dmm_Ae2x, dmm_Ae2y,
                                     dmm_gamma, wA, stop);
            DMM_INC(out_window, DmmStatPsdCalls);
            for (int ch = 0; ch < CHANNELS; ch++) C[ch] += dmm_cA[ch] * wA;
            last_contributor = dmm_pending_contrib;
            if (wA > 0.0f) DMM_INC(out_window, DmmStatWeighted);
            DMM_INC(out_window, DmmStatFlush);
            if (stop) { DMM_INC(out_window, DmmStatEarly); done = true; }
            dmm_pending = false;
        } else {
            // Odd trailing A: single-Gaussian sequential update on the prior window (G2 modes).
            const float wA = sat_M0 * dmm_aA;
            for (int ch = 0; ch < CHANNELS; ch++) C[ch] += dmm_cA[ch] * wA;
            last_contributor = dmm_pending_contrib;
            if (wA > 0.0f) DMM_INC(out_window, DmmStatWeighted);
            DMM_INC(out_window, DmmStatFlush);
            const float Mnew = sat_M0 * (1.0f - dmm_aA);
            if (Mnew < 0.0001f) { sat_M0 = fmaxf(Mnew, 0.0f); done = true; DMM_INC(out_window, DmmStatEarly); }
            else {
                const float M1x = -sat_M0 * dmm_aA * dmm_pAx, M1y = -sat_M0 * dmm_aA * dmm_pAy;
                const float q2xx = sat_M0 * (sat_sxx - dmm_aA * (dmm_CAxx + dmm_pAx * dmm_pAx));
                const float q2xy = sat_M0 * (sat_sxy - dmm_aA * (dmm_CAxy + dmm_pAx * dmm_pAy));
                const float q2yy = sat_M0 * (sat_syy - dmm_aA * (dmm_CAyy + dmm_pAy * dmm_pAy));
                const float dmx = M1x / Mnew, dmy = M1y / Mnew;
                float3 Sn = sat_psd_clamp(make_float3(q2xx / Mnew - dmx * dmx, q2xy / Mnew - dmx * dmy, q2yy / Mnew - dmy * dmy), 1e-4f);
                DMM_INC(out_window, DmmStatPsdCalls);
                sat_mux += dmx; sat_muy += dmy; sat_sxx = Sn.x; sat_sxy = Sn.y; sat_syy = Sn.z; sat_M0 = Mnew;
            }
            dmm_pending = false;
        }
    }
    if (inside) {
        n_contrib[pix_id] = last_contributor;
        const float Tbg = (gaussian_window || hybrid_window || adaptive_window) ? sat_M0 : T_val; 
        for (int ch = 0; ch < CHANNELS; ch++)
        {
            final_color[ch * H * W + pix_id] = C[ch] + Tbg * bg_color[ch];
            out_color[ch * H * W + pix_id] = C[ch] + Tbg * bg_color[ch];
        }
    }
#if DMM_STATS
    if (dmm_mode > 0) {
        for (int k = 0; k < DmmStatCount; ++k) {
            if (dmm_lcnt[k] != 0u) atomicAdd(((double*)out_window) + k, (double)dmm_lcnt[k]);
        }
    }
#endif
#if DMM_HIST
    if (dmm_mode > 0) {
        block.sync();
        for (int k = (int)block.thread_rank(); k < DMM_HIST_N; k += BLOCK_SIZE) {
            if (dmm_shist[k] != 0u) atomicAdd(((double*)out_window) + DMM_HIST_BASE + k, (double)dmm_shist[k]);
        }
        atomicAdd(((double*)out_window) + 119, (double)dmm_lh_absdw);
        atomicAdd(((double*)out_window) + 120, (double)dmm_lh_m0);
        atomicAdd(((double*)out_window) + 121, (double)dmm_lh_absdww);
        atomicAdd(((double*)out_window) + 122, (double)dmm_lh_dw);
        atomicAdd(((double*)out_window) + 123, (double)dmm_lh_wbj);
    }
#endif
}

void FORWARD::render(
    const dim3 grid, const dim3 block,
    const int W, const int H,
    const float* bg_color,
    const float* colors,
    const uint32_t* point_list,
    const float3* means2D,
    const float4* cov_opacity,
    const float2* lambdas,
    const float4* nv1_nv2,
    const uint2* ranges,
    uint32_t* n_contrib,
    float* final_color,
    float* out_color,
    float* out_window,
    const bool gaussian_window,
    const bool hybrid_window,
    const bool footprint_floor,
    const bool depth_coupled,
    const bool exact_window_grad,
    const bool adaptive_window,
    const float aniso_tau,
    const bool point_sample,
    const int dmm_mode,
    const float dmm_eta,
    const float dmm_gamma
) {
    renderCUDA<NUM_CHANNELS><<<grid, block>>>(
        W, H,
        bg_color,
        colors,
        point_list,
        means2D,
        cov_opacity,
        lambdas,
        nv1_nv2,
        ranges,
        n_contrib,
        final_color,
        out_color,
        out_window,
        gaussian_window,
        hybrid_window,
        footprint_floor,
        depth_coupled,
        exact_window_grad,
        adaptive_window,
        aniso_tau,
        point_sample,
        dmm_mode,
        dmm_eta,
        dmm_gamma);
}

void FORWARD::preprocess(
    const dim3 grid,
    const int P, const int D, const int M,
    const int W, const int H,
    const float focal_x, const float focal_y,
    const float tan_fovx, const float tan_fovy,
    const float* means3D,
    const glm::vec3* scales,
    const float scale_modifier,
    const glm::vec4* rotations,
    const float* opacities,
    const float* shs,
    const float* cov3D_precomp,
    const float* colors_precomp,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    int* radii,
    bool* clamped,
    float3* means2D,
    float* depths,
    float* cov3Ds,
    float* rgb,
    float4* cov_opacity,
    float2* lambdas,
    float4* nv1_nv2,
    bool prefiltered
) {
    preprocessCUDA<NUM_CHANNELS><<<(P + 255) / 256, 256>>>(
        grid,
        P, D, M,
        W, H,
        tan_fovx, tan_fovy,
        focal_x, focal_y,
        means3D,
        scales,
        scale_modifier,
        rotations,
        opacities,
        shs,
        cov3D_precomp,
        colors_precomp,
        viewmatrix, 
        projmatrix,
        cam_pos,
        radii,
        clamped,
        means2D,
        depths,
        cov3Ds,
        rgb,
        cov_opacity,
        lambdas,
        nv1_nv2,
        prefiltered
    );
}
