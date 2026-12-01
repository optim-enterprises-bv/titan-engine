
#define MIX_MAX 16
#define CONV_MAX_TAPS 8

// one thread per (sequence, channel): x = [history, cur], y_t = (cur_t + sum_k x[t+k] w[c,k] + dynamic taps) * inv_denom
extern "C" __global__ void ink_conv(
    const float* __restrict__ cur, const float* __restrict__ state, int state_ch, int ch_off,
    const float* __restrict__ w, const float* __restrict__ dyn, int heads,
    float* __restrict__ y, float* __restrict__ state_out, int T, int C, int K, float inv_denom)
{
    const int n = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float win[CONV_MAX_TAPS];
    float wc[CONV_MAX_TAPS];
    const size_t sbase = ((size_t)n * state_ch + ch_off + c) * (K - 1);
    for (int j = 0; j < K - 1; j++) win[j] = state ? state[sbase + j] : 0.f;
    for (int k = 0; k < K; k++) wc[k] = w[(size_t)c * K + k];
    const int per_head = dyn ? C / heads : 1;
    const int hh = dyn ? c / per_head : 0;
    for (int t = 0; t < T; t++) {
        const size_t row = (size_t)n * T + t;
        const float xt = cur[row * C + c];
        win[K - 1] = xt;
        float acc = 0.f;
        for (int k = 0; k < K; k++) acc = fmaf(win[k], wc[k], acc);
        if (dyn) {
            const float* d = dyn + (row * heads + hh) * K;
            for (int lag = 0; lag < K; lag++) acc = fmaf(win[K - 1 - lag], d[lag], acc);
        }
        y[row * C + c] = (xt + acc) * inv_denom;
        for (int k = 0; k < K - 1; k++) win[k] = win[k + 1];
    }
    for (int j = 0; j < K - 1; j++) state_out[sbase + j] = win[j];
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// block per (row, query): softmax over the RMS-normalized states of (state . query)/sqrt(E), then the weighted sum
extern "C" __global__ void ink_mix(
    const float* p0, const float* p1, const float* p2, const float* p3,
    const float* p4, const float* p5, const float* p6, const float* p7,
    const float* p8, const float* p9, const float* p10, const float* p11,
    const float* p12, const float* p13, const float* p14, const float* p15,
    int nb, const float* __restrict__ query, int nq, float* __restrict__ out, int E, float eps)
{
    const float* ps[MIX_MAX] = {p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15};
    const int row = blockIdx.x;
    const int qi = blockIdx.y;
    const float* q = query + (size_t)qi * E;
    __shared__ float red[2 * MIX_MAX][32];
    __shared__ float coef[MIX_MAX];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < nb; i++) {
        const float* x = ps[i] + (size_t)row * E;
        float ss = 0.f, dd = 0.f;
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            const float v = x[e];
            ss = fmaf(v, v, ss);
            dd = fmaf(v, q[e], dd);
        }
        ss = warp_sum(ss);
        dd = warp_sum(dd);
        if (lane == 0) { red[2 * i][warp] = ss; red[2 * i + 1][warp] = dd; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float score[MIX_MAX];
        float m = -3.402823466e38f;
        for (int i = 0; i < nb; i++) {
            float ss = 0.f, dd = 0.f;
            for (int w2 = 0; w2 < nw; w2++) { ss += red[2 * i][w2]; dd += red[2 * i + 1][w2]; }
            const float inv = rsqrtf(ss / E + eps);
            coef[i] = inv;
            score[i] = dd * inv * rsqrtf((float)E);
            m = fmaxf(m, score[i]);
        }
        float z = 0.f;
        for (int i = 0; i < nb; i++) { score[i] = expf(score[i] - m); z += score[i]; }
        for (int i = 0; i < nb; i++) coef[i] *= score[i] / z;
    }
    __syncthreads();
    float* o = out + ((size_t)row * nq + qi) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float acc = 0.f;
        for (int i = 0; i < nb; i++) acc = fmaf(coef[i], ps[i][(size_t)row * E + e], acc);
        o[e] = acc;
    }
}

__device__ __forceinline__ float bf16f(unsigned short b) { return __uint_as_float(((unsigned)b) << 16); }
// F8E4M3 (bias 7, no infinities) to f32, exact: normals 2^(e-7) * (1 + m/8), subnormals m * 2^-9
__device__ __forceinline__ float e4m3f(unsigned int b) {
    const unsigned int s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0) return __uint_as_float(s | __float_as_uint((float)m * 0.001953125f));
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}
// 4 consecutive K/V elements starting at element `e` of a bf16 (fp8 == 0) or F8E4M3 cache
__device__ __forceinline__ float4 kv4(const void* base, long long e, int fp8) {
    if (fp8) {
        const unsigned int w = *(const unsigned int*)((const unsigned char*)base + e);
        return make_float4(e4m3f(w & 0xFF), e4m3f((w >> 8) & 0xFF), e4m3f((w >> 16) & 0xFF), e4m3f(w >> 24));
    }
    const unsigned short* p = (const unsigned short*)base + e;
    return make_float4(bf16f(p[0]), bf16f(p[1]), bf16f(p[2]), bf16f(p[3]));
}

// flash-decoding style: block (4 warps) per (head, query, sequence); each warp walks every 4th key with an
// online softmax, lanes hold 4 of the 128 dims. logit = q.k * scale + table[dist]; one extra zero-logit sink.
// keys: element (h, j, d) at k + h * kh + j * kj + d (bf16); positions: key j sits at first_key + j.
extern "C" __global__ void ink_attn(
    const float* __restrict__ q, const unsigned short* __restrict__ k, const unsigned short* __restrict__ v,
    long long kh, long long kj, long long vh, long long vj,
    const float* __restrict__ table, float* __restrict__ out,
    int T, int H, int Hkv, int L, int ext, int start, int first_key, int swa, int n_swa, float scale)
{
    const int h = blockIdx.x, ti = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int hk = h / (H / Hkv);
    const int p = start + ti;
    const float* qr = q + ((size_t)ti * H + h) * 128;
    const float4 qv = *(const float4*)(qr + lane * 4);
    const float* tb = table + ((size_t)ti * H + h) * (ext + 1);
    float m = -3.402823466e38f, s = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const unsigned short* kb = k + hk * kh;
    const unsigned short* vb = v + hk * vh;
    for (int j = warp; j < L; j += 4) {
        const int kp = first_key + j;
        if (kp > p || (swa && p - kp >= n_swa)) continue;
        const unsigned short* kr = kb + j * kj + lane * 4;
        float dot = qv.x * bf16f(kr[0]) + qv.y * bf16f(kr[1]) + qv.z * bf16f(kr[2]) + qv.w * bf16f(kr[3]);
        dot = warp_sum(dot);
        const int dist = p - kp;
        const float logit = dot * scale + tb[dist < ext ? dist : ext];
        const float mn = fmaxf(m, logit);
        const float c = __expf(m - mn), e = __expf(logit - mn);
        const unsigned short* vr = vb + j * vj + lane * 4;
        s = s * c + e;
        a0 = a0 * c + e * bf16f(vr[0]);
        a1 = a1 * c + e * bf16f(vr[1]);
        a2 = a2 * c + e * bf16f(vr[2]);
        a3 = a3 * c + e * bf16f(vr[3]);
        m = mn;
    }
    __shared__ float sm[4], ss[4];
    __shared__ float sa[4][128];
    if (lane == 0) { sm[warp] = m; ss[warp] = s; }
    sa[warp][lane * 4] = a0; sa[warp][lane * 4 + 1] = a1; sa[warp][lane * 4 + 2] = a2; sa[warp][lane * 4 + 3] = a3;
    __syncthreads();
    float M = 0.f;
    for (int w = 0; w < 4; w++) M = fmaxf(M, sm[w]);
    float S = __expf(-M);
    for (int w = 0; w < 4; w++) S += ss[w] * __expf(sm[w] - M);
    const int d = threadIdx.x;
    float acc = 0.f;
    for (int w = 0; w < 4; w++) acc += sa[w][d] * __expf(sm[w] - M);
    out[((size_t)ti * H + h) * 128 + d] = acc / S;
}

// split-K flash decoding: block (4 warps) per (kv head, query, key split); the G query heads of the kv head share
// each K/V row. Writes per (split, head) the running max, sum and unnormalized 128-wide accumulator.
#define ATTN_G_MAX 8
extern "C" __global__ void ink_attn_split(
    const float* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
    long long kh, long long kj, long long vh, long long vj,
    const float* __restrict__ table, float* __restrict__ part,
    int T, int H, int Hkv, int L, int ext, int start, int first_key, int swa, int n_swa, float scale, int S, int fp8)
{
    const int hk = blockIdx.x, ti = blockIdx.y, sp = blockIdx.z;
    const int G = H / Hkv;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p = start + ti;
    const int chunk = (L + S - 1) / S;
    const int j0 = sp * chunk, j1 = min(L, j0 + chunk);
    float4 qv[ATTN_G_MAX];
    const float* tb[ATTN_G_MAX];
    float m[ATTN_G_MAX], s[ATTN_G_MAX], a[ATTN_G_MAX][4];
    for (int g = 0; g < G; g++) {
        const int h = hk * G + g;
        qv[g] = *(const float4*)(q + ((size_t)ti * H + h) * 128 + lane * 4);
        tb[g] = table + ((size_t)ti * H + h) * (ext + 1);
        m[g] = -3.402823466e38f; s[g] = 0.f;
        a[g][0] = a[g][1] = a[g][2] = a[g][3] = 0.f;
    }
    for (int j = j0 + warp; j < j1; j += 4) {
        const int kp = first_key + j;
        if (kp > p || (swa && p - kp >= n_swa)) continue;
        const float4 kf = kv4(k, hk * kh + (long long)j * kj + lane * 4, fp8);
        const float4 vf = kv4(v, hk * vh + (long long)j * vj + lane * 4, fp8);
        const float k0 = kf.x, k1 = kf.y, k2 = kf.z, k3 = kf.w;
        const float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
        const int dist = p - kp;
        const int idx = dist < ext ? dist : ext;
        for (int g = 0; g < G; g++) {
            float dot = qv[g].x * k0 + qv[g].y * k1 + qv[g].z * k2 + qv[g].w * k3;
            dot = warp_sum(dot);
            const float logit = dot * scale + tb[g][idx];
            const float mn = fmaxf(m[g], logit);
            const float c = __expf(m[g] - mn), e = __expf(logit - mn);
            s[g] = s[g] * c + e;
            a[g][0] = a[g][0] * c + e * v0;
            a[g][1] = a[g][1] * c + e * v1;
            a[g][2] = a[g][2] * c + e * v2;
            a[g][3] = a[g][3] * c + e * v3;
            m[g] = mn;
        }
    }
    __shared__ float sm[4][ATTN_G_MAX], ss[4][ATTN_G_MAX];
    __shared__ float sa[4][ATTN_G_MAX][128];
    for (int g = 0; g < G; g++) {
        if (lane == 0) { sm[warp][g] = m[g]; ss[warp][g] = s[g]; }
        sa[warp][g][lane * 4] = a[g][0]; sa[warp][g][lane * 4 + 1] = a[g][1];
        sa[warp][g][lane * 4 + 2] = a[g][2]; sa[warp][g][lane * 4 + 3] = a[g][3];
    }
    __syncthreads();
    const int d = threadIdx.x;
    for (int g = 0; g < G; g++) {
        float M = -3.402823466e38f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, sm[w][g]);
        float S2 = 0.f, acc = 0.f;
        for (int w = 0; w < 4; w++) {
            const float c = sm[w][g] > -3.0e38f ? __expf(sm[w][g] - M) : 0.f;
            S2 += ss[w][g] * c;
            acc += sa[w][g][d] * c;
        }
        const int h = hk * G + g;
        float* pr = part + (((size_t)ti * H + h) * S + sp) * 130;
        if (d == 0) { pr[0] = M; pr[1] = S2; }
        pr[2 + d] = acc;
    }
}

// combine the splits of one (head, query) with the zero-logit sink
extern "C" __global__ void ink_attn_combine(const float* __restrict__ part, float* __restrict__ out, int H, int S)
{
    const int h = blockIdx.x, ti = blockIdx.y, d = threadIdx.x;
    const float* pr = part + ((size_t)ti * H + h) * S * 130;
    float M = 0.f;
    for (int i = 0; i < S; i++) M = fmaxf(M, pr[i * 130]);
    float den = __expf(-M), acc = 0.f;
    for (int i = 0; i < S; i++) {
        const float mi = pr[i * 130];
        if (mi < -3.0e38f) continue;
        const float c = __expf(mi - M);
        den += pr[i * 130 + 1] * c;
        acc += pr[i * 130 + 2 + d] * c;
    }
    out[((size_t)ti * H + h) * 128 + d] = acc / den;
}

// block per row of D: mode 0 clip (optional per-head scale, then L2 norm capped at thr, then optional per-token
// tau), mode 1 unweighted RMS norm
extern "C" __global__ void ink_rows(
    const float* __restrict__ x, const float* __restrict__ scale, int H, int D, float thr,
    const float* __restrict__ tau, float* __restrict__ out, int mode, float eps)
{
    const size_t r = blockIdx.x;
    const int head = (int)(r % H);
    __shared__ float red[32];
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = x[r * D + d];
        if (scale) v *= scale[(size_t)head * D + d];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) { float s = 0.f; for (int i = 0; i < nw; i++) s += red[i]; red[0] = s; }
    __syncthreads();
    ss = red[0];
    float f;
    if (mode == 0) {
        f = fminf(fmaxf(thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
        if (tau) f *= tau[r / H];
    } else {
        f = rsqrtf(ss / D + eps);
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = x[r * D + d];
        if (scale) v *= scale[(size_t)head * D + d];
        out[r * D + d] = v * f;
    }
}
// SiTU of expert gate/up rows gu (rows, 2F), each row scaled by scale[ids[row]] first (scale may be null)
extern "C" __global__ void ink_situ(const float* __restrict__ gu, const unsigned* __restrict__ ids, const float* __restrict__ scale,
                                    float* __restrict__ out, int rows, int F, float beta, float lb)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * F) return;
    const int r = (int)(i / F), c = (int)(i % F);
    const float s = scale ? scale[ids[r]] : 1.f;
    const float g = gu[(long long)r * 2 * F + c] * s;
    float u = gu[(long long)r * 2 * F + F + c] * s;
    const float a = beta * tanhf(g / beta) * (1.f / (1.f + expf(-g)));
    if (lb > 0.f) u = lb * tanhf(u / lb);
    out[i] = a * u;
}

// out[t, e] = sum_j y[t, j, e] * w[t, j] * dscale[ids[t, j]] (dscale may be null)
extern "C" __global__ void ink_wsum(const float* __restrict__ y, const float* __restrict__ w, const unsigned* __restrict__ ids,
                                    const float* __restrict__ dscale, float* __restrict__ out, int T, int k, int E)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * E) return;
    const int t = (int)(i / E), e = (int)(i % E);
    float acc = 0.f;
    for (int j = 0; j < k; j++) {
        float ww = w[t * k + j];
        if (dscale) ww *= dscale[ids[t * k + j]];
        acc += y[((long long)t * k + j) * E + e] * ww;
    }
    out[i] = acc;
}

__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; i++) s += red[i];
    return s;
}

// loop controller, step 1: gate[r, j] = down[j] . [rms(cur[r]), rms(msg[r])]; block per (8 gate rows, row r)
extern "C" __global__ void ink_ctrl_gate(const float* __restrict__ cur, const float* __restrict__ msg, const float* __restrict__ down,
                                         float* __restrict__ gate, int E, int rank, float eps)
{
    __shared__ float red[32];
    const int r = blockIdx.y;
    const float* c = cur + (long long)r * E;
    const float* m = msg + (long long)r * E;
    float sc = 0.f, sm = 0.f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) { sc = fmaf(c[e], c[e], sc); sm = fmaf(m[e], m[e], sm); }
    const float ic = rsqrtf(block_sum(sc, red) / E + eps);
    const float im = rsqrtf(block_sum(sm, red) / E + eps);
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= rank) return;
    const float* d = down + (long long)j * 2 * E;
    float acc = 0.f;
    for (int e = lane; e < E; e += 32) acc += d[e] * (c[e] * ic) + d[E + e] * (m[e] * im);
    acc = warp_sum(acc);
    if (lane == 0) gate[(long long)r * rank + j] = acc;
}

// loop controller, step 2: out = cur - tanh(forget[e] . g) * cur + tanh(gain[e] . g) * msg; warp per output
extern "C" __global__ void ink_ctrl_out(const float* __restrict__ cur, const float* __restrict__ msg, const float* __restrict__ gate,
                                        const float* __restrict__ gain, const float* __restrict__ forget, float* __restrict__ out,
                                        int E, int rank)
{
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (e >= E) return;
    const float* g = gate + (long long)r * rank;
    float a = 0.f, f = 0.f;
    for (int j = lane; j < rank; j += 32) { a += gain[(long long)e * rank + j] * g[j]; f += forget[(long long)e * rank + j] * g[j]; }
    a = tanhf(warp_sum(a));
    f = tanhf(warp_sum(f));
    if (lane == 0) {
        const long long o = (long long)r * E + e;
        out[o] = (cur[o] - f * cur[o]) + a * msg[o];
    }
}
