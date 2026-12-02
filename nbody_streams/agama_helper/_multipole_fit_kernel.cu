/*
 * _multipole_fit_kernel.cu
 * ~~~~~~~~~~~~~~~~~~~~~~~~
 * Particle sums for the GPU Multipole fit (see _fit_multipole.py).
 *
 * Agama's Multipole-from-particles fit touches the particles only through
 * weighted sums of B-spline basis functions of x = ln(r):
 *
 *     V_k    = sum_i w_i   B_k(x_i)                (log-density likelihood)
 *     W_k    = sum_i w_i^2 B_k(x_i)                (cross-validation)
 *     BTB_kl = sum_i w_i^2 B_k(x_i) B_l(x_i)       (cross-validation)
 *     C_kl   = sum_i w_i   B_k(x_i) B_l(x_i)       (normal equations, l > 0)
 *     Z_kh   = sum_i w_i   B_k(x_i) Y_h(theta_i, phi_i)
 *
 * with w = particle mass, B_k the natural-cubic basis of math_spline.cpp (as
 * many functions as grid nodes, linearly continued beyond the grid), and Y_h
 * the real spherical harmonics in Agama's normalisation.
 *
 * Only four basis functions are non-zero at any x, and which four depends on
 * the grid segment alone.  The particles are therefore ordered by segment and
 * every sum is taken per segment over the four local functions; the host
 * scatters the per-segment sums into V, W, BTB, C and Z.  That keeps the
 * accumulators of a GPU thread in registers or in a few hundred bytes of
 * thread-local memory instead of a table addressed at random.
 *
 * Segments ("keys"), for grid radii r_0 .. r_{nb-1}:
 *     0            r <  r_0                 linear continuation below the grid
 *     1 .. nb-1    r_{k-1} <= r < r_k       (r == r_{nb-1} belongs to nb-1)
 *     nb           r >  r_{nb-1}            linear continuation above the grid
 *     nb+1         particle without mass (ignored)
 *     nb+2         negative or non-finite mass
 *     nb+3         massive particle at r = 0
 *     nb+4         massive particle with a non-finite position
 * The basis is twice continuously differentiable, so a particle within
 * rounding of a node may go to either side: the two cubics differ there by
 * the cube of the distance to the node.  Keys are therefore found from r^2,
 * without a square root or a logarithm.
 *
 * Kernels, run in this order:
 *     mfit_radii2      (automatic grid only) r^2 of the massive particles
 *     mfit_keys        one thread per particle: its key
 *     mfit_pack        one thread per rank in the key-sorted order: what
 *                      the sums need of the particle, written contiguously,
 *                      and the first rank of every key
 *     mfit_accumulate  one thread per (kind, chunk): the sums of one kind over
 *                      a run of particles that share a segment
 *     mfit_reduce      totals of the per-chunk sums
 * No atomics anywhere: results do not depend on thread scheduling.
 *
 * Precision.  Everything is double precision unless the file is compiled with
 * -DMFIT_SINGLE.  Then the angular factors Y_h and the basis functions that
 * multiply them (the Z sums, i.e. the l > 0 terms) are evaluated in single
 * precision and summed in single precision over MFIT_BLOCK particles at a
 * time; block totals are added up in double.  V, W, BTB and C (the l = 0
 * term and the normal equations) stay in double, and so does everything that
 * is done once per particle (radius, logarithm, position within the segment).
 * Consumer GPUs execute double-precision arithmetic tens of times slower than
 * single, and with the bookkeeping gone that arithmetic is what this file
 * spends its time on.
 *
 * Compiled WITHOUT --use_fast_math (comparisons with infinities and NaN are
 * relied upon), with -DMFIT_LCAP=<n> >= lmax.
 */

#include <math.h>

#ifndef MFIT_LCAP
#define MFIT_LCAP 8
#endif

#ifdef MFIT_SINGLE
typedef float real;
#define MFIT_BLOCK 64       /* particles summed in single precision at a time */
#else
typedef double real;
#endif

#define MFIT_RADIAL 32      /* doubles of radial sums at the start of an output row */

/* a particle as the radial sums read it */
struct mfit_radial {
    double w;               // mass
    double lx;              // ln(r)
};

/* a particle as the harmonic sums read it: 48 bytes, or 24 with MFIT_SINGLE */
struct mfit_angular {
    real w;                 // mass in units of `wunit`
    real u;                 // position within the segment, (ln(r) - x0) * scale
    real ct, st;            // cos(theta), sin(theta)
    real cp, sp;            // cos(phi), sin(phi)
};

// ---------------------------------------------------------------------------
// squared radii of the massive particles (for the automatic grid)
// ---------------------------------------------------------------------------

/* R^2 + z^2 with R = sqrt(x^2 + y^2): its square root is the r of Agama's
   chooseGridRadii to the last bit.  +inf marks the massless particles; a NaN
   sorts last as well, and is reported through its key. */
extern "C" __global__ void mfit_radii2(
    const double* __restrict__ xyz, const double* __restrict__ mass,
    const long long N, double* __restrict__ r2_out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    const double R = sqrt(x * x + y * y);
    r2_out[i] = mass[i] != 0.0 ? R * R + z * z : INFINITY;
}

// ---------------------------------------------------------------------------
// keys
// ---------------------------------------------------------------------------

/* r2n[k] = r_k^2 */
extern "C" __global__ void mfit_keys(
    const double* __restrict__ xyz, const double* __restrict__ mass, const long long N,
    const double* __restrict__ r2n, const int nb, unsigned short* __restrict__ key)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double w = mass[i];
    if (w == 0.0)                 { key[i] = (unsigned short)(nb + 1); return; }
    if (!(w > 0.0) || isinf(w))   { key[i] = (unsigned short)(nb + 2); return; }
    const double x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    const double r2 = x * x + y * y + z * z;
    if (r2 == 0.0)                { key[i] = (unsigned short)(nb + 3); return; }
    if (!(r2 > 0.0) || isinf(r2)) { key[i] = (unsigned short)(nb + 4); return; }
    int k;
    if (!(r2 >= r2n[0]))          k = 0;
    else if (r2 > r2n[nb - 1])    k = nb;
    else if (r2 == r2n[nb - 1])   k = nb - 1;
    else {
        int lo = 0, hi = nb - 1;
        while (hi > lo + 1) {
            const int mid = (lo + hi) / 2;
            if (r2n[mid] > r2) hi = mid; else lo = mid;
        }
        k = lo + 1;
    }
    key[i] = (unsigned short)k;
}

// ---------------------------------------------------------------------------
// particles in key order
// ---------------------------------------------------------------------------

/* first[k] receives the first rank whose key is k (exactly one thread writes
   it); keys that do not occur keep whatever the host put there.

   Masses are stored for the harmonic sums in units of the mass of the particle
   of rank 0, which wunit[0] receives, so that single precision cannot overflow
   whatever the unit of mass; in double precision the unit is 1.  `angular` may
   be null when no harmonics are fitted. */
extern "C" __global__ void mfit_pack(
    const double* __restrict__ xyz, const double* __restrict__ mass,
    const unsigned short* __restrict__ key, const long long* __restrict__ perm,
    const long long N, const int nb,
    const double* __restrict__ seg_x0, const double* __restrict__ seg_scale,
    mfit_radial* __restrict__ radial, mfit_angular* __restrict__ angular, const int with_angular,
    long long* __restrict__ first, double* __restrict__ wunit)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long p = perm[i];
    const int k = key[p];
    if (i == 0 || key[perm[i - 1]] != k) first[k] = i;
#ifdef MFIT_SINGLE
    const double unit = mass[perm[0]];
#else
    const double unit = 1.0;
#endif
    if (i == 0) wunit[0] = unit;
    if (k > nb) return;
    const double x = xyz[3 * p], y = xyz[3 * p + 1], z = xyz[3 * p + 2];
    const double R = sqrt(x * x + y * y);
    const double r = sqrt(R * R + z * z);
    const double w = mass[p], lx = log(r);
    radial[i].w  = w;
    radial[i].lx = lx;
    if (!with_angular) return;
    const double rinv = 1.0 / r;
    const double Rinv = R > 0.0 ? 1.0 / R : 0.0;
    mfit_angular q;
#ifdef MFIT_SINGLE
    q.w  = (real)(w / unit);
#else
    q.w  = w;
#endif
    q.u  = (real)((lx - seg_x0[k]) * seg_scale[k]);
    q.ct = (real)(z * rinv);
    q.st = (real)(R * rinv);
    q.cp = (real)(R > 0.0 ? x * Rinv : 1.0);
    q.sp = (real)(y * Rinv);
    angular[i] = q;
}

// ---------------------------------------------------------------------------
// the sums
// ---------------------------------------------------------------------------

/*
 * Thread t handles chunk (t % n_chunks) for kind (t / n_chunks):
 *   kind 0       the radial sums
 *   kind j >= 1  the harmonics of order m = kind_m[j-1], cos and sin
 *
 * Chunks are runs of at most `chunk` packed particles within one segment:
 * segment s owns chunks seg_chunk0[s] .. seg_chunk0[s+1]-1 and the packed
 * particles first[s] .. first[s+1]-1.  On that segment the four local basis
 * functions are the cubics
 *     B_b(x) = sum_p seg_poly[s][b][p] u^p,   u = (x - seg_x0[s]) * seg_scale[s].
 *
 * Output row of a chunk (doubles):
 *     [0] sum w     [1] sum w x     [2] sum w x^2     [3] min w
 *     [4..7]    sum w   B_a
 *     [8..11]   sum w^2 B_a
 *     [12..21]  sum w^2 B_a B_b   for a <= b, in the order (0,0) (0,1) ... (3,3)
 *     [22..31]  sum w   B_a B_b   same order
 *     [32 + a * nh + h]   sum w B_a Y_h
 *
 * Harmonic tables, indexed [m * (lmax + 1) + l] for m <= l <= lmax:
 *   colc / cols   column h of the cos / sin harmonic (l, +-m), or -1 if not fitted
 *   rec_a, rec_b  recurrence  Q_l^m = a (cos(theta) Q_{l-1}^m - b Q_{l-2}^m)
 * pref[m]:        Q_m^m = pref[m] sin(theta)^m
 * where Q_l^m = 2 sqrt(pi) (m ? sqrt(2) : 1) * (normalised associated Legendre
 * function), i.e. the factor that multiplies cos(m phi) / sin(m phi) in
 * computeSphericalHarmonicsFromParticles().
 */
extern "C" __global__ void mfit_accumulate(
    const mfit_radial* __restrict__ radial, const mfit_angular* __restrict__ angular,
    const double wunit,
    const long long* __restrict__ first, const long long* __restrict__ seg_chunk0,
    const int n_seg, const long long chunk, const long long n_chunks,
    const double* __restrict__ seg_x0, const double* __restrict__ seg_scale,
    const double* __restrict__ seg_poly,
    const int* __restrict__ kind_m, const int n_kinds,
    const int lmax, const int nh,
    const int* __restrict__ colc, const int* __restrict__ cols,
    const double* __restrict__ rec_a, const double* __restrict__ rec_b,
    const double* __restrict__ pref,
    double* __restrict__ out, const int width)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int kind = (int)(t / n_chunks);
    if (kind >= n_kinds) return;
    const long long c = t - (long long)kind * n_chunks;

    // the segment of this chunk: the last one whose first chunk is <= c
    int seg = 0;
    for (int hi = n_seg; hi > seg + 1; ) {
        const int mid = (seg + hi) / 2;
        if (seg_chunk0[mid] <= c) seg = mid; else hi = mid;
    }
    const long long p0 = first[seg] + (c - seg_chunk0[seg]) * chunk;
    const long long p1 = p0 + chunk < first[seg + 1] ? p0 + chunk : first[seg + 1];
    const double* poly_d = seg_poly + 16 * seg;
    double* row = out + c * (long long)width;

    if (kind == 0) {
        const mfit_radial* P    = radial + p0;
        const mfit_radial* Pend = radial + p1;
        const double x0 = seg_x0[seg], scale = seg_scale[seg];
        double poly[16];
        for (int j = 0; j < 16; j++) poly[j] = poly_d[j];
        double sw = 0.0, swx = 0.0, swx2 = 0.0, wmin = INFINITY;
        double V[4] = {0.0, 0.0, 0.0, 0.0}, W[4] = {0.0, 0.0, 0.0, 0.0};
        double BB[10], CC[10];
        for (int q = 0; q < 10; q++) { BB[q] = 0.0; CC[q] = 0.0; }
        for (; P < Pend; P++) {
            const double w = P->w, lx = P->lx;
            const double u = (lx - x0) * scale;
            double B[4];
            for (int b = 0; b < 4; b++)
                B[b] = ((poly[4 * b + 3] * u + poly[4 * b + 2]) * u + poly[4 * b + 1]) * u
                     + poly[4 * b];
            const double w2 = w * w;
            sw   += w;
            swx  += w * lx;
            swx2 += w * lx * lx;
            wmin  = w < wmin ? w : wmin;
            int q = 0;
            for (int a = 0; a < 4; a++) {
                V[a] += w * B[a];
                W[a] += w2 * B[a];
                for (int b = a; b < 4; b++, q++) {
                    const double bb = B[a] * B[b];
                    BB[q] += w2 * bb;
                    CC[q] += w * bb;
                }
            }
        }
        row[0] = sw; row[1] = swx; row[2] = swx2; row[3] = wmin;
        for (int a = 0; a < 4; a++) { row[4 + a] = V[a]; row[8 + a] = W[a]; }
        for (int q = 0; q < 10; q++) { row[12 + q] = BB[q]; row[22 + q] = CC[q]; }
        return;
    }

    // ---- harmonics of one order m, in `real` arithmetic ----
    const int m = kind_m[kind - 1];
    const int nl = lmax - m + 1;
    const int base = m * (lmax + 1) + m;        // table index of (l = m, m)
    real poly[16];
    for (int j = 0; j < 16; j++) poly[j] = (real)poly_d[j];
    real ra[MFIT_LCAP + 1], rb[MFIT_LCAP + 1];
    bool has_c[MFIT_LCAP + 1], has_s[MFIT_LCAP + 1];
    real acc[8 * (MFIT_LCAP + 1)];              // [l - m][cos, sin][a]
    for (int j = 0; j < nl; j++) {
        ra[j] = (real)rec_a[base + j];
        rb[j] = (real)rec_b[base + j];
        has_c[j] = colc[base + j] >= 0;
        has_s[j] = cols[base + j] >= 0;
    }
    for (int j = 0; j < 8 * nl; j++) acc[j] = 0;
    const real qpref = (real)pref[m];
#ifdef MFIT_SINGLE
    double tot[8 * (MFIT_LCAP + 1)];            // totals of the finished blocks
    for (int j = 0; j < 8 * nl; j++) tot[j] = 0.0;
    int in_block = 0;
#endif

    const mfit_angular* P    = angular + p0;
    const mfit_angular* Pend = angular + p1;
    for (; P < Pend; P++) {
        const real w = P->w, u = P->u, ct = P->ct, st = P->st, cphi = P->cp, sphi = P->sp;
        real wB[4];
        for (int b = 0; b < 4; b++)
            wB[b] = w * (((poly[4 * b + 3] * u + poly[4 * b + 2]) * u + poly[4 * b + 1]) * u
                         + poly[4 * b]);
        real qmm = qpref, cm = 1, sm = 0;
        for (int k = 0; k < m; k++) {
            qmm *= st;
            const real c2 = cm * cphi - sm * sphi;
            sm = sm * cphi + cm * sphi;
            cm = c2;
        }
        real p1 = 0, p2 = 0;
        for (int j = 0; j < nl; j++) {
            const real p = j == 0 ? qmm : ra[j] * (ct * p1 - rb[j] * p2);
            p2 = p1;
            p1 = p;
            real* a = acc + 8 * j;
            if (has_c[j]) {
                const real v = p * cm;
                a[0] += wB[0] * v; a[1] += wB[1] * v; a[2] += wB[2] * v; a[3] += wB[3] * v;
            }
            if (has_s[j]) {
                const real v = p * sm;
                a[4] += wB[0] * v; a[5] += wB[1] * v; a[6] += wB[2] * v; a[7] += wB[3] * v;
            }
        }
#ifdef MFIT_SINGLE
        if (++in_block == MFIT_BLOCK) {
            for (int j = 0; j < 8 * nl; j++) { tot[j] += (double)acc[j]; acc[j] = 0; }
            in_block = 0;
        }
#endif
    }
    for (int j = 0; j < nl; j++) {
        const int hc = colc[base + j], hs = cols[base + j];
#ifdef MFIT_SINGLE
        double a[8];
        for (int b = 0; b < 8; b++) a[b] = (tot[8 * j + b] + (double)acc[8 * j + b]) * wunit;
#else
        const double* a = acc + 8 * j;          // wunit is 1
#endif
        if (hc >= 0)
            for (int b = 0; b < 4; b++) row[MFIT_RADIAL + b * nh + hc] = a[b];
        if (hs >= 0)
            for (int b = 0; b < 4; b++) row[MFIT_RADIAL + b * nh + hs] = a[4 + b];
    }
}

// ---------------------------------------------------------------------------
// totals of the per-chunk sums
// ---------------------------------------------------------------------------

/* One thread per (segment, part, column): the chunks of a segment are split
   into `parts` runs, and the thread adds up one run in chunk order (takes the
   minimum, for column 3).  The host adds the parts. */
extern "C" __global__ void mfit_reduce(
    const double* __restrict__ out, const long long* __restrict__ seg_chunk0,
    const int n_seg, const int parts, const int width, double* __restrict__ total)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n_seg * parts * width) return;
    const int col  = (int)(t % width);
    const int part = (int)((t / width) % parts);
    const int seg  = (int)(t / ((long long)width * parts));
    const long long c0 = seg_chunk0[seg], len = seg_chunk0[seg + 1] - c0;
    const double* v    = out + (c0 + len * part / parts) * width + col;
    const double* vend = out + (c0 + len * (part + 1) / parts) * width + col;
    double acc = col == 3 ? INFINITY : 0.0;
    if (col == 3) { for (; v < vend; v += width) acc = *v < acc ? *v : acc; }
    else          { for (; v < vend; v += width) acc += *v; }
    total[t] = acc;
}
