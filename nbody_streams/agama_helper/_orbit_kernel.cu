// ===========================================================================
//  _orbit_kernel.cu  ---  orbit integration in a PotentialGPU, one GPU thread
//  per orbit.
//
//  This file is not compiled on its own.  _orbit.py builds one module from
//      _multipole_potential_kernel.cu   (multipole_eval_device)
//      _cylspl_potential_kernel.cu      (cylspl_eval_pf)
//      device functions generated from the analytic kernels' source
//      this file
//  so the integrator evaluates exactly the code behind PotentialGPU.force().
//
//  Layout
//  ------
//  1. Potential tree.  A PotentialGPU (any nesting of Composite, Evolving and
//     the Shifted/Scaled/Tilted/Rotating modifiers around leaf models) is
//     flattened by _orbit.py into plain arrays.  orb_pot_eval() walks them.
//     Nothing here depends on a particular potential, so the module is
//     compiled once and reused for every potential.
//  2. Steppers.  Ports of Agama's OdeStepperDOP853 and OdeStepperDPRKN8
//     (math_ode.cpp): same tableaux, error norms, step-size controllers,
//     initial step and dense output, including the accuracy factor
//     min(1, |E| / max(|Phi|, K)) from orbit.cpp.  (The steps themselves are
//     not Agama's to the last digit: Agama integrates in its internal units,
//     here the units are those of the potential, and the step sizes that
//     follow from the same rules differ in their last digits from the start.)
//     One addition: the tolerance of the error norm stops at the rounding
//     noise of forces computed in single precision (see ORB_DPRKN8_NV).
//       DOP853: Hairer, Norsett & Wanner (1993), with Agama's 7th-order
//               dense output.
//       DPRKN8: Dormand, El-Mikkawy & Prince (1987), RKN8(6)9FM.
//  3. Driver.  Per-orbit start time and duration, rotating frame (Omega),
//     regularly sampled output, and steps that end exactly on the times
//     where the force is not smooth in time: the snapshot times of an
//     Evolving potential that interpolates linearly (a kink), or the times
//     half-way between snapshots of one that takes the nearest (a jump).
// ===========================================================================

typedef unsigned long long orb_u64;

// ---------------------------------------------------------------------------
//  1. Potential tree
// ---------------------------------------------------------------------------

// Node record: ORB_NI ints.
//   [0] type   [1] flags   [2] first child   [3] number of children
//   [4] offset in D        [5] offset in P   [6] offset in I
//   [7] time-spline id, or -1
#define ORB_NI 8

#define ORB_COMPOSITE  0
#define ORB_EVOLVING   1
#define ORB_SHIFT      2
#define ORB_SCALE      3
#define ORB_ROT        4
#define ORB_MULTIPOLE 10
#define ORB_CYLSPLINE 11
#define ORB_UNIFORM   12
#define ORB_SPHEROID  13
#define ORB_ANALYTIC  20        // + index of the analytic model

#define ORB_F32     1           // leaf: single-precision arithmetic
#define ORB_LINEAR  2           // Evolving: linear in time (else nearest)

// Nested Composite/Evolving levels (modifiers do not use a level).
#define ORB_MAXDEPTH 6

// Rounding noise of a force computed in single precision, per component, as
// a fraction of its magnitude: FLT_EPSILON.  Measured against the same leaf
// in double (rms over positions): 0.4 - 1.4e-7 for the analytic models,
// 0.2e-7 for Spheroid, 0.7 - 2e-7 of the l > 0 (m != 0) part of the force
// for Multipole (CylSpline), whose l = 0 (m = 0) term is double.
#define ORB_NOISE_F32 1.2e-7

struct OrbDesc {
    const int*     N;           // nodes
    const double*  D;           // double pool
    const int*     I;           // int pool
    const orb_u64* P;           // device pointers
    const int*     S;           // time splines: [knots in D, n, K, values in D]
    int root;
    // Nearest-snapshot Evolving nodes jump from one snapshot to the next at a
    // time half-way between them.  The integrator ends its steps on those
    // times, and then every stage of a step, the ones at its two ends
    // included, must see the snapshot of the stretch the step lies in: with
    // sel != 0 such nodes choose their snapshot by tsel (a time inside the
    // step) instead of the time of the evaluation.
    int sel;
    double tsel;
};

// i in [0, n-2] with T[i] <= t < T[i+1], clamped at both ends
__device__ __forceinline__ int orb_tfind(double t, const double* T, int n)
{
    int lo = 0, hi = n - 2;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (T[mid] <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// i with T[i] <= t < T[i+1] for T[0] <= t < T[n-1].  T[-1] holds 1/spacing
// when the knots are evenly spaced (0 otherwise): then the interval is
// computed and only checked against the knots, instead of bisected.  A
// centre track can have 1e5 knots, and bisecting it costs more than the
// potential it positions.
__device__ __forceinline__ int orb_knot(double t, const double* T, int n)
{
    const double ih = T[-1];
    if (ih > 0.0) {
        int i = (int)((t - T[0]) * ih);
        if (i > n - 2) i = n - 2;
        if (i < 0) i = 0;
        while (i > 0 && T[i] > t) --i;
        while (i < n - 2 && T[i+1] <= t) ++i;
        return i;
    }
    return orb_tfind(t, T, n);
}

// The knot interval found last, during one evaluation of the tree (one time).
// Splines built on the same times share their knots in D, so e.g. the centre
// and the mass/radius tables of a set of subhalos search the times once, not
// once per table.
struct OrbKnot { int knots, i; };

// _AgamaTimeSpline.__call__: cubic Hermite between knots, linear outside.
// D holds the knots as 1/spacing (or 0), t[n], and the values as f[n*K],
// df/dt[n*K].
__device__ void orb_spline(const OrbDesc& C, OrbKnot& kc, int sid, double t, double* out)
{
    const int* s = C.S + 4*sid;
    const double* T = C.D + s[0];
    const int n = s[1], K = s[2];
    const double* f = C.D + s[3];
    const double* d = f + (size_t)n * K;
    if (n == 1) { for (int k = 0; k < K; ++k) out[k] = f[k]; return; }
    if (t < T[0]) {
        const double dt = t - T[0];
        for (int k = 0; k < K; ++k) out[k] = f[k] + d[k] * dt;
        return;
    }
    if (t >= T[n-1]) {
        const double dt = t - T[n-1];
        const double* fn = f + (size_t)(n-1) * K;
        const double* dn = d + (size_t)(n-1) * K;
        for (int k = 0; k < K; ++k) out[k] = fn[k] + dn[k] * dt;
        return;
    }
    int i;
    if (kc.knots == s[0]) i = kc.i;
    else { i = orb_knot(t, T, n); kc.knots = s[0]; kc.i = i; }
    const double ta = T[i], h = T[i+1] - ta, u = (t - ta) / h;
    const double u2 = u*u, u3 = u2*u;
    const double c0 = 2*u3 - 3*u2 + 1, m0 = (u3 - 2*u2 + u) * h;
    const double c1 = -2*u3 + 3*u2,    m1 = (u3 - u2) * h;
    const double* fa = f + (size_t)i * K;
    const double* da = d + (size_t)i * K;
    for (int k = 0; k < K; ++k)
        out[k] = c0*fa[k] + m0*da[k] + c1*fa[K+k] + m1*da[K+k];
}

// Analytic models and the Spheroid density profile: generated by _orbit.py
// from the source of their ElementwiseKernels.
//@ANALYTIC@

// --- Spheroid (see _spheroid.py; sph_rho comes from its source) -------------
// D: inv_a, a, alpha, beta, gamma, cut, xi, mass_int, p0, q0, n0, lu0, h, G
// I: ig, ibg, nq, nt, by_mass, spline id of p, of q, of the normalisation
// P: s2[nq], wn[nq] (double), tl[nt], ts[nt] (T)
template <typename T>
__device__ void orb_spheroid(const OrbDesc& C, OrbKnot& kc, const double* D, const int* I,
                             const orb_u64* P, double t, const double* x,
                             bool want_phi, double* phi, double* F)
{
    double p = D[8], q = D[9], nrm = D[10];
    if (I[5] >= 0) orb_spline(C, kc, I[5], t, &p);
    if (I[6] >= 0) orb_spline(C, kc, I[6], t, &q);
    if (I[7] >= 0) orb_spline(C, kc, I[7], t, &nrm);
    const double a = D[1];
    const double rho0 = I[4] ? nrm / (12.566370614359172 * a*a*a * p * q * D[7]) : nrm;
    const double amp = 12.566370614359172 * D[13] * rho0 * p * q;
    const double* s2n = (const double*)P[0];
    const double* wn  = (const double*)P[1];
    const int ig = I[0], ibg = I[1], nq = I[2];
    const T alpha = (T)D[2], beta = (T)D[3], gamma = (T)D[4], cut = (T)D[5], xi = (T)D[6];
    const T X = (T)(x[0] * D[0]), Y = (T)(x[1] * D[0]), Z = (T)(x[2] * D[0]);
    const T X2 = X*X, Y2 = Y*Y, Z2 = Z*Z;
    const double pm = p*p - 1.0, qm = q*q - 1.0;
    T J0 = T(0), J1 = T(0), J2 = T(0), dln;
    for (int k = 0; k < nq; ++k) {
        const double s2d = s2n[k];
        const double iDyd = 1.0 / (1.0 + pm * s2d), iDzd = 1.0 / (1.0 + qm * s2d);
        const T s2 = (T)s2d, iDy = (T)iDyd, iDz = (T)iDzd;
        const T W = (T)(wn[k] * sqrt(iDyd * iDzd));
        const T f = W * s2 * sph_rho(s2 * (X2 + Y2*iDy + Z2*iDz), ig, ibg,
                                     alpha, beta, gamma, cut, xi, &dln);
        J0 += f;  J1 += f * iDy;  J2 += f * iDz;
    }
    const T af = (T)(-amp * a);
    F[0] = (double)(af * X * J0);
    F[1] = (double)(af * Y * J1);
    F[2] = (double)(af * Z * J2);
    if (!want_phi) return;

    const T* tl = (const T*)P[2];
    const T* ts = (const T*)P[3];
    const int nt = I[3];
    const T lu0 = (T)D[11], h = (T)D[12];
    T acc = T(0);
    for (int k = 0; k < nq; ++k) {
        const double s2d = s2n[k];
        const double iDyd = 1.0 / (1.0 + pm * s2d), iDzd = 1.0 / (1.0 + qm * s2d);
        const T s2 = (T)s2d;
        const T u2 = s2 * (X2 + Y2*(T)iDyd + Z2*(T)iDzd);
        const T lu = T(0.5) * log(u2 < tiny_<T>() ? tiny_<T>() : u2);
        const T fr = (lu - lu0) / h;
        T lp;
        if (fr <= T(0)) {
            lp = tl[0] + ts[0] * (lu - lu0);
        } else if (fr >= T(nt - 1)) {
            lp = tl[nt-1] + ts[nt-1] * (lu - lu0 - h * T(nt - 1));
        } else {
            const int j = (int)fr;
            const T u = fr - T(j), u2_ = u*u, u3 = u2_*u;
            lp = (T(2)*u3 - T(3)*u2_ + T(1)) * tl[j]   + (u3 - T(2)*u2_ + u) * h * ts[j]
               + (T(3)*u2_ - T(2)*u3)        * tl[j+1] + (u3 - u2_)          * h * ts[j+1];
        }
        acc += (T)(wn[k] * sqrt(iDyd * iDzd)) * exp(lp);
    }
    *phi = (double)(-(T)(0.5 * amp * a * a) * acc);
}

// Potential and force -grad(Phi) of one leaf at position x and time t.
__device__ __noinline__ void orb_leaf(const OrbDesc& C, OrbKnot& kc, const int* nd, double t,
                                      const double* x, bool want_phi,
                                      double* phi, double* F)
{
    const int type = nd[0];
    const bool f32 = (nd[1] & ORB_F32) != 0;
    const double*  D = C.D + nd[4];
    const orb_u64* P = C.P + nd[5];
    const int*     I = C.I + nd[6];

    if (type == ORB_MULTIPOLE) {
        // D: logr_min, dlogr, inv_dlogr, invPhi0
        // I: n_intervals, n_lm, lmax, log_scaling
        // P: poly, polyF, lm_l, lm_m, asym (power laws beyond the grid)
        if (f32)
            multipole_eval_device<true, float>(0, x, (const double*)P[0], (const float*)P[1],
                D[0], D[1], D[2], I[0], I[1], I[2], (const int*)P[2], (const int*)P[3],
                I[3], D[3], (const double*)P[4], phi, F, 1);
        else
            multipole_eval_device<true, double>(0, x, (const double*)P[0], (const double*)P[0],
                D[0], D[1], D[2], I[0], I[1], I[2], (const int*)P[2], (const int*)P[3],
                I[3], D[3], (const double*)P[4], phi, F, 1);
    } else if (type == ORB_CYLSPLINE) {
        // D: Rscale, r0_outer
        // I: nR, nz, n_harm, mmax, log_scaling, lmax_outer, mmax_outer
        // P: lR_grid, lz_grid, node_arr, node_arrF, m_arr, W_outer
        if (f32)
            cylspl_eval_pf<true, float>(0, x, D[0], (const double*)P[0], I[0],
                (const double*)P[1], I[1], (const double*)P[2], (const float*)P[3],
                I[2], (const int*)P[4], I[3], I[4], (const double*)P[5], D[1], I[5], I[6],
                phi, F);
        else
            cylspl_eval_pf<true, double>(0, x, D[0], (const double*)P[0], I[0],
                (const double*)P[1], I[1], (const double*)P[2], (const double*)P[2],
                I[2], (const int*)P[4], I[3], I[4], (const double*)P[5], D[1], I[5], I[6],
                phi, F);
    } else if (type == ORB_UNIFORM) {
        double a[3] = {D[0], D[1], D[2]};
        if (nd[7] >= 0) orb_spline(C, kc, nd[7], t, a);
        *phi = -(a[0]*x[0] + a[1]*x[1] + a[2]*x[2]);
        F[0] = a[0]; F[1] = a[1]; F[2] = a[2];
    } else if (type == ORB_SPHEROID) {
        if (f32) orb_spheroid<float >(C, kc, D, I, P, t, x, want_phi, phi, F);
        else     orb_spheroid<double>(C, kc, D, I, P, t, x, want_phi, phi, F);
    } else {
        orb_analytic(type - ORB_ANALYTIC, f32, x, D, want_phi, phi, F);
    }
}

// The part Fsp of the force F of a single-precision leaf (ORB_F32) at x that
// was computed in single precision: all of it for the analytic models and
// Spheroid; for an expansion, what is left without its l = 0 (m = 0) term,
// which is double (nothing beyond the grid, where all of it is double).
__device__ __noinline__ void orb_leaf_single(const OrbDesc& C, const int* nd, const double* x,
                                             const double* F, double* Fsp)
{
    const int type = nd[0];
    const double*  D = C.D + nd[4];
    const orb_u64* P = C.P + nd[5];
    const int*     I = C.I + nd[6];
    double p0, F0[3] = {0.0, 0.0, 0.0};         // the part computed in double

    if (type == ORB_MULTIPOLE) {
        // on the grid: the l = 0 term, as an expansion of that term alone
        double dlr;
        const double r = sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        if (I[1] > 1 && r >= 1.0e-300 && multipole_region(log(r), D[0], D[1], I[0], &dlr) == 0)
            multipole_eval_device<true, double>(0, x, (const double*)P[0], (const double*)P[0],
                D[0], D[1], D[2], I[0], 1, 0, (const int*)P[2], (const int*)P[3],
                I[3], D[3], (const double*)P[4], &p0, F0, 1);
        else { F0[0] = F[0]; F0[1] = F[1]; F0[2] = F[2]; }
    } else if (type == ORB_CYLSPLINE) {
        // the m = 0 harmonic alone (beyond the grid that evaluates the same
        // outer expansion as the leaf did)
        const int* m_arr = (const int*)P[4];
        int mm0 = 0;
        while (mm0 < I[2] && m_arr[mm0] != 0) ++mm0;
        if (I[2] == 1) {
            F0[0] = F[0]; F0[1] = F[1]; F0[2] = F[2];
        } else if (mm0 < I[2]) {
            const int m0 = 0;
            const double* node = (const double*)P[2] + (size_t)mm0 * I[0] * I[1] * 4;
            cylspl_eval_pf<true, double>(0, x, D[0], (const double*)P[0], I[0],
                (const double*)P[1], I[1], node, node, 1, &m0, 0, I[4],
                (const double*)P[5], D[1], I[5], I[6], &p0, F0);
        }
    }
    Fsp[0] = F[0] - F0[0]; Fsp[1] = F[1] - F0[1]; Fsp[2] = F[2] - F0[2];
}

struct OrbFrame {
    int cur, end;               // children still to visit: [cur, end)
    int first;                  // Evolving with two snapshots: the earlier one
    double alpha;               // ... and the weight of the later one
    double x[3];                // position the children are evaluated at
    double w;                   // Phi   += w * Phi_child
    double M[9];                // force += M * force_child
};

// Potential Phi and force -grad(Phi) of the whole tree at (x0, t).
//
// Every modifier is linear in what its child returns (Shifted moves the
// argument; Scaled multiplies Phi by a*s and the force by a*s^2; a rotation
// turns the force by R), so instead of returning values up the tree, the
// walk carries the accumulated weight w and matrix M down to the leaves and
// adds each leaf straight into the totals.
//
// noise_out, if given, receives the rounding noise of the force, per
// component: ORB_NOISE_F32 times the parts of the force that the leaves
// computed in single precision (orb_leaf_single), added in quadrature.
// 0 if all are double.
__device__ __noinline__ void orb_pot_eval(const OrbDesc& C, double t, const double* x0,
                                          bool want_phi, double* phi_out, double* F_out,
                                          double* noise_out)
{
    OrbFrame st[ORB_MAXDEPTH];
    OrbKnot kc = {-1, 0};
    int sp = 0;
    double phi = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0, noise2 = 0.0;
    int node = C.root;
    double x[3] = {x0[0], x0[1], x0[2]};
    double w = 1.0;
    double M[9] = {1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0};

    for (;;) {
        // go down through modifiers to a branching node or a leaf
        for (;;) {
            const int* nd = C.N + ORB_NI * node;
            const int type = nd[0];
            const double* D = C.D + nd[4];
            if (type == ORB_SHIFT) {
                double c[3] = {D[0], D[1], D[2]};
                if (nd[7] >= 0) orb_spline(C, kc, nd[7], t, c);
                x[0] -= c[0]; x[1] -= c[1]; x[2] -= c[2];
                node = nd[2];
            } else if (type == ORB_SCALE) {
                // D: scale, ampl.  Spline: [scale], or [ampl, scale].
                double sc = D[0], am = D[1];
                if (nd[7] >= 0) {
                    double v[2];
                    orb_spline(C, kc, nd[7], t, v);
                    if (C.S[4*nd[7] + 2] == 2) { am = v[0]; sc = v[1]; } else sc = v[0];
                }
                const double s = 1.0 / sc, ws = am * s, ms = ws * s;
                x[0] *= s; x[1] *= s; x[2] *= s;
                w *= ws;
                for (int k = 0; k < 9; ++k) M[k] *= ms;
                node = nd[2];
            } else if (type == ORB_ROT) {
                // Phi(x) = Phi_in(R^T x), force = R force_in.  D: R, row-major.
                double R[9];
                if (nd[7] >= 0) {
                    double ang, sa, ca;
                    orb_spline(C, kc, nd[7], t, &ang);
                    sincos(ang, &sa, &ca);
                    R[0] = ca; R[1] = -sa; R[2] = 0.0;
                    R[3] = sa; R[4] =  ca; R[5] = 0.0;
                    R[6] = 0.0; R[7] = 0.0; R[8] = 1.0;
                } else {
                    for (int k = 0; k < 9; ++k) R[k] = D[k];
                }
                const double y0 = R[0]*x[0] + R[3]*x[1] + R[6]*x[2];
                const double y1 = R[1]*x[0] + R[4]*x[1] + R[7]*x[2];
                const double y2 = R[2]*x[0] + R[5]*x[1] + R[8]*x[2];
                x[0] = y0; x[1] = y1; x[2] = y2;
                double MR[9];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        MR[3*r + c] = M[3*r]*R[c] + M[3*r + 1]*R[3 + c] + M[3*r + 2]*R[6 + c];
                for (int k = 0; k < 9; ++k) M[k] = MR[k];
                node = nd[2];
            } else if (type == ORB_COMPOSITE || type == ORB_EVOLVING) {
                OrbFrame& f = st[sp++];
                f.first = -1; f.alpha = 0.0;
                if (type == ORB_COMPOSITE) {
                    f.cur = nd[2]; f.end = nd[2] + nd[3];
                } else {
                    // D: snapshot times.  Same rules as EvolvingPotentialGPU.
                    const int n = nd[3];
                    const bool linear = (nd[1] & ORB_LINEAR) != 0;
                    const double te = (!linear && C.sel) ? C.tsel : t;
                    int i = 0; double al = 0.0;
                    if (n > 1) {
                        if (te <= D[0]) { i = 0; al = 0.0; }
                        else if (te >= D[n-1]) { i = n - 2; al = 1.0; }
                        else { i = orb_tfind(te, D, n); al = (te - D[i]) / (D[i+1] - D[i]); }
                        if (!linear)                        // nearest snapshot
                            al = (te - D[i] <= D[i+1] - te) ? 0.0 : 1.0;
                    }
                    if (al == 0.0)      { f.cur = nd[2] + i;     f.end = f.cur + 1; }
                    else if (al == 1.0) { f.cur = nd[2] + i + 1; f.end = f.cur + 1; }
                    else { f.cur = nd[2] + i; f.end = f.cur + 2; f.first = f.cur; f.alpha = al; }
                }
                f.x[0] = x[0]; f.x[1] = x[1]; f.x[2] = x[2];
                f.w = w;
                for (int k = 0; k < 9; ++k) f.M[k] = M[k];
                break;
            } else {
                double p = 0.0, F[3];
                orb_leaf(C, kc, nd, t, x, want_phi, &p, F);
                phi += w * p;
                F0 += M[0]*F[0] + M[1]*F[1] + M[2]*F[2];
                F1 += M[3]*F[0] + M[4]*F[1] + M[5]*F[2];
                F2 += M[6]*F[0] + M[7]*F[1] + M[8]*F[2];
                if (noise_out && (nd[1] & ORB_F32)) {
                    double Fs[3];
                    orb_leaf_single(C, nd, x, F, Fs);
                    const double g0 = M[0]*Fs[0] + M[1]*Fs[1] + M[2]*Fs[2];
                    const double g1 = M[3]*Fs[0] + M[4]*Fs[1] + M[5]*Fs[2];
                    const double g2 = M[6]*Fs[0] + M[7]*Fs[1] + M[8]*Fs[2];
                    noise2 += g0*g0 + g1*g1 + g2*g2;
                }
                break;
            }
        }
        // next unvisited child of the innermost open node
        while (sp > 0 && st[sp-1].cur >= st[sp-1].end) --sp;
        if (sp == 0) break;
        OrbFrame& f = st[sp-1];
        double k = 1.0;
        if (f.first >= 0) k = (f.cur == f.first) ? 1.0 - f.alpha : f.alpha;
        node = f.cur++;
        x[0] = f.x[0]; x[1] = f.x[1]; x[2] = f.x[2];
        w = f.w * k;
        for (int j = 0; j < 9; ++j) M[j] = f.M[j] * k;
    }
    *phi_out = phi;
    F_out[0] = F0; F_out[1] = F1; F_out[2] = F2;
    if (noise_out) *noise_out = ORB_NOISE_F32 * sqrt(noise2);
}

// ---------------------------------------------------------------------------
//  2. Equations of motion and steppers
// ---------------------------------------------------------------------------

struct OrbSys {
    OrbDesc C;
    double Omega;               // pattern speed of the frame of the potential
    int neval;                  // force evaluations so far
    int naf;                    // ... of which asked for af
    double noise;               // rounding noise of the force (orb_pot_eval)
};

// Comparisons that are false for NaN, written so they survive fast-math.
__device__ __forceinline__ bool orb_finite(double v) { return fabs(v) <= 1.7e308; }

// Acceleration at inertial position w[0..2], time t.  As in Agama
// (orbit.cpp), the integration runs in the inertial frame and the potential
// is the one that rotates.  af, if given, receives the accuracy factor
// min(1, |E| / max(|Phi|, K)), which tightens the tolerance for orbits with
// |E| << |Phi|.
//
// These evaluations (one per step attempt) also keep S.noise up to date.
// It changes little from one step to the next, and finding it costs an
// evaluation of the double-precision term of every single-precision
// expansion, so that is done at every 4th of them.
__device__ __forceinline__ void orb_acc(OrbSys& S, double t, const double* w,
                                        double* a, double* af)
{
    double phi, F[3];
    double* noise = (af && (S.naf++ & 3) == 0) ? &S.noise : NULL;
    S.neval++;
    if (S.Omega != 0.0) {
        double sa, ca;
        sincos(S.Omega * t, &sa, &ca);
        const double xr[3] = {w[0]*ca + w[1]*sa, w[1]*ca - w[0]*sa, w[2]};
        orb_pot_eval(S.C, t, xr, af != NULL, &phi, F, noise);
        a[0] = F[0]*ca - F[1]*sa;
        a[1] = F[1]*ca + F[0]*sa;
        a[2] = F[2];
    } else {
        orb_pot_eval(S.C, t, w, af != NULL, &phi, a, noise);
    }
    if (af) {
        const double K = 0.5 * (w[3]*w[3] + w[4]*w[4] + w[5]*w[5]);
        *af = fmin(1.0, fabs(phi + K) / fmax(fabs(phi), K));
    }
}

// d(x, v)/dt = (v, a)
__device__ __forceinline__ void orb_eval6(OrbSys& S, double t, const double* w,
                                          double* dw, double* af)
{
    dw[0] = w[3]; dw[1] = w[4]; dw[2] = w[5];
    orb_acc(S, t, w, dw + 3, af);
}

// math_ode.cpp::initTimeStep.  k1 = d(x)/dt at (t, x).
__device__ double orb_init_step(OrbSys& S, double t, const double* x, const double* k1,
                                double accAbs, double accRel)
{
    const double HMIN = 1e-12, HMAX = 1e12;
    double xt[6], k2[6], k3[6];
    double normx0 = 0.0, normd0 = 0.0;
    for (int i = 0; i < 6; ++i) { normx0 += x[i]*x[i]; normd0 += k1[i]*k1[i]; }
    const double h1 = fmax(HMIN, fmin(HMAX, sqrt(normx0 / normd0) * 0.01));
    for (int i = 0; i < 6; ++i) xt[i] = x[i] + h1 * k1[i];
    orb_eval6(S, t + h1, xt, k2, NULL);
    for (int i = 0; i < 6; ++i) xt[i] = x[i] + 0.5 * h1 * (k1[i] + k2[i]);
    orb_eval6(S, t + h1, xt, k3, NULL);
    double h2 = INFINITY;
    for (int i = 0; i < 6; ++i) {
        const double d0 = fmax(accAbs, fmax(fabs(x[i]), fabs(xt[i])));
        const double d1 = fmax(fabs(k1[i]), fabs(k3[i]));
        const double d2 = fabs((3 * k2[i] - k1[i] - 2 * k3[i]) / h1);
        const double d3 = fabs(6 * (k3[i] - k2[i]) / (h1*h1));
        const double hh = (d0 * d2 + d1 * d1) / (d1 * d3 + d2 * d2);
        h2 = fmin(h2, hh);
    }
    return fmax(HMIN, fmin(HMAX, pow(accRel, 1./8) * sqrt(h2)));
}

// A step that was cut short to end on a break time (or on the end of the
// orbit) says nothing about the step size the accuracy allows, so in that
// case (step taken == maxStep) the controller keeps its earlier prediction
// if that was longer.

// Single-precision forces and the error norm (not in Agama, whose forces
// are double).
//
// The steppers compare their error estimates with accRel |x_i| af, component
// by component.  That tolerance has no lower limit: it vanishes with the
// component, and with af where the energy passes through zero, which it
// does in a potential that changes in time.  A force with rounding noise
// sigma per component puts c_v h sigma into the estimate of the velocity
// error and c_x h^2 sigma into that of the position error: one and two
// powers of the step h, where a truncation error has nine.  Where the
// tolerance is below that noise, the step the controller settles at is
// therefore proportional to the tolerance, not to its 8th root, and follows
// it to zero: towards a time where the tolerance vanishes the steps each
// cover a fixed fraction of what is left, and never get there.
//
// The tolerance is therefore not taken below the noise in the estimate
// times a margin: sk_v >= NV h sigma, sk_x >= NX h^2 sigma, with sigma from
// the single-precision parts of the force (orb_pot_eval, orb_acc).  NV and
// NX are c_v and c_x (the root sum square of the weights of the force
// evaluations in the estimate) over the error the controller settles at
// (0.9^(80/3) = 0.06 for DPRKN8's, 0.9^8 = 0.43 for DOP853's), times 2.
// The noise alone then stays below that error and the step is set by the
// truncation error, as it is for a double-precision force; the error of the
// orbit is the one the noise itself causes.  In a tree without
// single-precision leaves sigma is 0 and nothing changes.
#define ORB_DPRKN8_NV 16.0      // c_v = 0.47
#define ORB_DPRKN8_NX  8.0      // c_x = 0.24
#define ORB_DOP853_NV 10.0      // c_v = 2.2
#define ORB_DOP853_NX 36.0      // c_x = 7.8

// --- DOP853 ---------------------------------------------------------------
struct OrbDOP853 {
    double x[6], k1[6];         // state and its derivative after the last step
    double rc[8][6];            // dense output of the last step
    double prev, next;          // last step; predicted size of the next one
    double accRel;
    double h, preverr;          // the step being attempted
    int nbad;

    __device__ void init(OrbSys& S, double t, const double* y, double acc)
    {
        accRel = acc; prev = 0.0; h = 0.0;
        for (int i = 0; i < 6; ++i) { x[i] = y[i]; rc[0][i] = y[i]; }
        double af = 1.0;
        orb_eval6(S, t, x, k1, &af);
        next = orb_init_step(S, t, x, k1, 0.0, accRel) * af;
    }

    // Recompute the derivative at the present state.  Each step starts from
    // the derivative its predecessor ended with; after a jump of the force in
    // time that one belongs to the other side.
    __device__ void refresh(OrbSys& S, double t) { orb_eval6(S, t, x, k1, NULL); }

    // start a step of at most maxStep (signed)
    __device__ void begin(double maxStep)
    {
        const double sign = maxStep >= 0 ? +1 : -1;
        h = fmin(maxStep * sign, next) * sign;
        nbad = 0; preverr = INFINITY;
    }

    // One trial of the step h.  Returns 1 if accepted (the step is then in
    // prev), 0 if rejected (h has been reduced: call again), -1 on error.
    // Agama's doStep() is the loop "attempt until accepted"; it is unrolled
    // here so that a rejection costs the other threads of the warp nothing.
    __device__ int attempt(OrbSys& S, double t, double maxStep, bool dense)
    {
        const double c2   =  0.05260015195876773187856;
        const double c3   =  0.07890022793815159781784;
        const double c4   =  0.11835034190722739672676;
        const double c5   =  0.28164965809277260327324;
        const double c6   =  0.33333333333333333333333;
        const double c7   =  0.25000000000000000000000;
        const double c8   =  0.30769230769230769230769;
        const double c9   =  0.65128205128205128205128;
        const double c10  =  0.60000000000000000000000;
        const double c11  =  0.85714285714285714285714;
        const double c12  =  1.00000000000000000000000;
        const double a21  =  0.05260015195876773187856;
        const double a31  =  0.01972505698453789945446;
        const double a32  =  0.05917517095361369836338;
        const double a41  =  0.02958758547680684918169;
        const double a43  =  0.08876275643042054754507;
        const double a51  =  0.24136513415926668550237;
        const double a53  = -0.88454947932828608534486;
        const double a54  =  0.92483400326179200311574;
        const double a61  =  0.03703703703703703703704;
        const double a64  =  0.17082860872947387127960;
        const double a65  =  0.12546768756682242501669;
        const double a71  =  0.03710937500000000000000;
        const double a74  =  0.17025221101954403931498;
        const double a75  =  0.06021653898045596068502;
        const double a76  = -0.01757812500000000000000;
        const double a81  =  0.03709200011850479271088;
        const double a84  =  0.17038392571223999381021;
        const double a85  =  0.10726203044637328465181;
        const double a86  = -0.01531943774862440175279;
        const double a87  =  0.00827378916381402288758;
        const double a91  =  0.62411095871607571711443;
        const double a94  = -3.36089262944694129406857;
        const double a95  = -0.86821934684172600681819;
        const double a96  =  27.5920996994467083049416;
        const double a97  =  20.1540675504778934086187;
        const double a98  = -43.4898841810699588477366;
        const double a101 =  0.47766253643826436589043;
        const double a104 = -2.48811461997166764192642;
        const double a105 = -0.59029082683684299637145;
        const double a106 =  21.2300514481811942347289;
        const double a107 =  15.2792336328824235832597;
        const double a108 = -33.2882109689848629194453;
        const double a109 = -0.02033120170850862613582;
        const double a111 = -0.93714243008598732571704;
        const double a114 =  5.18637242884406370830024;
        const double a115 =  1.09143734899672957818500;
        const double a116 = -8.14978701074692612513997;
        const double a117 = -18.5200656599969598641566;
        const double a118 =  22.7394870993505042818970;
        const double a119 =  2.49360555267965238987089;
        const double a1110= -3.04676447189821950038237;
        const double a121 =  2.27331014751653820792360;
        const double a124 = -10.5344954667372501984067;
        const double a125 = -2.00087205822486249909676;
        const double a126 = -17.9589318631187989172766;
        const double a127 =  27.9488845294199600508500;
        const double a128 = -2.85899827713502369474066;
        const double a129 = -8.87285693353062954433549;
        const double a1210=  12.3605671757943030647266;
        const double a1211=  0.64339274601576353035597;
        const double b1   =  0.05429373411656876223805;
        const double b6   =  4.45031289275240888144114;
        const double b7   =  1.89151789931450038304282;
        const double b8   = -5.80120396001058478146721;
        const double b9   =  0.31116436695781989440892;
        const double b10  = -0.15216094966251607855618;
        const double b11  =  0.20136540080403034837478;
        const double b12  =  0.04471061572777259051769;
        const double bhh1 =  0.24409448818897637795276;
        const double bhh2 =  0.73384668828161185734136;
        const double bhh3 =  0.02205882352941176470588;
        const double er1  =  0.01312004499419488073250;
        const double er6  = -1.22515644637620444072057;
        const double er7  = -0.49575894965725019152141;
        const double er8  =  1.66437718245498653696153;
        const double er9  = -0.35032884874997368168865;
        const double er10 =  0.33417911871301747902973;
        const double er11 =  0.08192320648511571246571;
        const double er12 = -0.02235530786388629525884;
        const double d41  = -5.40685903845352664250302;
        const double d46  =  367.268892700041893590281;
        const double d47  =  154.609958204083905482676;
        const double d48  = -505.920283865412564024766;
        const double d49  =  15.5975154819608130688200;
        const double d410 = -26.1936204184402805956691;
        const double d411 = -0.74003512364122230844721;
        const double d412 =  1.11776539319431476294221;
        const double d413 = -0.33333333333333333333333;
        const double d51  =  6.51987095363079615048119;
        const double d56  = -1066.34956011730205278592;
        const double d57  = -351.864047514639508625601;
        const double d58  =  1363.51955696662884408368;
        const double d59  = -112.727669432657582669864;
        const double d510 =  159.796191868560289612921;
        const double d511 = -2.13865100308788816220259;
        const double d512 = -3.75569172113289760348584;
        const double d513 =  7.00000000000000000000000;
        const double d61  =  10.4698004763293477204238;
        const double d66  = -1380.01473607038123167155;
        const double d67  = -531.219827862514074379012;
        const double d68  =  1866.98964341870892451324;
        const double d69  = -53.3302605020547902574560;
        const double d610 =  82.4147560258671369782481;
        const double d611 =  7.38443654502992069572676;
        const double d612 =  0.41729908012587751149843;
        const double d613 = -3.11111111111111111111111;
        const double d71  = -16.6338582677165354330709;
        const double d76  =  4516.16568914956011730205;
        const double d77  =  1393.85185384057776465219;
        const double d78  = -5687.52042419481539670071;
        const double d79  =  473.965563750151263163661;
        const double d710 = -661.810776942355889724311;
        const double d711 = -18.0180473354013232598119;
        const double d712 = 0;
        const double d713 = 0;
        const double fdec = 0.333;
        const double finc = 6.0;
        const double safe = 0.9;
        double xt[6], k2[6], k3[6], k4[6], k5[6], k6[6], k7[6], k8[6], k9[6], k10[6],
               k11[6], k12[6], k13[6], k1b[6];
        if (h == 0 || !orb_finite(h)) return -1;
        const double timeStep = h;
        double newnext;
        {
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                a21 * k1[i];
            orb_eval6(S, t + c2*timeStep, xt, k2, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a31*k1[i] + a32*k2[i]);
            orb_eval6(S, t + c3*timeStep, xt, k3, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a41*k1[i] + a43*k3[i]);
            orb_eval6(S, t + c4*timeStep, xt, k4, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a51*k1[i] + a53*k3[i] + a54*k4[i]);
            orb_eval6(S, t + c5*timeStep, xt, k5, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a61*k1[i] + a64*k4[i] + a65*k5[i]);
            orb_eval6(S, t + c6*timeStep, xt, k6, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a71*k1[i] + a74*k4[i] + a75*k5[i] + a76*k6[i]);
            orb_eval6(S, t + c7*timeStep, xt, k7, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a81*k1[i] + a84*k4[i] + a85*k5[i] + a86*k6[i] + a87*k7[i]);
            orb_eval6(S, t + c8*timeStep, xt, k8, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a91*k1[i] + a94*k4[i] + a95*k5[i] + a96*k6[i] + a97*k7[i] + a98*k8[i]);
            orb_eval6(S, t + c9*timeStep, xt, k9, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a101*k1[i] + a104*k4[i] + a105*k5[i] + a106*k6[i] + a107*k7[i] +
                 a108*k8[i] + a109*k9[i]);
            orb_eval6(S, t + c10*timeStep, xt, k10, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a111*k1[i] + a114*k4[i] + a115*k5[i] + a116*k6[i] + a117*k7[i] +
                 a118*k8[i] + a119*k9[i] + a1110*k10[i]);
            orb_eval6(S, t + c11*timeStep, xt, k11, NULL);
            for (int i = 0; i < 6; ++i) xt[i] = x[i] + timeStep *
                (a121*k1[i] + a124*k4[i] + a125*k5[i] + a126*k6[i] + a127*k7[i] +
                 a128*k8[i] + a129*k9[i] + a1210*k10[i] + a1211*k11[i]);
            orb_eval6(S, t + c12*timeStep, xt, k12, NULL);
            for (int i = 0; i < 6; ++i) {
                k1b[i] = b1*k1[i] + b6*k6[i] + b7*k7[i] + b8*k8[i] + b9*k9[i] +
                         b10*k10[i] + b11*k11[i] + b12*k12[i];
                xt[i] = x[i] + timeStep * k1b[i];
            }

            double af = 1.0;
            orb_eval6(S, t + timeStep, xt, k13, &af);

            // see ORB_DOP853_NX
            const double nv = ORB_DOP853_NV * S.noise * fabs(timeStep);
            const double nx = ORB_DOP853_NX * S.noise * timeStep * timeStep;
            const bool noisy = S.noise > 0;     // false: the norm is Agama's
            double err5 = 0.0, err3 = 0.0;
            for (int i = 0; i < 6; ++i) {
                double sk = (accRel * fmax(fabs(x[i]), fabs(xt[i]))) * af;
                if (noisy) sk = fmax(sk, i < 3 ? nx : nv);
                if (sk == 0) continue;
                const double e3 = (k1b[i] - bhh1*k1[i] - bhh2*k9[i] - bhh3*k12[i]) / sk;
                const double e5 = (er1*k1[i] + er6*k6[i] + er7*k7[i] + er8*k8[i] +
                                   er9*k9[i] + er10*k10[i] + er11*k11[i] + er12*k12[i]) / sk;
                err3 += e3*e3; err5 += e5*e5;
            }
            const double den = sqrt(6 * (err5 + 0.01 * err3));
            const double err = den == 0 ? 0 : err5 * fabs(timeStep) / den;
            if (!orb_finite(err)) return -1;

            double fac = sqrt(sqrt(sqrt(err)));
            if (err <= 1) {
                newnext = fabs(timeStep) * fmin(finc, safe / fac);
            } else {
                // the error should drop as the step shrinks; if it does not,
                // cut harder, and after four such failures accept the step
                bool give_in = false;
                if (err > 0.5 * preverr) {
                    nbad++;
                    if (nbad >= 2) fac = 1 / fdec;
                    if (nbad >= 4) give_in = true;
                } else
                    nbad = 0;
                if (!give_in) {
                    preverr = err;
                    h = timeStep * fmax(fdec, safe / fac);
                    return 0;
                }
                newnext = fabs(timeStep);
            }
        }

        next = (timeStep == maxStep) ? fmax(next, newnext) : newnext;

        for (int i = 0; i < 6; ++i) {
            if (dense) {
                rc[0][i] = x[i];
                const double xd = xt[i] - x[i];
                rc[1][i] = xd;
                const double xc = timeStep * k1[i] - xd;
                rc[2][i] = xc;
                rc[3][i] = xd - timeStep * k13[i] - xc;
                rc[4][i] = timeStep * (d41*k1[i] + d46*k6[i] + d47*k7[i] + d48*k8[i] +
                           d49*k9[i] + d410*k10[i] + d411*k11[i] + d412*k12[i] + d413*k13[i]);
                rc[5][i] = timeStep * (d51*k1[i] + d56*k6[i] + d57*k7[i] + d58*k8[i] +
                           d59*k9[i] + d510*k10[i] + d511*k11[i] + d512*k12[i] + d513*k13[i]);
                rc[6][i] = timeStep * (d61*k1[i] + d66*k6[i] + d67*k7[i] + d68*k8[i] +
                           d69*k9[i] + d610*k10[i] + d611*k11[i] + d612*k12[i] + d613*k13[i]);
                rc[7][i] = timeStep * (d71*k1[i] + d76*k6[i] + d77*k7[i] + d78*k8[i] +
                           d79*k9[i] + d710*k10[i] + d711*k11[i] + d712*k12[i] + d713*k13[i]);
            }
            x[i]  = xt[i];
            k1[i] = k13[i];
        }
        prev = timeStep;
        return 1;
    }

    // solution at offset off (0 .. prev) from the start of the last step
    __device__ void sol(double off, double* y) const
    {
        if (off == prev) { for (int i = 0; i < 6; ++i) y[i] = x[i]; return; }
        if (off == 0)    { for (int i = 0; i < 6; ++i) y[i] = rc[0][i]; return; }
        const double p = off / prev, q = 1.0 - p;
        for (int i = 0; i < 6; ++i)
            y[i] = rc[0][i] + p * (rc[1][i] + q * (rc[2][i] + p * (rc[3][i] +
                   q * (rc[4][i] + p * (rc[5][i] + q * (rc[6][i] + p * rc[7][i]))))));
    }
};

// --- DPRKN8 -----------------------------------------------------------------
struct OrbDPRKN8 {
    double x[3], v[3], k1[3];   // position, velocity, acceleration after the last step
    double j1[3], d4[3], d5[3]; // d3x/dt3 .. d5x/dt5 there (dense output)
    double x0[6];               // state at the start of the last step
    double prev, next, qold;
    double accRel;
    double h, preverr;          // the step being attempted
    int nbad, niter;

    __device__ void init(OrbSys& S, double t, const double* y, double acc)
    {
        accRel = 10 * pow(acc, 0.9);    // Agama's match to dop853's accuracy
        prev = 0.0; h = 0.0;
        for (int i = 0; i < 3; ++i) {
            x[i] = y[i]; v[i] = y[i+3]; j1[i] = d4[i] = d5[i] = 0.0;
        }
        for (int i = 0; i < 6; ++i) x0[i] = y[i];
        double af = 1.0;
        orb_acc(S, t, y, k1, &af);
        const double d1[6] = {v[0], v[1], v[2], k1[0], k1[1], k1[2]};
        next = orb_init_step(S, t, y, d1, 0.0, accRel) * af;
        qold = 0.0001;
    }

    // as OrbDOP853::refresh
    __device__ void refresh(OrbSys& S, double t) { orb_acc(S, t, x, k1, NULL); }

    __device__ void begin(double maxStep)
    {
        const double sign = maxStep >= 0 ? +1 : -1;
        h = fmin(maxStep * sign, next) * sign;
        nbad = 0; niter = 0; preverr = INFINITY;
    }

    // as OrbDOP853::attempt
    __device__ int attempt(OrbSys& S, double t, double maxStep, bool dense)
    {
        const double c1  = 1.0 / 20;
        const double c2  = 1.0 / 10;
        const double c3  = 3.0 / 10;
        const double c4  = 1.0 / 2;
        const double c5  = 7.0 / 10;
        const double c6  = 9.0 / 10;
        const double c7  = 1.0;
        const double a21 = 1.0 / 800;
        const double a31 = 1.0 / 600;
        const double a32 = 1.0 / 300;
        const double a41 = 9.0 / 200;
        const double a42 =-9.0 / 100;
        const double a43 = 9.0 / 100;
        const double a51 =-66701.0 / 197352;
        const double a52 = 28325.0 / 32892;
        const double a53 =-2665.0  / 5482;
        const double a54 = 2170.0  / 24669;
        const double a61 = 227015747.0 / 304251000;
        const double a62 =-54897451.0 / 30425100;
        const double a63 = 12942349.0 / 10141700;
        const double a64 =-9499.0 / 304251;
        const double a65 = 539.0 / 9250;
        const double a71 =-1131891597.0 / 901789000;
        const double a72 = 41964921.0 / 12882700;
        const double a73 =-6663147.0 / 3220675;
        const double a74 = 270954.0 / 644135;
        const double a75 =-108.0 / 5875;
        const double a76 = 114.0 / 1645;
        const double a81 = 13836959.0 / 3667458;
        const double a82 =-17731450.0 / 1833729;
        const double a83 = 1063919505.0 / 156478208;
        const double a84 =-33213845.0 / 39119552;
        const double a85 = 13335.0 / 28544;
        const double a86 =-705.0  / 14272;
        const double a87 = 1645.0 / 57088;
        const double b1  = 223.0  / 7938;
        const double b3  = 1175.0 / 8064;
        const double b4  = 925.0  / 6048;
        const double b5  = 41.0   / 448;
        const double b6  = 925.0  / 14112;
        const double b7  = 1175.0 / 72576;
        const double bp1 = 223.0  / 7938;
        const double bp3 = 5875.0 / 36288;
        const double bp4 = 4625.0 / 21168;
        const double bp5 = 41.0   / 224;
        const double bp6 = 4625.0 / 21168;
        const double bp7 = 5875.0 / 36288;
        const double bp8 = 223.0  / 7938;
        const double btilde1  = 223.0  / 7938  - 7987313.0  / 109941300;
        const double btilde3  = 1175.0 / 8064  - 1610737.0  / 44674560;
        const double btilde4  = 925.0  / 6048  - 10023263.0 / 33505920;
        const double btilde5  = 41.0   / 448   + 497221.0   / 12409600;
        const double btilde6  = 925.0  / 14112 - 10023263.0 / 78180480;
        const double btilde7  = 1175.0 / 72576 - 1610737.0  / 402071040;
        const double bptilde1 = 223.0  / 7938  - 7987313.0  / 109941300;
        const double bptilde3 = 5875.0 / 36288 - 1610737.0  / 40207104;
        const double bptilde4 = 4625.0 / 21168 - 10023263.0 / 23454144;
        const double bptilde5 = 41.0   / 224   + 497221.0   / 6204800;
        const double bptilde6 = 4625.0 / 21168 - 10023263.0 / 23454144;
        const double bptilde7 = 5875.0 / 36288 - 1610737.0  / 40207104;
        const double bptilde8 = 223.0  / 7938  + 4251941.0  / 54970650;
        const double bptilde9 = -3.0   /  20;
        double xt[6], k2[3], k3[3], k4[3], k5[3], k6[3], k7[3], k8[3],
               xn[6], kn[3];
        double* vn = xn + 3;
        if (h == 0 || !orb_finite(h)) return -1;
        const double timeStep = h;
        double err = 0.0, q = 1.0;
        {
            for (int i = 0; i < 3; ++i) xt[i] = x[i] + timeStep * (c1 * v[i] + timeStep *
                (a21 * k1[i]));
            orb_acc(S, t + c1*timeStep, xt, k2, NULL);
            for (int i = 0; i < 3; ++i) xt[i] = x[i] + timeStep * (c2 * v[i] + timeStep *
                (a31 * k1[i] + a32 * k2[i]));
            orb_acc(S, t + c2*timeStep, xt, k3, NULL);
            for (int i = 0; i < 3; ++i) xt[i] = x[i] + timeStep * (c3 * v[i] + timeStep *
                (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]));
            orb_acc(S, t + c3*timeStep, xt, k4, NULL);
            for (int i = 0; i < 3; ++i) xt[i] = x[i] + timeStep * (c4 * v[i] + timeStep *
                (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]));
            orb_acc(S, t + c4*timeStep, xt, k5, NULL);
            for (int i = 0; i < 3; ++i) xt[i] = x[i] + timeStep * (c5 * v[i] + timeStep *
                (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]));
            orb_acc(S, t + c5*timeStep, xt, k6, NULL);
            for (int i = 0; i < 3; ++i) xt[i] = x[i] + timeStep * (c6 * v[i] + timeStep *
                (a71 * k1[i] + a72 * k2[i] + a73 * k3[i] + a74 * k4[i] + a75 * k5[i] +
                 a76 * k6[i]));
            orb_acc(S, t + c6*timeStep, xt, k7, NULL);
            for (int i = 0; i < 3; ++i) xt[i] = x[i] + timeStep * (c7 * v[i] + timeStep *
                (a81 * k1[i] + a82 * k2[i] + a83 * k3[i] + a84 * k4[i] + a85 * k5[i] +
                 a86 * k6[i] + a87 * k7[i]));
            orb_acc(S, t + c7*timeStep, xt, k8, NULL);

            // The 9th stage of the tableau has c8 = 1 and a9j = bj: it is the
            // force kn at the end of the step (Agama evaluates both), so it is
            // not evaluated on its own.
            //
            // __dmul_rn: the product b1 k1 = bp1 k1 rounded by itself, not
            // fused into the sums.  That is what the compiler made of it
            // while the stage was evaluated on its own, and it keeps the
            // steps the same to the last bit.
            for (int i = 0; i < 3; ++i) {
                xn[i] = x[i] + timeStep * (v[i] + timeStep *
                    (__dmul_rn(b1, k1[i]) + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i] +
                     b7 * k7[i]));
                vn[i] = v[i] + timeStep *
                    (__dmul_rn(bp1, k1[i]) + bp3 * k3[i] + bp4 * k4[i] + bp5 * k5[i] + bp6 * k6[i] +
                     bp7 * k7[i] + bp8 * k8[i]);
            }

            double af = 1.0;
            orb_acc(S, t + timeStep, xn, kn, &af);

            // see ORB_DPRKN8_NX
            const double nv = ORB_DPRKN8_NV * S.noise * fabs(timeStep);
            const double nx = ORB_DPRKN8_NX * S.noise * timeStep * timeStep;
            const bool noisy = S.noise > 0;     // false: the norm is Agama's
            err = 0.0;
            for (int i = 0; i < 3; ++i) {
                double denom = (accRel * fmax(fabs(x[i]), fabs(xn[i]))) * af;
                if (noisy) denom = fmax(denom, nx);
                if (denom != 0) {
                    const double xtilde = timeStep * timeStep * (
                        btilde1 * k1[i] + btilde3 * k3[i] + btilde4 * k4[i] + btilde5 * k5[i] +
                        btilde6 * k6[i] + btilde7 * k7[i]);
                    err += (xtilde / denom) * (xtilde / denom);
                }
                denom = (accRel * fmax(fabs(v[i]), fabs(vn[i]))) * af;
                if (noisy) denom = fmax(denom, nv);
                if (denom != 0) {
                    const double vtilde = timeStep * (
                        bptilde1 * k1[i] + bptilde3 * k3[i] + bptilde4 * k4[i] + bptilde5 * k5[i] +
                        bptilde6 * k6[i] + bptilde7 * k7[i] + bptilde8 * k8[i] + bptilde9 * kn[i]);
                    err += (vtilde / denom) * (vtilde / denom);
                }
            }
            err = sqrt(err / 6);
            if (!orb_finite(err)) return -1;

            // proportional-integral step-size controller
            const double gamma = 0.9, qmax = 10.0, qmin = 0.2, beta1 = 7./80, beta2 = 4./80;
            double q1 = pow(err, beta1);
            if (err <= 1 || ++niter >= 12) {
                q = fmin(1 / qmin, fmax(1 / qmax, q1 / pow(qold, beta2) / gamma));
            } else {
                if (err > 0.5 * preverr) {
                    if (++nbad >= 2) q1 = 1 / qmin;
                } else
                    nbad = 0;
                preverr = err;
                h = timeStep / fmin(1 / qmin, q1 / gamma);
                return 0;
            }
        }

        if (timeStep == maxStep) {
            next = fmax(next, fabs(timeStep) / q);
        } else {
            next = fabs(timeStep) / q;
            qold = err;
        }

        for (int i = 0; i < 3; ++i) {
            if (dense) {
                x0[i] = x[i]; x0[i+3] = v[i];
                j1[i] = ((
                    -60 * (x[i] - xn[i]) / timeStep +
                    -24 *  v[i] -  36 * vn[i]) / timeStep +
                    -3  * k1[i] +   9 * kn[i]) / timeStep;
                d4[i] = ((
                    -360 * (x[i] - xn[i]) / timeStep +
                    -168 *  v[i] - 192 * vn[i]) / timeStep +
                    -24  * k1[i] +  36 * kn[i]) / (timeStep * timeStep);
                d5[i] = ((
                    -720 * (x[i] - xn[i]) / timeStep +
                    -360 *  v[i] - 360 * vn[i]) / timeStep +
                    -60  * k1[i] +  60 * kn[i]) / (timeStep * timeStep * timeStep);
            }
            x[i]  = xn[i];
            v[i]  = vn[i];
            k1[i] = kn[i];
        }
        prev = timeStep;
        return 1;
    }

    __device__ void sol(double off, double* y) const
    {
        const double dt = off - prev;       // between -prev and 0
        if (dt == 0) { for (int i = 0; i < 3; ++i) { y[i] = x[i]; y[i+3] = v[i]; } return; }
        if (off == 0) { for (int i = 0; i < 6; ++i) y[i] = x0[i]; return; }
        for (int i = 0; i < 3; ++i) {
            y[i] =               x[i] +
                dt *          (  v[i] +
                dt * (1./2) * ( k1[i] +
                dt * (1./3) * ( j1[i] +
                dt * (1./4) * ( d4[i] +
                dt * (1./5) *   d5[i] ))));
            y[i+3] =             v[i] +
                dt *          ( k1[i] +
                dt * (1./2) * ( j1[i] +
                dt * (1./3) * ( d4[i] +
                dt * (1./4) *   d5[i] )));
        }
    }
};

// ---------------------------------------------------------------------------
//  3. Driver
// ---------------------------------------------------------------------------

#define ORB_ROUNDOFF 2.220446049250313e-15      // 10 * DBL_EPSILON, as orbit.cpp

__device__ __forceinline__ void orb_store(void* out, int out_f32, size_t row, const double* y)
{
    if (out_f32) { float*  o = (float*)out  + 6*row; for (int c = 0; c < 6; ++c) o[c] = (float)y[c]; }
    else         { double* o = (double*)out + 6*row; for (int c = 0; c < 6; ++c) o[c] = y[c]; }
}

// inertial <-> frame rotating with Omega about z (sgn = +1: into the frame)
__device__ __forceinline__ void orb_rotate(double ang, double sgn, double* y)
{
    double sa, ca;
    sincos(ang, &sa, &ca);
    sa *= sgn;
    const double x = y[0]*ca + y[1]*sa, yy = y[1]*ca - y[0]*sa;
    const double u = y[3]*ca + y[4]*sa, vv = y[4]*ca - y[3]*sa;
    y[0] = x; y[1] = yy; y[3] = u; y[4] = vv;
}

#define ORB_ARGS                                                               \
    const double* ic, const double* tstart, const double* ttotal,              \
    const int* nodes, const double* dpool, const int* ipool,                   \
    const orb_u64* ppool, const int* splines, int root, double Omega,          \
    const double* brk, int nbrk, int jumps, double accuracy, int max_steps,    \
    int nsamp, const double* tout, int ntout, int out_f32, void* out,          \
    double* tfinal, int* status, int* nstep, int* neval, int* queue, int N

// Threads do not own an orbit: each takes the next unstarted one from a
// shared counter, integrates it, and comes back for another.  All threads
// of a warp therefore stay busy until the orbits run out, however much the
// orbits differ in length, and every pass through the loop below is exactly
// one step attempt for every thread.
//
// status: 0 finished, 1 ran out of steps, 2 step size collapsed or not finite

// The longest step (signed) that may start at t: to the end of the orbit, or
// to the break time ahead of t if that comes first.
__device__ __forceinline__ double orb_bound(double t, double tend, double sign,
                                            const double* brk, int nbrk, int ib,
                                            double* target, bool* atbrk)
{
    double maxStep = tend - t;
    *target = tend; *atbrk = false;
    if (ib >= 0 && ib < nbrk) {
        const double db = brk[ib] - t;
        if (sign * db < sign * maxStep) { maxStep = db; *target = brk[ib]; *atbrk = true; }
    }
    return maxStep;
}

// jumps != 0: some of the break times are jumps of the force (nearest-snapshot
// Evolving nodes), not kinks.
//
// Output.  ntout == 0: nsamp samples per orbit at regular intervals of its own
// time span (nsamp == 1: the final state only).  ntout > 0: the samples are
// taken at the ntout (== nsamp) absolute times tout[], increasing and shared
// by all orbits; an orbit fills those inside its own time span, ends included,
// and leaves the others as the caller initialised them (NaN).
template <typename ST>
__device__ void orb_run(ORB_ARGS)
{
    OrbSys S;
    S.C.N = nodes; S.C.D = dpool; S.C.I = ipool; S.C.P = ppool; S.C.S = splines;
    S.C.root = root; S.C.sel = 0; S.C.tsel = 0.0; S.Omega = Omega; S.neval = 0;
    S.naf = 0; S.noise = 0.0;

    const bool shared = ntout > 0;
    const bool dense = shared || nsamp > 1;
    ST st;
    int i = -1;                     // the orbit in hand, -1: none
    bool trying = false;            // a step has been started and not yet accepted
    double t0 = 0, tend = 0, t = 0, sign = 1, interval = 0, maxStep = 0, target = 0;
    bool atbrk = false, stale = false;
    int ib = -1, ns = 0, kout = 0;  // kout: next shared output time to fill
    size_t row0 = 0;
    double y[6];

    for (;;) {
        if (i < 0) {
            i = atomicAdd(queue, 1);
            if (i >= N) return;
            t0 = tstart[i];
            const double T = ttotal[i];
            tend = t0 + T;
            for (int c = 0; c < 6; ++c) y[c] = ic[6*(size_t)i + c];
            row0 = (size_t)i * nsamp;
            if (T == 0 || !orb_finite(tend)) {
                for (int k = 0; k < nsamp; ++k)
                    if (!shared || fabs(tout[k] - t0) <= ORB_ROUNDOFF * fabs(t0))
                        orb_store(out, out_f32, row0 + k, y);
                tfinal[i] = t0; status[i] = orb_finite(tend) ? 0 : 2;
                nstep[i] = 0; neval[i] = 0;
                i = -1;
                continue;
            }
            if (Omega != 0.0) orb_rotate(Omega * t0, -1.0, y);
            S.neval = 0; S.naf = 0; S.noise = 0.0;
            sign = T > 0 ? +1 : -1;
            interval = (dense && !shared) ? fabs(T) / (nsamp - 1) : 0.0;
            t = t0; ns = 0; trying = false; stale = false;
            if (shared) {
                // the first output time the orbit reaches: the first at or
                // after t0 (forwards), the last at or before it (backwards)
                const double dtr = ORB_ROUNDOFF * fabs(t0);
                int lo = 0, hi = ntout;
                if (sign > 0) {
                    while (lo < hi) {
                        const int mid = (lo + hi) >> 1;
                        if (tout[mid] < t0 - dtr) lo = mid + 1; else hi = mid;
                    }
                    kout = lo;
                } else {
                    while (lo < hi) {
                        const int mid = (lo + hi) >> 1;
                        if (tout[mid] <= t0 + dtr) lo = mid + 1; else hi = mid;
                    }
                    kout = lo - 1;
                }
            }

            // next break time ahead of t: brk[ib] (ib outside [0, nbrk): none)
            ib = -1;
            if (nbrk > 0) {
                int lo = 0, hi = nbrk;      // first index with brk > t0
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (brk[mid] <= t0) lo = mid + 1; else hi = mid;
                }
                if (sign > 0) ib = lo;
                else {                      // last index with brk < t0
                    ib = lo - 1;
                    while (ib >= 0 && brk[ib] >= t0) --ib;
                }
            }
            if (jumps) {
                // an orbit that starts on a jump starts on the far side of it
                S.C.sel = 1;
                S.C.tsel = t + 0.5 * orb_bound(t, tend, sign, brk, nbrk, ib, &target, &atbrk);
            }
            st.init(S, t0, y, accuracy);
        }

        if (!trying) {
            // A step that was not aimed at a break can still end on one, to
            // rounding: that break is then behind, not ahead.
            while (ib >= 0 && ib < nbrk && sign * (brk[ib] - t) <= 0) {
                ib += (sign > 0 ? 1 : -1);
                stale = jumps != 0;
            }
            maxStep = orb_bound(t, tend, sign, brk, nbrk, ib, &target, &atbrk);
            if (jumps) {
                S.C.tsel = t + 0.5 * maxStep;
                if (stale) { st.refresh(S, t); stale = false; }
            }
            st.begin(maxStep);
            trying = true;
        }

        const int r = st.attempt(S, t, maxStep, dense);
        if (r == 0) continue;               // rejected: try again, shorter

        int stat = 0;
        bool done = false;
        if (r < 0) { stat = 2; done = true; }
        else {
            trying = false;
            const double h = st.prev;
            if (shared) {
                // every output time up to the end of this step, the end
                // included to rounding (as in the regular grid below)
                const double te = t + h;
                const double dtr = ORB_ROUNDOFF * fmax(fmax(fabs(te), fabs(t)), fabs(t0));
                while (kout >= 0 && kout < ntout && sign * (tout[kout] - te) <= dtr) {
                    const double off = fmin(fmax(sign * (tout[kout] - t), 0.0), sign * h) * sign;
                    st.sol(off, y);
                    if (Omega != 0.0) orb_rotate(Omega * (t + off), +1.0, y);
                    orb_store(out, out_f32, row0 + (size_t)kout, y);
                    kout += (sign > 0 ? 1 : -1);
                }
            }
            else if (dense) {
                // orbit.cpp::RuntimeTrajectory::processTimestep
                const double te = t + h;
                const double dtr = ORB_ROUNDOFF * fmax(fmax(fabs(te), fabs(t)), fabs(t0));
                long long iout = (long long)ceil(sign * (t - t0) / interval);
                long long iend = (long long)floor((sign * (te - t0) + dtr) / interval);
                if (iout < 0) iout = 0;
                if (iend > nsamp - 1) iend = nsamp - 1;
                for (; iout <= iend; ++iout) {
                    const double tout = sign * interval * iout + t0;
                    const double off = fmin(fmax(sign * (tout - t), 0.0), sign * h) * sign;
                    st.sol(off, y);
                    if (Omega != 0.0) orb_rotate(Omega * (t + off), +1.0, y);
                    orb_store(out, out_f32, row0 + (size_t)iout, y);
                }
            }
            if (h == maxStep) {
                t = target;
                if (atbrk) { ib += (sign > 0 ? 1 : -1); stale = jumps != 0; }
            }
            else t += h;
            ++ns;
            if (t == tend) done = true;
            else if (ns >= max_steps) { stat = 1; done = true; }
        }

        if (done) {
            if (!dense) {
                st.sol(st.prev, y);
                if (Omega != 0.0) orb_rotate(Omega * t, +1.0, y);
                orb_store(out, out_f32, row0, y);
            }
            tfinal[i] = t; status[i] = stat; nstep[i] = ns; neval[i] = S.neval;
            i = -1;
        }
    }
}

#define ORB_PASS                                                               \
    ic, tstart, ttotal, nodes, dpool, ipool, ppool, splines, root, Omega,      \
    brk, nbrk, jumps, accuracy, max_steps, nsamp, tout, ntout, out_f32, out,   \
    tfinal, status, nstep, neval, queue, N

extern "C" __global__ void orbit_dop853(ORB_ARGS) { orb_run<OrbDOP853>(ORB_PASS); }
extern "C" __global__ void orbit_dprkn8(ORB_ARGS) { orb_run<OrbDPRKN8>(ORB_PASS); }

// Phi and force of the flattened tree at given points and times: the check
// that the tree reproduces PotentialGPU.potential()/.force().
extern "C" __global__ void orbit_probe(
    const double* xyz, const double* tt,
    const int* nodes, const double* dpool, const int* ipool,
    const orb_u64* ppool, const int* splines, int root, int want_phi,
    double* phi, double* force, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    OrbDesc C;
    C.N = nodes; C.D = dpool; C.I = ipool; C.P = ppool; C.S = splines; C.root = root;
    C.sel = 0; C.tsel = 0.0;
    const double x[3] = {xyz[3*(size_t)i], xyz[3*(size_t)i + 1], xyz[3*(size_t)i + 2]};
    double F[3];
    orb_pot_eval(C, tt[i], x, want_phi != 0, phi + i, F, NULL);
    force[3*(size_t)i] = F[0]; force[3*(size_t)i + 1] = F[1]; force[3*(size_t)i + 2] = F[2];
}
