/*
 * _cylspline_fit_kernel.cu
 * ~~~~~~~~~~~~~~~~~~~~~~~~
 * Particle sums for the GPU CylSpline fit (see _fit_cylspline.py).
 *
 * Agama's CylSpline-from-particles fit (potential_cylspline.cpp) is a direct
 * sum: the m-th azimuthal harmonic of the potential at a node (R0, z0) of the
 * grid in the meridional plane is
 *
 *     Phi_m(R0, z0) = - sum_i  w_im  Q_{|m|-1/2}(u_i) / (pi sqrt(R_i R0)),
 *     u_i = (R_i^2 + R0^2 + (z0 - z_i)^2) / (2 R_i R0)  >= 1,
 *
 * with w_im = mass_i (m = 0), 2 mass_i cos(m phi_i) (m > 0) or
 * 2 mass_i sin(|m| phi_i) (m < 0), and Q the Legendre function of the second
 * kind of half-integer degree: the potential of a ring.  On the z axis (R_i = 0
 * or R0 = 0) only m = 0 survives and the term is -mass_i / distance.
 *
 * The cost is (particles) x (nodes) x (orders |m|), all of it in this file.
 * Layout of the main kernel, cfit_nodes: one GPU thread per (node, lane); lane
 * l of `lanes` adds up the particles l, l + lanes, l + 2 lanes, ...  The
 * threads of a warp therefore read consecutive particles and work on the same
 * node.  The per-lane sums are added up afterwards.  No atomics: results do
 * not depend on thread scheduling.
 *
 * Q is evaluated as in Agama's math::legendreQ (math_specfunc.cpp), which for
 * |m| <= 12 uses approximations to the hypergeometric function
 * F_m(x) = 2F1(m/2 + 3/4, m/2 + 1/4; m + 1; x) at x = 1 / u^2:
 *
 *     x <  X_THRESHOLD0[m]                    continued fraction HYPERGEOM_0[m]
 *     X_THRESHOLD0[m] <= x < X_THRESHOLD1[m]  continued fraction HYPERGEOM_I[m]
 *     x >= X_THRESHOLD1[m]                    series in y = 1 - x and ln(y)
 *                                             about the logarithmic singularity
 *
 *     Q_{m-1/2}(u) = Q_PREFACTOR[m] u^(-m-1/2) F_m(1 / u^2)
 *
 * The tables below are copied from math_specfunc.cpp digit for digit (Agama
 * 1.0.160); the branches and thresholds are the same.  Agama quotes a maximum
 * relative error of ~1e-8 (m = 0) to a few 1e-6 (m = 12) for them, ten times
 * more for the derivative: that is the accuracy of the Green's function of
 * Agama's fit, and of this one.  |m| > 12, for which Agama calls GSL's 2F1,
 * is not supported.
 *
 * A particle exactly on the ring of a node has u = 1, x = 1, y = 0, and the
 * series returns NaN (0 * inf); u < 1 by rounding gives the logarithm of a
 * negative number.  Agama drops every non-finite term
 * (computePotentialHarmonicAtPoint), i.e. the particle does not contribute to
 * that node; so does this kernel.  There is no softening.
 *
 * Precision.  Everything is double precision unless the file is compiled with
 * -DCFIT_SINGLE.  Then the m != 0 terms are evaluated in single precision:
 * the geometry (u, x, y = 1 - x, the choice of branch) and the m = 0 term stay
 * in double, the functions F_m with m >= 1 and the products with the particle
 * weights are single, added up in single over CFIT_BLOCK particles at a time
 * and in double beyond that.  The continued fractions are then evaluated as
 * the rational functions of y = 1 - x that they are (see cfit_hypergeom_f):
 * level by level they would lose most of the digits of a float.
 *
 * -DCFIT_DERIVS adds dPhi/dR and dPhi/dz (three sums per harmonic instead of
 * one), as computePotentialCoefsFromParticles does with useDerivs = true.
 *
 * Compiled WITHOUT --use_fast_math: the NaN and infinity tests above are
 * relied upon.
 */

#include <math.h>

#define CFIT_MCAP 12        /* largest |m| of the approximations */

#ifdef CFIT_DERIVS
#define CFIT_NQ 3           /* Phi, dPhi/dR, dPhi/dz */
#else
#define CFIT_NQ 1
#endif

#ifdef CFIT_SINGLE
typedef float real;
#define CFIT_BLOCK 64       /* particles summed in single precision at a time */
#else
typedef double real;
#endif

#define CFIT_1_PI 0.31830988618379067154     /* 1 / pi */

// ---------------------------------------------------------------------------
// tables of math_specfunc.cpp
// ---------------------------------------------------------------------------

static __device__ const double CFIT_HYPERGEOM_0[CFIT_MCAP + 1][9] = {
    {0.4529874071816636, -2.692539697590362, -6.480598406507461, -3.860216328610213,
     -2.609146033646615, -0.1909432553353492, -1.460299624021841, -0.01541563568408259,
     -1.115369096436195},
    {0.08938502676040028, -2.525406068615592, -3.802041706399501, -2.691157667804647,
     -2.741391856196645, -0.1823978151361306, -1.467764617695739, -0.01514303374682610,
     -1.116215391130251},
    {-0.01069787527041158, -1.537005620596391, -1.697345768635404, -0.3378529865322015,
     -1.983063657443297, -0.09488668216801367, -1.362931464322307, -0.00940689438170889,
     -1.093693723592968},
    {-0.01711490718455377, -0.6009550456991466, 3.394854752517220, 36.72266736665577,
     -9.201204857656629, 0.01516766397285159, -1.228118125014300, -0.005976086542472318,
     -1.080099304233194},
    {-0.02749247751103787, -0.3072229139612030, 5.687071537359105, 55.96560640229840,
     -9.348637781981967, 0.0007050923061239599, -1.068784792886700, 0.0006587322854650128,
     0.1314557788692205},
    {0.006592755012603758, 0.1271086283761586, -20.85294538326066, 368.2891340792655,
     17.55960611497124, 0.01287836941499270, -2.119217276127404, 0.005841336094937430,
     -1.041259452130866},
    {0.02415357420175733, 0.2760551779728967, -8.304528092063684, 49.00778641555581,
     5.706942819375404, 0.0000135380497674, -1.077581157358874, 0.01898377989044321,
     -0.8802786435315881},
    {-0.4755438570635217, -15.23176265534132, -26.14525965096805, 22.72480434937186,
     -3.726962896593618, 12.26068097538548, 2.374616974037387, -0.00001072561873862000,
     -0.9939982148579712},
    {-0.01778950682637795, -0.1621708071527029, -6.722812444954199, -3.605415274607454,
     42.56877984182697, 1763.410384466364, -40.89722407762218, 4.04152404e-8,
     -0.9643299106460461},
    {-0.01640040314046018, -0.1567441655078544, -6.696210685394554, 5.878476915868881,
     -15.59083749781898, 297.2840667256496, 18.02878411264815, -1.6468589e-9,
     -0.9155934138921334},
    {-0.04537030719843308, -0.3438471580930914, -5.110748703261416, 4.979640874599663,
     -4.697175985956599, 33.93946493242602, 5.914298150113606, 9.7752486955e-9,
     0.01489956391058121},
    {0.2560046720818122, 3.738379858847606, -10.25803052150991, 11.73970408392119,
     -1.965832605102681, 0.3053195680701161, -35.13200601587556, 1238.732680559852,
     35.14765318693473},
    {0.01532856961552287, 0.1296876459958492, -5.869778335825212, 4.144607847312670,
     -1.999697044584623, -29.36865667344516, 5.786781200597918, 63.58059663540046,
     -3.806468298143671}
};

static __device__ const double CFIT_HYPERGEOM_I[CFIT_MCAP + 1][9] = {
    {0.6265483823527411, -0.8488996006421011, -2.430767712870059, -0.2216645603123820,
     -1.377915333154397, -0.01067779281977426, -1.106258117483859, -0.0008017018734870802,
     -1.025715949003203},
    {0.2556745290319481, -1.302202831061045, -1.856484357772605, -0.1506639551665747,
     -1.365766354550209, -0.008801806475184472, -1.097860353907581, -0.0006463098611572502,
     -1.023023211337991},
    {0.06793076058208223, -1.259938656832443, -1.383753616440758, -0.04811851897121551,
     -1.252578275690214, -0.004438147879886131, -1.071030099270125, -0.0003371916228163400,
     -1.016826439397124},
    {-0.1438872110578193, -1.318526106712988, -1.165709435421967, -0.01078909626071359,
     -1.140430116301888, -0.001811274363462059, -1.048091679713478, -0.0001577543940147300,
     -1.011553061701041},
    {-0.5623160680982770, -1.576021970674381, -1.076471896362168, -0.001780342522184680,
     -1.062427091799673, 0.004018205261775791, -0.6514030690056149, 0.005561736279330680,
     -1.027642872383092},
    {-9.162872732083632, 42.14305648246658, 5.624924575599729, 2.272916747830027,
     -1.389775678893547, -0.00073079680223201, -1.034210205811073, -0.00008747485028171,
     -1.0085136703608},
    {0.2017739963700901, 0.5462246106199197, -5.109468125375064, 14.41419452992633,
     2.502624381778485, -0.00006809974429250000, -1.030883958557467, -0.00008191929998314000,
     -1.008456613288245},
    {0.3185170028368671, 0.8886260784862031, -3.580049820836553, 5.651162454123797,
     1.186628617227599, -0.00003820523068187999, -1.023368519956452, -0.00004924296499382999,
     -1.006649542714069},
    {0.5045523625514224, 1.485758862452970, -2.752242779713227, 2.595936432732558,
     0.4785798705675604, -0.00002433498096823000, -1.019227289991061, -0.00003585972755994999,
     -1.005789911366520},
    {1.398160625476730, 2.954532545810714, -2.136522020336696, 1.061026744232020,
     -0.06909753819383704, -0.00001821885545569000, -1.015887980712423, -0.00002582418432982,
     -1.004995632391522},
    {3.620215546579624, 5.686835654840336, -1.799598166133843, 0.5134745736144935,
     -0.3602442057709179, -0.00001410577594344001, -1.013913058391083, -0.00002176004393978001,
     -1.004725750313438},
    {8.776955057607215, 10.69299243000038, -1.596330222811836, 0.2810073271616607,
     -0.5309379037693800, -0.00001164458682589000, -1.013280572890286, -0.00002307480563412999,
     -1.005031422945444},
    {20.02358305143908, 19.69122956965990, -1.465053947210626, 0.1693355984048097,
     -0.6378402328091336, -0.00001088292906364000, -1.014557343074211, -0.00003173874282459000,
     -1.005763792645454}
};

static __device__ const double CFIT_HYPERGEOM_1[CFIT_MCAP + 1][10] = {
    {0.9360775742346216, -0.2250790790392765, 0.0348401207694437, -0.0422023273198643,
     0.0104808433089421, -0.0230793977530508, 0.0049617494377955, -0.0158670859552224,
     0.0028807359141383, -0.0120862568799546},
    {0.1430450323100617, -0.9003163161571056, 0.02156517827104491, -0.8440465463972865,
     0.008039995073102123, -0.8308583191098289, 0.004137595481807615, -0.8250884696715662,
     0.002509932082129108, -0.8218654678369117},
    {-2.819671260176213, -2.400843509752283, -2.866871055726074, -5.251845177583119,
     -2.875549627231282, -8.123948009073887, -2.878479952408139, -11.00117959562089,
     -2.879798366033066, -13.88039456791229},
    {-11.3768305631473, -5.76202442340548, -22.46842570169623, -22.68797116715908,
     -33.54140985134508, -50.69343557662106, -44.61066123524255, -89.76962550026647,
     -55.67872510000488, -139.914377244556},
    {-33.53009359531525, -13.17034153921252, -110.3361852693207, -81.49148827387747,
     -230.4962906372769, -248.2943783344704, -394.0183070924650, -556.9380847363468,
     -600.9038975602715, -1050.785527061154},
    {-87.51906383078700, -29.26742564269449, -434.6509534806616, -261.5776166815820,
     -1212.744309671997, -1042.223316465678, -2593.120194540037, -2887.827106040317,
     -4747.096184506519, -6486.330413957741},
    {-214.1711215952598, -63.85620140224254, -1500.709045078266, -778.2474545898310,
     -5397.230112323440, -3927.717622383053, -14120.94007905760, -13174.21952507649,
     -30568.64501900970, -34736.71163838528},
    {-503.6105492173122, -137.5364337894455, -4742.610771427904, -2191.986913519288,
     -21381.51289794725, -13665.66841397181, -67219.94462809997, -54567.77318079023,
     -169894.9790469529, -166900.6500021825},
    {-1152.612120663817, -293.4110587508170, -14062.58521759393, -5923.235748532118,
     -77715.55133278912, -44701.91978970333, -289167.5872258646, -209540.2490142344,
     -843996.0107326956, -735846.4213429555},
    {-2587.023565073958, -621.3410655899655, -39737.92516363194, -15494.69282314976,
     -264294.3690284689, -139210.1308329862, -1149012.999729593, -756955.0864043624,
     -3836087.008386949, -3024863.489811182},
    {-5721.752022023828, -1308.086453873611, -108138.6205048347, -39487.85982630963,
     -852386.5359668258, -416473.5216056094, -4282240.812990009, -2600067.332801687,
     -16217451.44075212, -11730772.53666386},
    {-12510.48091662534, -2740.752570020901, -285492.8478112217, -98495.79548512613,
     -2632527.346250018, -1205034.497888340, -15137019.29939817, -8560765.912081749,
     -64550174.40362200, -43305436.93806978},
    {-27103.58303477956, -5719.831450478403, -735179.4395018670, -241305.3893170576,
     -7842282.258628712, -3389586.640563044, -51179318.48413728, -27187309.51284942,
     -244144745.5117011, -153247217.2931317}
};

static __device__ const double CFIT_Q_PREFACTOR[CFIT_MCAP + 1] = {
    2.221441469079183, 0.5553603672697958, 0.2082601377261734, 0.08677505738590559, 0.03796408760633369,
    0.01708383942285016, 0.007830093068806324, 0.003635400353374365, 0.001704093915644234, 0.0008047110157208882,
    0.0003822377324674218, 0.0001824316450412695, 0.0000874151632489416
};

static __device__ const double CFIT_X_THRESHOLD1[CFIT_MCAP + 1] = {
    0.94, 0.956, 0.968, 0.98, 0.98,
    0.983, 0.987, 0.989, 0.99, 0.992,
    0.992, 0.9928, 0.993
};

static __device__ const double CFIT_X_THRESHOLD0[CFIT_MCAP + 1] = {
    0.72, 0.72, 0.80, 0.80, 0.83,
    0.86, 0.85, 0.88, 0.88, 0.88,
    0.885, 0.90, 0.91
};

// ---------------------------------------------------------------------------
// the hypergeometric function of legendreQ
// ---------------------------------------------------------------------------

/* hypergeom_m of math_specfunc.cpp: F_m(x) and, with CFIT_DERIVS, dF_m/dx */
static __device__ __forceinline__ double cfit_hypergeom(const int m, const double x
#ifdef CFIT_DERIVS
    , double* deriv
#endif
    )
{
    if (x < CFIT_X_THRESHOLD1[m]) {
        const double* A = x < CFIT_X_THRESHOLD0[m] ? CFIT_HYPERGEOM_0[m] : CFIT_HYPERGEOM_I[m];
        const double xA8 = x + A[8];
        const double xA6 = x + A[6] + A[7] / xA8;
        const double xA4 = x + A[4] + A[5] / xA6;
        const double xA2 = x + A[2] + A[3] / xA4;
#ifdef CFIT_DERIVS
        *deriv = -A[1] / (xA2 * xA2) * (1 - A[3] / (xA4 * xA4) *
            (1 - A[5] / (xA6 * xA6) * (1 - A[7] / (xA8 * xA8))));
#endif
        return A[0] + A[1] / xA2;
    }
    const double* A = CFIT_HYPERGEOM_1[m];
    const double y = 1 - x, y2 = y * y, z = log(y);
#ifdef CFIT_DERIVS
    *deriv = -A[1] / y - (A[2] + A[3] + A[3] * z) - (2 * A[4] + A[5] + 2 * A[5] * z) * y -
        (3 * A[6] + A[7] + 3 * A[7] * z + (4 * A[8] + A[9] + 4 * A[9] * z) * y) * y2;
#endif
    return A[0] + A[1] * z + (A[2] + A[3] * z) * y +
        (A[4] + A[5] * z + (A[6] + A[7] * z) * y + (A[8] + A[9] * z) * y2) * y2;
}

#ifdef CFIT_SINGLE
/*
 * The same function in single precision, from the tables the host prepares
 * (_single_tables of _fit_cylspline.py; CFIT_FROW floats per order m):
 *     [0..11]   HYPERGEOM_0[m] as a rational function of y = 1 - x:
 *               N[0..4], D[0..4] (lowest order first), r, delta, with
 *               F = N(y) (y - r + delta) / (D(y) (y - r))
 *     [12..23]  HYPERGEOM_I[m], likewise
 *     [24..33]  HYPERGEOM_1[m]
 *     [34]      Q_PREFACTOR[m]
 * The continued fraction itself loses up to five of the seven digits of a
 * float for m >= 4 (its levels cancel); the rational function is the same
 * function and keeps them all.  (y - r + delta) / (y - r) is a zero and a
 * pole of the fraction that nearly cancel just outside the interval; it is 1
 * (r = -1, delta = 0) for most orders.
 * `branch` (0, 1, 2 as listed at the top of the file) was chosen in double;
 * y = 1 - x was formed in double, ly = ln(y) is only read for branch 2.
 */
#define CFIT_FROW 35

static __device__ __forceinline__ float cfit_hypergeom_f(
    const float* __restrict__ T, const int branch, const float y, const float ly
#ifdef CFIT_DERIVS
    , float* deriv
#endif
    )
{
    if (branch < 2) {
        const float* A = T + 12 * branch;
        const float N = A[0] + y * (A[1] + y * (A[2] + y * (A[3] + y * A[4])));
        const float D = A[5] + y * (A[6] + y * (A[7] + y * (A[8] + y * A[9])));
        const float yr = y - A[10], yd = yr + A[11];
        const float q = 1.0f / (D * yr);
#ifdef CFIT_DERIVS
        const float dN = A[1] + y * (2 * A[2] + y * (3 * A[3] + y * (4 * A[4])));
        const float dD = A[6] + y * (2 * A[7] + y * (3 * A[8] + y * (4 * A[9])));
        *deriv = ((N * dD - dN * D) * yd + N * D * (A[11] / yr)) * (q / D);     // dF/dx = -dF/dy
#endif
        return N * yd * q;
    }
    const float* A = T + 24;
    const float y2 = y * y, z = ly;
#ifdef CFIT_DERIVS
    *deriv = -A[1] / y - (A[2] + A[3] + A[3] * z) - (2 * A[4] + A[5] + 2 * A[5] * z) * y -
        (3 * A[6] + A[7] + 3 * A[7] * z + (4 * A[8] + A[9] + 4 * A[9] * z) * y) * y2;
#endif
    return A[0] + A[1] * z + (A[2] + A[3] * z) * y +
        (A[4] + A[5] * z + (A[6] + A[7] * z) * y + (A[8] + A[9] * z) * y2) * y2;
}
#endif

// ---------------------------------------------------------------------------
// squared radii of the massive particles (for the automatic grid), and flags
// ---------------------------------------------------------------------------

/*
 * flag[i]:  0  used in the sums
 *           1  no mass (ignored)
 *           2  mass not finite
 *           3  massive particle at R = z = 0
 *           4  massive particle with a non-finite position
 *           5  outside the grid, R > Rmax or |z| > zmax (ignored, as in Agama)
 * r2_out (may be null): R^2 + z^2 with R = sqrt(x^2 + y^2), whose square root
 * is the r of Agama's chooseGridRadii to the last bit; +inf for the particles
 * that take no part in the choice of the grid (flags 1 to 4).
 */
extern "C" __global__ void cfit_classify(
    const double* __restrict__ xyz, const double* __restrict__ mass, const long long N,
    const double Rmax, const double zmax,
    unsigned char* __restrict__ flag, double* __restrict__ r2_out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double w = mass[i];
    const double x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    const double R = sqrt(x * x + y * y);
    unsigned char f = 0;
    if (w == 0.0)                         f = 1;
    else if (!isfinite(w))                f = 2;
    else if (!isfinite(R) || !isfinite(z)) f = 4;
    else if (R == 0.0 && z == 0.0)        f = 3;
    else if (R > Rmax || fabs(z) > zmax)  f = 5;
    flag[i] = f;
    if (r2_out) r2_out[i] = (f == 0 || f == 5) ? R * R + z * z : INFINITY;
}

// ---------------------------------------------------------------------------
// what the sums need of every particle (computeAzimuthalHarmonicsFromParticles)
// ---------------------------------------------------------------------------

/*
 * One thread per used particle j = 0 .. n-1, original index idx[j].
 *   geom[3 j .. 3 j + 2] = R, z, mass
 *   hw[nc j + c]         = mass * 2 cos(m phi) for hm[c] = m > 0,
 *                          mass * 2 sin(|m| phi) for hm[c] = m < 0
 * The multiple angles come from the recurrence of math::trigMultiAngle.
 * With CFIT_SINGLE the weights are stored in units of `wunit`.
 */
extern "C" __global__ void cfit_pack(
    const double* __restrict__ xyz, const double* __restrict__ mass,
    const long long* __restrict__ idx, const long long n,
    const int* __restrict__ hm, const int nc, const int mmax, const double wunit,
    double* __restrict__ geom, real* __restrict__ hw)
{
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const long long p = idx[j];
    const double x = xyz[3 * p], y = xyz[3 * p + 1], z = xyz[3 * p + 2], w = mass[p];
    geom[3 * j]     = sqrt(x * x + y * y);
    geom[3 * j + 1] = z;
    geom[3 * j + 2] = w;
    if (nc == 0) return;
    const double phi = atan2(y, x);
    double c[CFIT_MCAP], s[CFIT_MCAP];
    double sinphi, cosphi, alpha, beta, sinphi1 = 0.0, cosphi1 = 1.0;
    sincos(phi, &sinphi, &cosphi);
    sincos(phi / 2, &alpha, &beta);
    alpha *= alpha * 2;
    beta = sinphi;
    for (int k = 0; k < mmax; k++) {
        cosphi = cosphi1 - (alpha * cosphi1 + beta * sinphi1);
        sinphi = sinphi1 - (alpha * sinphi1 - beta * cosphi1);
        c[k] = cosphi;
        s[k] = sinphi;
        cosphi1 = cosphi;
        sinphi1 = sinphi;
    }
    for (int k = 0; k < nc; k++) {
        const int m = hm[k];
        const double v = w * (m > 0 ? 2 * c[m - 1] : 2 * s[-m - 1]);
#ifdef CFIT_SINGLE
        hw[j * nc + k] = (real)(v / wunit);
#else
        hw[j * nc + k] = v;
#endif
    }
}

// ---------------------------------------------------------------------------
// the sums (computePotentialCoefsFromParticles)
// ---------------------------------------------------------------------------

/*
 * Thread t handles lane (t % lanes) of node (t / lanes).
 *
 * node[2 k], node[2 k + 1] = R0, z0 of node k.
 * `zsym`: the grid covers z >= 0 only and every particle is also taken at -z
 * (the caller halves the sums).  At z0 = 0 the two images contribute the same
 * to Phi and dPhi/dR and opposite amounts to dPhi/dz, so the particle is taken
 * once, the sums are doubled, and dPhi/dz is left at zero.
 *
 * Orders: mlist[0 .. nm-1] are the |m| to evaluate, increasing; mlist[0] = 0
 * always.  For j >= 1, ccol[j] and scol[j] are the columns of hw that hold the
 * cos and sin weights of that order, or -1.
 *
 * Output row of a thread (doubles), CFIT_NQ * (1 + nc) long:
 *     out[q * (1 + nc)]           sum of mass * g_q over the lane, m = 0
 *     out[q * (1 + nc) + 1 + c]   sum of hw[c] * g_q
 * with q = 0 for Phi, and with CFIT_DERIVS 1 for dPhi/dR and 2 for dPhi/dz;
 * g_q is minus the quantity of computePotentialHarmonicAtPoint per unit
 * weight, so the caller negates the sums.
 *
 * ftab: the single-precision tables read by cfit_hypergeom_f (CFIT_SINGLE).
 */
extern "C" __global__ void cfit_nodes(
    const double* __restrict__ geom, const real* __restrict__ hw, const long long n,
    const double* __restrict__ node, const int n_nodes, const int lanes, const int zsym,
    const int* __restrict__ mlist, const int* __restrict__ ccol, const int* __restrict__ scol,
    const int nm, const int nc, const double wunit, const float* __restrict__ ftab,
    double* __restrict__ out)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int k = (int)(t / lanes);
    if (k >= n_nodes) return;
    const int lane = (int)(t - (long long)k * lanes);
    const double R0 = node[2 * k], z0 = node[2 * k + 1];
    const int ncol = 1 + nc;
    const int nrep = (zsym && z0 != 0.0) ? 2 : 1;
#ifdef CFIT_DERIVS
    const bool zmid = zsym && z0 == 0.0;
    const double iR0 = 1 / R0;
#endif

    int ml[CFIT_MCAP + 1], cc[CFIT_MCAP + 1], sc[CFIT_MCAP + 1];
    for (int j = 0; j < nm; j++) { ml[j] = mlist[j]; cc[j] = ccol[j]; sc[j] = scol[j]; }

    double a0[CFIT_NQ];                         // m = 0, always double
    real acc[CFIT_NQ * 2 * CFIT_MCAP];          // the other harmonics, [q * nc + column]
    for (int q = 0; q < CFIT_NQ; q++) a0[q] = 0.0;
    for (int j = 0; j < CFIT_NQ * nc; j++) acc[j] = 0;
#ifdef CFIT_SINGLE
    double tot[CFIT_NQ * 2 * CFIT_MCAP];        // totals of the finished blocks
    for (int j = 0; j < CFIT_NQ * nc; j++) tot[j] = 0.0;
    int in_block = 0;
#endif

    for (long long p = lane; p < n; p += lanes) {
        const double R = geom[3 * p], z = geom[3 * p + 1], w0 = geom[3 * p + 2];
        const real* w = hw + p * nc;
        for (int rep = 0; rep < nrep; rep++) {
            const double dz = z0 - (rep ? -z : z);
            const double t2 = R * R + R0 * R0 + dz * dz;
            if (!(R > 0.0 && R0 > 0.0)) {
                // on the z axis only m = 0 survives: a point mass seen from a distance
                // sqrt(t2).  A particle on the node itself gives infinity, which the
                // caller reports (Agama fails there, too).
                const double s = 1 / sqrt(t2);
                a0[0] += w0 * s;
#ifdef CFIT_DERIVS
                if (!zmid) a0[2] -= w0 * (s * dz / t2);
#endif
                continue;
            }
            const double RR0 = R * R0;
            const double u  = t2 / (2 * RR0);
            const double x  = 1 / (u * u);
            const double iu = x * u;                            // 1 / u
            // sq / sqrt(u), with sq = 1 / (pi sqrt(R R0)) of computePotentialHarmonicAtPoint
            const double base = CFIT_1_PI * rsqrt(RR0 * u);
#ifdef CFIT_DERIVS
            // dPhi/dR:  dQ / R - (Q / 2 + u dQ) / R0 = dQ (1 / R - u / R0) - Q / (2 R0)
            const double cR = 1 / R - u * iR0;
            const double cz = zmid ? 0.0 : dz / RR0;
#endif

            // ---- m = 0, double precision ----
            {
                const double pre = CFIT_Q_PREFACTOR[0] * base;
#ifdef CFIT_DERIVS
                double dF;
                const double g  = pre * cfit_hypergeom(0, x, &dF);       // sq * Q
                const double dg = (-0.5 * g - 2 * pre * dF * x) * iu;    // sq * dQ/du
                if (isfinite(g + dg)) {
                    a0[0] += w0 * g;
                    a0[1] += w0 * (dg * cR - 0.5 * g * iR0);
                    a0[2] += w0 * (dg * cz);
                }
#else
                const double g = pre * cfit_hypergeom(0, x);
                if (isfinite(g)) a0[0] += w0 * g;
#endif
            }
            if (nm == 1) continue;

            // ---- m >= 1 ----
#ifdef CFIT_SINGLE
            const float y = (float)(1 - x), ly = logf(y);
            const float basef = (float)base, iuf = (float)iu;
#ifdef CFIT_DERIVS
            const float xf = (float)x, cRf = (float)cR, czf = (float)cz, iR0f = (float)iR0;
#endif
            float ium = 1.0f;
            for (int j = 1, mm = 0; j < nm; j++) {
                const int m = ml[j];
                for (; mm < m; mm++) ium *= iuf;
                const float* T = ftab + CFIT_FROW * m;
                const int branch = x < CFIT_X_THRESHOLD1[m] ? (x < CFIT_X_THRESHOLD0[m] ? 0 : 1) : 2;
                const float pre = T[CFIT_FROW - 1] * ium * basef;
#ifdef CFIT_DERIVS
                float dF;
                const float g  = pre * cfit_hypergeom_f(T, branch, y, ly, &dF);
                const float dg = (-(m + 0.5f) * g - 2 * pre * dF * xf) * iuf;
                if (!isfinite(g + dg)) continue;
                const float g1 = dg * cRf - 0.5f * g * iR0f, g2 = dg * czf;
#else
                const float g = pre * cfit_hypergeom_f(T, branch, y, ly);
                if (!isfinite(g)) continue;
#endif
#else
            double ium = 1.0;
            for (int j = 1, mm = 0; j < nm; j++) {
                const int m = ml[j];
                for (; mm < m; mm++) ium *= iu;
                const double pre = CFIT_Q_PREFACTOR[m] * ium * base;
#ifdef CFIT_DERIVS
                double dF;
                const double g  = pre * cfit_hypergeom(m, x, &dF);
                const double dg = (-(m + 0.5) * g - 2 * pre * dF * x) * iu;
                if (!isfinite(g + dg)) continue;
                const double g1 = dg * cR - 0.5 * g * iR0, g2 = dg * cz;
#else
                const double g = pre * cfit_hypergeom(m, x);
                if (!isfinite(g)) continue;
#endif
#endif
                const int c = cc[j], s = sc[j];
                if (c >= 0) {
                    const real wv = w[c];
                    acc[c] += wv * g;
#ifdef CFIT_DERIVS
                    acc[nc + c] += wv * g1;
                    acc[2 * nc + c] += wv * g2;
#endif
                }
                if (s >= 0) {
                    const real wv = w[s];
                    acc[s] += wv * g;
#ifdef CFIT_DERIVS
                    acc[nc + s] += wv * g1;
                    acc[2 * nc + s] += wv * g2;
#endif
                }
            }
        }
#ifdef CFIT_SINGLE
        if (++in_block == CFIT_BLOCK) {
            for (int j = 0; j < CFIT_NQ * nc; j++) { tot[j] += (double)acc[j]; acc[j] = 0; }
            in_block = 0;
        }
#endif
    }

    // at z0 = 0 every particle stood for itself and for its image
    const double images = (zsym && z0 == 0.0) ? 2.0 : 1.0;
    double* row = out + t * (long long)(CFIT_NQ * ncol);
    for (int q = 0; q < CFIT_NQ; q++) {
        row[q * ncol] = images * a0[q];
        for (int c = 0; c < nc; c++)
#ifdef CFIT_SINGLE
            row[q * ncol + 1 + c] = images * (tot[q * nc + c] + (double)acc[q * nc + c]) * wunit;
#else
            row[q * ncol + 1 + c] = images * acc[q * nc + c];
#endif
    }
}
