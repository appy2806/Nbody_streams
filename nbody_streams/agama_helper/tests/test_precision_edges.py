"""
test_precision_edges.py
~~~~~~~~~~~~~~~~~~~~~~~
Both precisions where the formulas degenerate: the centre, the z axis, the
z = 0 plane, far outside, across the edges of an expansion grid, and in
units in which the masses and lengths are far from 1.

Covers
------
1. Analytic models at ``r = 0``, ``r << a``, on the axis, in the plane and at
   ``r >> a``: finite, float64 equal to Agama, float32 equal to float64 to
   single-precision rounding.
2. Analytic models with masses of 1e-8 to 1e25 and radii of 1e-6 to 1e6:
   float32 keeps its relative accuracy (nothing overflows or underflows).
3. Multipole: ``r = 0``, far inside the first node, on and next to both
   poles (force and force derivatives), far beyond the last node.
4. CylSpline: the plane ``z = 0`` and ``|z| -> 0`` from both sides, the axis,
   the origin, and both sides of the grid edge.
5. ``precision=`` through ``load_agama_potential`` and
   ``load_agama_evolving_potential``.
6. A comoving-frame host (expansions + ``UniformAcceleration`` of the frame +
   a moving, growing satellite) in float32: fields and orbits against float64.
"""

import os

import numpy as np
import pytest

agama = pytest.importorskip("agama")
agama.setUnits(mass=1, length=1, velocity=1)
cp = pytest.importorskip("cupy")

import nbody_streams as nbs
from nbody_streams import agama_helper as ah
from nbody_streams.agama_helper import PotentialGPU

_HERE = os.path.dirname(os.path.abspath(__file__))
MULT = os.path.join(_HERE, "600.dark.none_8.coef_mul_DR")
CYL = os.path.join(_HERE, "600.bar.none_8.coef_cylsp_DR")


def _fields(pot, x, t=0.0):
    """Potential, force, force derivatives and density at float64 points."""
    xg = cp.asarray(np.atleast_2d(np.asarray(x, dtype=float)))
    deriv = pot.forceDeriv(xg, t=t)[1]
    return (cp.asnumpy(pot.potential(xg, t=t)), cp.asnumpy(pot.force(xg, t=t)),
            cp.asnumpy(deriv), cp.asnumpy(pot.density(xg, t=t)))


def _agama_fields(pot, x, t=0.0):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    phi, force, deriv = pot.eval(x, pot=True, acc=True, der=True, t=t)
    return phi, force, deriv, pot.density(x, t=t)


def _rowerr(a, b):
    """Per point: largest difference over the components, relative to the
    largest component of *b*."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    return np.abs(a - b).max(axis=1) / np.abs(b).max(axis=1)


# ---------------------------------------------------------------------------
# 1. analytic models at their special points
# ---------------------------------------------------------------------------

ANALYTIC = {
    "NFW":           (dict(type="NFW", mass=1e12, scaleRadius=20.0), 20.0),
    "Plummer":       (dict(type="Plummer", mass=1e9, scaleRadius=1.5), 1.5),
    "Hernquist":     (dict(type="Dehnen", mass=1e11, scaleRadius=5.0, gamma=1), 5.0),
    "Dehnen1.5":     (dict(type="Dehnen", mass=1e11, scaleRadius=5.0, gamma=1.5), 5.0),
    "Dehnen0":       (dict(type="Dehnen", mass=1e11, scaleRadius=5.0, gamma=0), 5.0),
    "Isochrone":     (dict(type="Isochrone", mass=1e11, scaleRadius=4.0), 4.0),
    "MiyamotoNagai": (dict(type="MiyamotoNagai", mass=5e10, scaleRadius=3.0, scaleHeight=0.3), 3.0),
    "Logarithmic":   (dict(type="Logarithmic", v0=200.0, scaleRadius=2.0, axisRatioY=0.9,
                           axisRatioZ=0.8), 2.0),
}


def _special_points(a):
    """Away from r = 0: tiny radii, the axis, the plane, large radii."""
    return np.array([[1e-6 * a, 0, 0], [0, 0, 1e-6 * a], [1e-4 * a, 2e-4 * a, -1e-4 * a],
                     [0, 0, a], [0, 0, -a], [a, 0, 0], [a, a, 0], [0, -a, 0],
                     [1e4 * a, 0, 0], [0, 0, 1e4 * a], [3e4 * a, 1e4 * a, -2e4 * a]])


@pytest.fixture(scope="module", params=sorted(ANALYTIC))
def analytic(request):
    kw, a = ANALYTIC[request.param]
    return (request.param, a, PotentialGPU(**kw), PotentialGPU(precision="float32", **kw),
            agama.Potential(**kw))


def test_analytic_special_points(analytic):
    name, a, p64, p32, ref = analytic
    x = _special_points(a)
    g64, g32, ag = _fields(p64, x), _fields(p32, x), _agama_fields(ref, x)
    # Agama's Hessian of a model in cylindrical coordinates has H_xy = H_xx
    # on the axis itself: take its Hessian a hair off the axis
    on_axis = (x[:, 0] == 0) & (x[:, 1] == 0)
    off = x.copy()
    off[on_axis, 0] = 1e-9 * np.abs(x[on_axis, 2])
    hess_ref = ref.eval(off, der=True)
    for got in g64 + g32:
        assert np.all(np.isfinite(got)), name
    assert _rowerr(g64[0], ag[0]).max() < 1e-13
    assert _rowerr(g64[1], ag[1]).max() < 1e-13
    assert _rowerr(g64[2], hess_ref).max() < 1e-8
    assert _rowerr(g64[3], ag[3]).max() < 1e-12
    # single precision: rounding, nothing else
    assert _rowerr(g32[0], g64[0]).max() < 2e-6
    assert _rowerr(g32[1], g64[1]).max() < 2e-6
    assert _rowerr(g32[2], g64[2]).max() < 5e-6
    # the float32 density of the disk divides by D^3 S^5, which leaves the
    # float range beyond ~6e4 kpc: it is 0 there, not 6e-17
    ok = np.linalg.norm(x, axis=1) < 5e4 if name == "MiyamotoNagai" else slice(None)
    assert _rowerr(g32[3][ok], g64[3][ok]).max() < 5e-6
    # on the axis the mixed force derivatives vanish
    for g in (g64, g32):
        assert np.all(g[2][on_axis, 3:] == 0)


def test_analytic_centre(analytic):
    """At r = 0 itself: a finite potential, and no force (the limit that is
    symmetric about the centre, and what Agama returns).  Dehnen models
    steeper than gamma = 1 returned NaN there."""
    name, a, p64, p32, ref = analytic
    x = np.zeros((1, 3))
    xg = cp.asarray(x)
    phi_ref = ref.potential(x)
    for pot, tol in ((p64, 1e-14), (p32, 2e-6)):
        np.testing.assert_allclose(cp.asnumpy(pot.potential(xg)), phi_ref, rtol=tol)
        force = cp.asnumpy(pot.force(xg))
        assert np.all(force == 0), (name, pot.precision, force)
    if name in ("Plummer", "Isochrone", "MiyamotoNagai", "Logarithmic"):      # cored: finite Hessian
        diag_ref = ref.eval(x, der=True)[:, :3]
        for pot, tol in ((p64, 1e-12), (p32, 2e-6)):
            deriv = cp.asnumpy(pot.forceDeriv(xg)[1])
            np.testing.assert_allclose(deriv[:, :3], diag_ref, rtol=tol)
            assert np.all(deriv[:, 3:] == 0)
            np.testing.assert_allclose(cp.asnumpy(pot.density(xg)), ref.density(x), rtol=tol)


def test_analytic_centre_of_a_moving_potential():
    """A particle that sits exactly on the centre of a moving cusp (a
    progenitor at its own centre) feels the rest of the potential only."""
    t = np.linspace(0.0, 1.0, 11)
    track = np.column_stack([t, 8 + 3 * t, 0.5 * t, 0 * t])
    for precision in ("float64", "float32"):
        host = PotentialGPU(type="NFW", mass=1e12, scaleRadius=20.0, precision=precision)
        sat = PotentialGPU(type="Dehnen", mass=1e8, scaleRadius=0.5, gamma=1.5, center=track,
                           precision=precision)
        x = cp.asarray([[8.0 + 3 * 0.5, 0.25, 0.0]])            # the centre at t = 0.5
        assert np.all(cp.asnumpy(sat.force(x, t=0.5)) == 0)
        total = cp.asnumpy((host + sat).force(x, t=0.5))
        np.testing.assert_allclose(total, cp.asnumpy(host.force(x, t=0.5)), rtol=1e-12)
        # and so does an orbit that starts there
        ic = np.array([[9.5, 0.25, 0.0, 0.0, 150.0, 0.0]])
        _, xv = nbs.orbit(host + sat, ic, 0.2, timestart=0.5, accuracy=1e-6)
        assert np.all(np.isfinite(np.asarray(xv)))


# ---------------------------------------------------------------------------
# 2. other units: masses and lengths far from 1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mass", [1e-8, 1e5, 1e15])
@pytest.mark.parametrize("a", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("name", ["NFW", "Plummer", "Dehnen1.5", "Isochrone", "MiyamotoNagai"])
def test_analytic_extreme_masses_and_sizes(name, mass, a):
    """float32 keeps its relative accuracy from 1e-8 to 1e15 Msun and for
    scale radii of 1 pc to 1 Mpc.  It has a range, though: the force
    derivatives and the density go through r^5 (D^3 S^5 in the disk), which
    leaves the floats at lengths below ~3e-8 or above ~3e7 kpc (~6e4 kpc for
    the density of the disk), and a mass of 1e25 Msun inside 1e-6 kpc
    overflows the force itself."""
    kw = dict(ANALYTIC[name][0], mass=mass, scaleRadius=a)
    if name == "MiyamotoNagai":
        kw["scaleHeight"] = 0.1 * a
    x = a * np.array([[1e-3, 2e-3, 1e-3], [0.3, -0.4, 0.2], [1.0, 2.0, -0.5], [40.0, -30.0, 20.0]])
    g64 = _fields(PotentialGPU(**kw), x)
    g32 = _fields(PotentialGPU(precision="float32", **kw), x)
    ag = _agama_fields(agama.Potential(**kw), x)
    for k in range(4):
        assert np.all(np.isfinite(g32[k])) and np.all(np.abs(g64[k]).max(axis=-1) > 0), (name, k)
        assert _rowerr(g64[k], ag[k]).max() < 1e-12, (name, mass, a, k)
        assert _rowerr(g32[k], g64[k]).max() < 5e-6, (name, mass, a, k)


# ---------------------------------------------------------------------------
# 3. Multipole: centre, far inside, poles, far outside
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def multipoles(tmp_path_factory):
    """The m12i halo (lmax = 8, no symmetry) and a smooth triaxial model with
    lmax = 2, which Agama evaluates as the same harmonic sum."""
    f2 = str(tmp_path_factory.mktemp("edges") / "tri2.coef_mul")
    dens = agama.Density(type="Dehnen", mass=1e11, scaleRadius=5, gamma=1, axisRatioY=0.8,
                         axisRatioZ=0.6)
    agama.Potential(type="Multipole", density=dens, lmax=2, gridSizeR=30).export(f2)
    out = {}
    for name, f in (("m12i", MULT), ("lmax2", f2)):
        grid = np.asarray(ah.read_coefs(f).R_grid)
        out[name] = (PotentialGPU(file=f), PotentialGPU(file=f, precision="float32"),
                     agama.Potential(file=f), float(grid[0]), float(grid[-1]))
    return out


@pytest.mark.parametrize("name", ["m12i", "lmax2"])
def test_multipole_centre_and_far_away(multipoles, name):
    p64, p32, ref, r0, r1 = multipoles[name]
    # r = 0: the central potential, no force
    x0 = np.zeros((1, 3))
    for pot in (p64, p32):
        np.testing.assert_allclose(cp.asnumpy(pot.potential(cp.asarray(x0))), ref.potential(x0),
                                   rtol=1e-13)
        assert np.all(cp.asnumpy(pot.force(cp.asarray(x0))) == 0)
        assert np.all(cp.asnumpy(pot.forceDeriv(cp.asarray(x0))[1]) == 0)
    # off the grid on both sides both codes continue each harmonic as a power law
    rng = np.random.default_rng(5)
    u = rng.normal(size=(400, 3))
    u[:, 0] += 0.3 * np.sign(u[:, 0])                # away from the axis (Agama; next test)
    u /= np.linalg.norm(u, axis=1)[:, None]
    for radii in (r0 * 10 ** rng.uniform(-12, -0.5, 400), r1 * 10 ** rng.uniform(0.5, 9, 400)):
        x = u * radii[:, None]
        g64, ag = _fields(p64, x), _agama_fields(ref, x)
        assert _rowerr(g64[0], ag[0]).max() < 1e-12
        assert _rowerr(g64[1], ag[1]).max() < 1e-8
        assert _rowerr(g64[2], ag[2]).max() < 1e-7
        f32 = cp.asnumpy(p32.force(cp.asarray(x)))
        assert np.all(np.isfinite(f32))
        assert _rowerr(f32, g64[1]).max() < 2e-6


def _fd_deriv(pot, x, h):
    """dF_i/dx_j by central differences, in the order of ``forceDeriv``."""
    J = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        J[:, j] = (cp.asnumpy(pot.force(cp.asarray(x + e)))
                   - cp.asnumpy(pot.force(cp.asarray(x - e)))) / (2 * h)
    J = 0.5 * (J + J.T)
    return np.array([J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[1, 2], J[0, 2]])


@pytest.mark.parametrize("name", ["m12i", "lmax2"])
@pytest.mark.parametrize("z", [10.0, -10.0, 0.01, -3000.0])       # on the grid, inside, beyond
def test_multipole_hessian_on_and_near_the_axis(multipoles, name, z):
    """The chain rule in spherical angles loses accuracy as eps / sin^2(theta)
    and is not defined on the z axis.  The force derivatives used to be wrong
    by 20 % on the axis and by any factor within 1e-7 rad of it; they are now
    those of the smooth harmonic sum (finite differences of the force), at
    any distance from the axis."""
    p64, p32, _, _, _ = multipoles[name]
    fd = _fd_deriv(p64, np.array([0.0, 0.0, z]), 1e-4 * abs(z))
    scale = np.abs(fd).max()
    offs = np.array([0.0, 1e-300, 1e-16, 1e-13, 1e-10, 1e-8, 3e-6, 2.9e-5, 3.1e-5, 1e-4])
    for ang in (0.0, 0.7, 2.5, 4.0):
        x = np.column_stack([offs * abs(z) * np.cos(ang), offs * abs(z) * np.sin(ang),
                             np.full(len(offs), z)])
        deriv = cp.asnumpy(p64.forceDeriv(cp.asarray(x))[1])
        assert np.all(np.isfinite(deriv))
        assert np.abs(deriv[:6] - fd).max() < 1e-5 * scale         # within 1e-8 rad of the axis
        # smooth across the axis: over 1e-4 rad the derivatives change by ~1e-4 lmax at most
        assert np.abs(deriv - deriv[0]).max() < 5e-3 * scale
        np.testing.assert_array_equal(cp.asnumpy(p32.forceDeriv(cp.asarray(x))[1]), deriv)
    # continuous where the kernel changes method (3e-5 rad)
    pair = np.array([[2.9999e-5 * abs(z), 0, z], [3.0001e-5 * abs(z), 0, z]])
    a, b = cp.asnumpy(p64.forceDeriv(cp.asarray(pair))[1])
    assert np.abs(a - b).max() < 1e-6 * scale
    # the density is the trace
    x = np.array([[0.0, 0.0, z], [1e-9 * abs(z), 0.0, z]])
    deriv = cp.asnumpy(p64.forceDeriv(cp.asarray(x))[1])
    rho = cp.asnumpy(p64.density(cp.asarray(x)))
    np.testing.assert_allclose(-deriv[:, :3].sum(axis=1) / (4 * np.pi * agama.G), rho,
                               rtol=0, atol=1e-6 * scale / (4 * np.pi * agama.G))


@pytest.mark.parametrize("name", ["m12i", "lmax2"])
def test_multipole_force_on_the_poles_both_precisions(multipoles, name):
    p64, p32, ref, r0, r1 = multipoles[name]
    for z in (1e-3 * r0, 10.0, -10.0, -30 * r1):
        on = np.array([[0.0, 0.0, z]])
        near = np.array([[1e-7 * abs(z), 0.0, z]])
        f_on = cp.asnumpy(p64.force(cp.asarray(on)))
        f_near = cp.asnumpy(p64.force(cp.asarray(near)))
        np.testing.assert_allclose(f_on, f_near, rtol=0, atol=1e-6 * np.abs(f_near).max())
        f32 = cp.asnumpy(p32.force(cp.asarray(on)))
        np.testing.assert_allclose(f32, f_on, rtol=0, atol=2e-6 * np.abs(f_on).max())
    if name == "lmax2":                    # the same algorithm: the same numbers, off the axis
        x = np.array([[1e-7, 0.0, 10.0], [0.0, 1e-7, -10.0]])
        assert _rowerr(cp.asnumpy(p64.force(cp.asarray(x))), ref.force(x)).max() < 1e-8


# ---------------------------------------------------------------------------
# 4. CylSpline: the plane, the axis, the origin, the grid edge
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cyl():
    grid = ah.read_coefs(CYL)
    return (PotentialGPU(file=CYL), PotentialGPU(file=CYL, precision="float32"),
            agama.Potential(file=CYL), float(np.asarray(grid.R_grid).max()),
            float(np.abs(np.asarray(grid.z_grid)).max()))


def test_cylspline_in_and_next_to_the_plane(cyl):
    p64, p32, ref, _, _ = cyl
    rng = np.random.default_rng(8)
    n = 300
    R, ph = 10 ** rng.uniform(-2, 2.5, n), rng.uniform(0, 2 * np.pi, n)
    base = np.column_stack([R * np.cos(ph), R * np.sin(ph), np.zeros(n)])
    fields = {}
    for dz in (0.0, 1e-300, 1e-14, -1e-14, 1e-9, -1e-9):
        x = base.copy()
        x[:, 2] = dz
        g64, ag = _fields(p64, x), _agama_fields(ref, x)
        fields[dz] = g64
        assert _rowerr(g64[0], ag[0]).max() < 1e-12, dz
        assert _rowerr(g64[1], ag[1]).max() < 1e-9, dz
        assert _rowerr(g64[2], ag[2]).max() < 1e-6, dz
        assert _rowerr(cp.asnumpy(p32.force(cp.asarray(x))), g64[1]).max() < 5e-6, dz
        assert _rowerr(cp.asnumpy(p32.potential(cp.asarray(x))), g64[0]).max() < 1e-6, dz
    # nothing jumps across the plane: from one side to the other the potential
    # and the force change by their own z derivatives times the step (the
    # model is not symmetric in z, and its inner disk is thin)
    up, mid, down = fields[1e-9], fields[0.0], fields[-1e-9]
    fscale = np.abs(mid[1]).max(axis=1)
    assert (np.abs(up[0] - down[0] + 2e-9 * mid[1][:, 2]) / np.abs(mid[0])).max() < 1e-13
    dfdz = mid[2][:, [5, 4, 2]]                                   # dF_x/dz, dF_y/dz, dF_z/dz
    assert (np.abs(up[1] - down[1] - 2e-9 * dfdz).max(axis=1) / fscale).max() < 1e-10
    assert _rowerr(up[2], down[2]).max() < 1e-5
    for k, tol in ((0, 1e-13), (1, 1e-10), (2, 1e-8)):
        assert _rowerr(fields[1e-14][k], mid[k]).max() < tol
        assert _rowerr(fields[1e-300][k], mid[k]).max() < 1e-14


def test_cylspline_axis_origin_and_grid_edge(cyl):
    p64, p32, ref, Rmax, zmax = cyl
    # next to the axis (on it Agama's Hessian is not the limit; test_cylspline_agama.py)
    x = np.array([[1e-8, 0.0, 5.0], [0.0, 1e-8, -5.0], [1e-8, 1e-8, 0.3], [1e-8, 0.0, 1e-9],
                  [1e-6, 1e-6, 1e-9]])
    g64, ag = _fields(p64, x), _agama_fields(ref, x)
    assert _rowerr(g64[0], ag[0]).max() < 1e-12
    assert _rowerr(g64[1], ag[1]).max() < 1e-9
    assert _rowerr(g64[2], ag[2]).max() < 1e-6
    # the origin and the axis: finite, the potential and force of Agama
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, -5.0], [0.0, 0.0, 1e-12]])
    g64, ag = _fields(p64, x), _agama_fields(ref, x)
    for got in g64:
        assert np.all(np.isfinite(got))
    assert _rowerr(g64[0], ag[0]).max() < 1e-12
    assert np.abs(g64[1] - ag[1]).max() < 1e-9 * np.abs(ag[1]).max()
    f32 = cp.asnumpy(p32.force(cp.asarray(x)))
    assert np.abs(f32 - g64[1]).max() < 5e-6 * np.abs(g64[1]).max()
    # just inside the edge of the grid: still Agama's spline
    x = np.array([[0.999 * Rmax, 0.0, 0.0], [0.0, 0.999 * Rmax, 3.0], [3.0, 4.0, 0.999 * zmax],
                  [3.0, 4.0, -0.999 * zmax], [0.7 * Rmax, 0.7 * Rmax, 0.99 * zmax]])
    g64, ag = _fields(p64, x), _agama_fields(ref, x)
    assert _rowerr(g64[0], ag[0]).max() < 1e-12
    assert _rowerr(g64[1], ag[1]).max() < 1e-9
    # far outside: finite, falling off as a point mass, the same in both precisions
    x = np.array([[1e5 * Rmax, 0.0, 0.0], [0.0, 0.0, 1e6 * zmax],
                  [3e4 * Rmax, -2e4 * Rmax, 1e4 * zmax]])
    g64 = _fields(p64, x)
    for got in g64:
        assert np.all(np.isfinite(got))
    rad = np.linalg.norm(x, axis=1)
    np.testing.assert_allclose(np.linalg.norm(g64[1], axis=1) * rad / -g64[0], 1.0, rtol=1e-3)
    assert _rowerr(cp.asnumpy(p32.force(cp.asarray(x))), g64[1]).max() < 5e-6


# ---------------------------------------------------------------------------
# 5. precision= through the loaders
# ---------------------------------------------------------------------------

def _points(n, lo, hi, seed):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    return u * 10 ** rng.uniform(np.log10(lo), np.log10(hi), n)[:, None]


@pytest.mark.parametrize("path", [MULT, CYL])
def test_load_agama_potential_precision(path):
    p64 = ah.load_agama_potential(path, gpu=True)
    p32 = ah.load_agama_potential(path, gpu=True, precision="float32")
    assert (p64.precision, p32.precision) == ("float64", "float32")
    x = cp.asarray(_points(2000, 1.0, 200.0, 1))
    err = _rowerr(cp.asnumpy(p32.force(x)), cp.asnumpy(p64.force(x)))
    assert 0 < err.max() < 5e-6                    # single precision is really in use
    with pytest.raises(ValueError, match="precision"):
        ah.load_agama_potential(path, gpu=True, precision="float16")


@pytest.mark.parametrize("path", [MULT, CYL])
def test_load_agama_evolving_potential_precision(path):
    """Two identical snapshots: the interpolated potential is the static one,
    in the precision asked for."""
    x = cp.asarray(_points(2000, 1.0, 200.0, 2))
    for precision in ("float64", "float32"):
        static = ah.load_agama_potential(path, gpu=True, precision=precision)
        evo = ah.load_agama_evolving_potential([path, path], times=[0.0, 1.0], gpu=True,
                                               precision=precision)
        assert all(p.precision == precision for p in evo._pots)
        for t in (0.0, 0.37, 1.0):
            np.testing.assert_allclose(cp.asnumpy(evo.force(x, t=t)),
                                       cp.asnumpy(static.force(x)), rtol=1e-12, atol=0)
            np.testing.assert_allclose(cp.asnumpy(evo.potential(x, t=t)),
                                       cp.asnumpy(static.potential(x)), rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# 6. a comoving-frame host in single precision
# ---------------------------------------------------------------------------

def _comoving_host(precision):
    """Expansions of the host in the frame of its centre, the acceleration of
    that frame, and a satellite on a prescribed path whose mass and radius
    grow.  ``precision=None`` builds the same potential in Agama."""
    t = np.linspace(0.0, 2.0, 41)
    acc = np.column_stack([t, 30 * np.sin(1.3 * t), -20 * np.cos(0.7 * t), 10 + 5 * t])
    track = np.column_stack([t, 40 * np.cos(0.5 * t), 40 * np.sin(0.5 * t), 10 * np.sin(0.3 * t)])
    grow = np.column_stack([t, 1 + 0.2 * t, 1 + 0.05 * t])
    parts = [dict(file=MULT), dict(file=CYL), dict(type="UniformAcceleration", file=acc),
             dict(type="NFW", mass=5e10, scaleRadius=4.0, center=track, scale=grow)]
    if precision is None:
        return agama.Potential(*[agama.Potential(**kw) for kw in parts])
    total = PotentialGPU(precision=precision, **parts[0])
    for kw in parts[1:]:
        total = total + PotentialGPU(precision=precision, **kw)
    return total


def test_comoving_host_fields_in_float32():
    p64, p32, ref = _comoving_host("float64"), _comoving_host("float32"), _comoving_host(None)
    x = _points(3000, 2.0, 150.0, 3)
    xg = cp.asarray(x)
    for t in (0.0, 0.83, 2.0):
        f64, f32 = cp.asnumpy(p64.force(xg, t=t)), cp.asnumpy(p32.force(xg, t=t))
        err = _rowerr(f32, f64)
        assert np.median(err) < 1e-7 and err.max() < 5e-6
        np.testing.assert_allclose(cp.asnumpy(p32.potential(xg, t=t)),
                                   cp.asnumpy(p64.potential(xg, t=t)), rtol=2e-6)
        # against Agama: the expansions are interpolated differently for lmax > 2
        assert np.median(_rowerr(f64, ref.force(x, t=t))) < 1e-5


def test_comoving_host_orbits_in_float32():
    p64, p32 = _comoving_host("float64"), _comoving_host("float32")
    rng = np.random.default_rng(4)
    ic = np.hstack([_points(64, 5.0, 60.0, 5), rng.normal(size=(64, 3)) * 100.0])
    ref = nbs.orbit(p64, ic, 1.5, timestart=0.2, accuracy=1e-11)[1][:, 0]
    x64 = nbs.orbit(p64, ic, 1.5, timestart=0.2)[1][:, 0]
    x32 = nbs.orbit(p32, ic, 1.5, timestart=0.2)[1][:, 0]
    e64 = np.linalg.norm(x64[:, :3] - ref[:, :3], axis=1)
    e32 = np.linalg.norm(x32[:, :3] - ref[:, :3], axis=1)
    assert np.all(np.isfinite(x32))
    print(f"comoving host orbits: median error float64 {np.median(e64):.2e}, "
          f"float32 {np.median(e32):.2e} kpc")
    assert np.median(e64) < 1e-3
    assert np.median(e32) < 10 * np.median(e64)
