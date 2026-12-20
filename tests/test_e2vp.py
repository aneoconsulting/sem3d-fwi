"""Tests of the E2VP case (examples/euroseistest/e2vp.py) that need no simulation."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "euroseistest"))
import e2vp  # noqa: E402
import e2vp2  # noqa: E402



def RNG_PERM(n):
    return np.random.default_rng(1).permutation(n)

def test_moment_tensor():
    """Vertical strike-slip: Mxx = -Myy = M0 sin 2 phi, Mxy = M0 cos 2 phi (x east, y north), no vertical
    term; scalar moment sqrt(sum Mij^2 / 2) = M0 for any double couple."""
    m = e2vp.moment_tensor(22.5, 90., 0., 2.)
    assert np.allclose(m, [2 * np.sin(np.pi / 4), -2 * np.sin(np.pi / 4), 0., 2 * np.cos(np.pi / 4), 0., 0.])
    for strike, dip, rake in ((0., 45., 90.), (30., 60., -45.), (200., 20., 170.)):
        mxx, myy, mzz, mxy, mxz, myz = e2vp.moment_tensor(strike, dip, rake, 3.)
        M = np.array([[mxx, mxy, mxz], [mxy, myy, myz], [mxz, myz, mzz]])
        assert np.isclose(np.trace(M), 0., atol=1e-12) and np.isclose(np.sqrt(np.sum(M ** 2) / 2), 3.)
        assert np.isclose(np.linalg.det(M), 0., atol=1e-9)  # double couple: one zero eigenvalue
    # thrust on a fault dipping 45 degrees to the east (strike north): compression east-west, Mzz > 0
    mxx, _, mzz, _, _, _ = e2vp.moment_tensor(0., 45., 90., 1.)
    assert np.isclose(mxx, -1.) and np.isclose(mzz, 1.)


def test_sh_transfer():
    """One layer on a half-space: peaks at Vs / 4H with the impedance ratio as amplitude; no layer: 1."""
    layers = [(50., 1000., 200., 2000.)]
    bed = (4000., 2000., 2500.)
    f = np.linspace(0.1, 2., 1901)
    T = e2vp.sh_transfer(f, layers, bed)
    assert np.isclose(f[np.argmax(T)], 200. / (4 * 50.), atol=1e-3)
    assert np.isclose(T.max(), 2500. * 2000. / (2000. * 200.), rtol=1e-3)
    assert np.allclose(e2vp.sh_transfer(f, [(50., 4000., 2000., 2500.)], bed), 1.)


def test_true_model_and_grid():
    """Sharp model at the nodes of config_1d's grid, the 13 GLL depths of the three sedimentary elements:
    L1, L2, L3 (an interface node in the layer below it), bedrock below the grid; the exact configuration
    has constant properties everywhere."""
    cfg = e2vp.config_1d("/nonexistent", sources=())
    z = cfg.grid.axis(2)
    edges = -np.cumsum([0.] + [l[0] for l in e2vp.SHARP])
    assert len(z) == 13 and np.allclose(z[[0, 4, 8, 12]], edges[::-1]) and cfg.file_layers == [0, 1, 2]
    lam, mu, rho = e2vp.true_model_1d(cfg.grid)
    assert np.allclose(mu[3, 4, :], mu[0, 0, :])
    for zz, (vp, vs, r) in ((0., (1500., 200., 2100.)), (-17.3, (1800., 350., 2100.)), (-50., (1800., 350., 2100.)),
                            (-150., (2500., 650., 2200.)), (-205.4, (2500., 650., 2200.))):
        k = np.argmin(np.abs(z - zz))
        assert np.allclose((lam[3, 4, k], mu[3, 4, k], rho[3, 4, k]), e2vp.lame(vp, vs, r))
    assert e2vp.config_1d("/nonexistent", exact=True, sources=()).file_layers == []
    assert sum(th for th, _ in cfg.layer_list) == cfg.depth


def test_time_functions():
    """I1: unit integral, peak at 3 / fmax, no spectrum above fmax beyond the truncation leakage, flat
    (within 1 %) up to 0.5 fmax; I2: its integral, from 0 to 1."""
    for fmax in (1., 2.):
        t, i1 = e2vp.time_function("I1", fmax)
        _, i2 = e2vp.time_function("I2", fmax)
        dt = t[1] - t[0]
        assert np.isclose(np.sum(0.5 * (i1[1:] + i1[:-1])) * dt, 1.) and i2[0] == 0. and np.isclose(i2[-1], 1.)
        assert np.isclose(t[np.argmax(i1)], 3. / fmax)
        S = np.abs(np.fft.rfft(i1, 4 * len(i1))) * dt
        fr = np.fft.rfftfreq(4 * len(i1), dt)
        assert S[fr > 1.02 * fmax].max() < 1e-2 and np.allclose(S[fr <= 0.5 * fmax], 1., atol=1e-2)


needs_e2vp2 = pytest.mark.skipif(not os.path.exists(f"{e2vp2.DATA}/velocity_profile.txt"),
                                 reason="E2VP2-MODEL archive not found (E2VP2_DIR)")


@needs_e2vp2
def test_e2vp2_basin(tmp_path):
    """3-D model: the profile at the epicentre (two gradient layers then the bedrock and the crust),
    the meshed surface brought back to 0 at the edge of the box, stations on it, the source at its depth;
    the expected values are read from the archive (its values are not copied here)."""
    npz = tmp_path / "basin.npz"
    e2vp2.prepare(npz, half=3000., margin=200.)
    cfg, b = e2vp2.config_3d(str(tmp_path / "c"), npz, fmax=0.5)
    s0 = b.mesh_surface(0., 0.)
    s = b._bilinear(b.surface, 0., 0.)
    t1, t2 = s - b._bilinear(b.mp, 0., 0.), s - b._bilinear(b.bedrock, 0., 0.)
    assert 0. < t1 < t2
    d = np.array([0., t1 / 2, t2 - 1e-3, t2 + 1., 3000.])
    vp, vs, rho = b.properties(np.zeros(5), np.zeros(5), s0 - d)
    L = e2vp2.read_profile()
    assert np.allclose(vs, [L[0]["vs"][0], np.mean(L[0]["vs"]), L[1]["vs"][1], L[2]["vs"][0], L[3]["vs"][0]], atol=1.)
    assert np.allclose(vp[[0, 3, 4]], [L[0]["vp"][0], L[2]["vp"][0], L[3]["vp"][0]]) and np.isclose(rho[0], L[0]["rho"][0])
    edge = np.linspace(-3000., 3000., 13)
    assert np.allclose(b.mesh_surface(edge, 3000.), 0.) and np.allclose(b.mesh_surface(-3000., edge), 0.)
    st = np.array(cfg.stations)
    assert np.allclose(st[:-3, 2], [b.mesh_surface(x, y) for x, y in st[:-3, :2]])
    assert np.isclose(cfg.sources[0].coords[2], e2vp2.read_source()["z"] - b.z0)


def test_profile_basis():
    """Sediment Vs of interface-pw: the hat functions of the knots sum to 1 and interpolate linearly between them; the
    knots of v0 + g depth give back that line down to the last knot, and their basis that of interface-v0g."""
    import run_e2vp3d as r
    depth = np.linspace(0., 500., 101)
    phi = r.profile_basis(depth, "interface-pw")
    assert phi.shape == (len(r.ZK), depth.size) and np.allclose(phi.sum(axis=0), 1.)
    p = np.array([150., 260., 330., 470., 600., 900.])
    assert np.allclose(p @ phi, np.interp(depth, r.ZK, p))
    k = r.knots(dict(v0=np.array(300.), g=np.array(1.25)))
    assert np.allclose(k @ phi, 300. + 1.25 * depth)
    assert np.allclose(np.array([300., 1.25]) @ r.profile_basis(depth, "interface-v0g"), 300. + 1.25 * depth)
    assert np.array_equal(r.knots(dict(zk=np.array(r.ZK), vsk=p)), p)


def test_heldout_stations():
    """run_e2vp3d.heldout_stations: the 12 stations of the vote on the 11 x 11 grid, 4 x 3 spread over it, none on the
    edges (the first choice, evenly spaced indices, put them all on two edges); n stations, each once, in any order."""
    import run_e2vp3d as r
    g = np.arange(-2500., 2501., 500.)
    X, Y = np.meshgrid(g, g)
    xy = np.c_[X.ravel(), Y.ravel()]
    for order in (np.arange(len(xy)), RNG_PERM(len(xy))):
        sel = xy[order][r.heldout_stations(xy[order], 12)]
        assert sorted(map(tuple, sel)) == sorted((x, y) for x in (-1500., 0., 1500.) for y in (-2000., -500., 500., 2000.))
    for n in (1, 5, 7, 30):
        i = r.heldout_stations(xy, n)
        assert len(set(i)) == n
    assert np.allclose(xy[r.heldout_stations(xy, 1)], [[0., 0.]])


def test_compare_traces():
    """run_e2vp3d.compare_traces: 0 for the same run on another time step; a difference after split only in the second
    window; the energy after split; late_peak above 1 for an amplitude that grows at the end, not for a permanent offset."""
    import run_e2vp3d as r
    st = np.zeros((2, 3))
    t = np.arange(2400) * 0.01 + 0.01
    pulse = np.exp(-((t - 4.) / .5) ** 2)
    u = np.zeros((2, t.size, 3))
    u[..., 0] = pulse + np.tanh(t - 4.)  # a pulse, then a permanent offset
    ref = dict(u=u, dt=0.01, stations=st)
    t2 = np.arange(4800) * 0.005 + 0.005
    u2 = np.zeros((2, t2.size, 3))
    u2[..., 0] = np.exp(-((t2 - 4.) / .5) ** 2) + np.tanh(t2 - 4.)
    c = r.compare_traces(ref, dict(u=u2, dt=0.005, stations=st), 12.)
    assert c["0-12 s"]["glob"] < 1e-3 and c["12 s-end"]["glob"] < 1e-3 and c["late_peak"] < .1
    late = u.copy()
    late[1, t > 20., 2] += np.sin(5. * t[t > 20.]) * (t[t > 20.] - 20.)
    c = r.compare_traces(ref, dict(u=late, dt=0.01, stations=st), 12.)
    assert c["0-12 s"]["glob"] == 0. and c["12 s-end"]["glob"] > 0. and c["12 s-end"]["station"] == 1
    assert c["late_peak"] > 1.
    assert 0. < r.compare_traces(ref, ref, 12.)["late_energy"] < 1e-6 < r.compare_traces(ref, ref, 4.)["late_energy"]


def test_resample():
    """run_e2vp3d.resample: a band-limited signal from one time step to another (sample k at (k + 1) dt), unchanged
    on its own grid."""
    import run_e2vp3d as r
    dt, dt_out = 1.703e-3, 3.465e-3
    t = (np.arange(7044) + 1) * dt
    u = np.stack([np.sin(2 * np.pi * 0.4 * t + p) for p in (0., 1., 2.)], -1)[None, None]  # (1, 1, nt, 3)
    out = r.resample(u, dt, dt_out, 3462)
    t_out = (np.arange(3462) + 1) * dt_out
    assert out.shape == (1, 1, 3462, 3)
    assert np.abs(out[0, 0] - np.stack([np.sin(2 * np.pi * 0.4 * t_out + p) for p in (0., 1., 2.)], -1)).max() < 1e-5
    assert np.array_equal(r.resample(u, dt, dt, 7044), u)
    with pytest.raises(AssertionError):
        r.resample(u, dt, dt_out, 3500)


def test_source_weights():
    """run_e2vp3d.source_weights: the near field of a force out, its weighted data as heavy as the first earthquake's."""
    import run_e2vp3d as r
    st = [(x, 0., 0.) for x in (-1000., 0., 500., 1000.)]
    d = np.ones((3, 4, 10, 3))
    d[1] *= 2.
    d[2] *= 1e-5
    d[2, 3] *= 100.  # the force at (1000, 0): its own station far larger
    mask = np.ones((4, 3))
    mask[0] = 0.
    w = r.source_weights(st, 2, [(1000., 0.)], mask, d, 750.)
    assert w.shape == (3, 4, 3) and np.array_equal(w[0], mask) and np.array_equal(w[1], mask)
    assert np.all(w[2, [0, 2, 3]] == 0.) and w[2, 1, 0] > 0.
    e = np.einsum("snc,sntc->s", w, d ** 2)
    assert np.isclose(e[2], e[0])


def test_extra_sources():
    """The synthetic earthquakes: inside the box, apart from one another and from the archive's at the epicentre."""
    import e2vp2
    p = np.array([(0., 0., -3000.)] + [s[:3] for s in e2vp2.EXTRA_SOURCES])
    assert np.all(np.abs(p[:, :2]) <= 2000.) and np.all((p[:, 2] <= -2000.) & (p[:, 2] >= -4500.))
    d = np.linalg.norm(p[:, None] - p[None], axis=2) + 1e9 * np.eye(len(p))
    assert d.min() > 500.


def test_sensors(tmp_path, monkeypatch):
    """run_e2vp3d.sensors with the simulations replaced by traces linear in x: the sets are disjoint from the held-out
    stations, the D-optimal set has the largest log det, and --stations gives weights 1 on its set only."""
    import argparse
    import json
    from types import SimpleNamespace
    import run_e2vp3d as r
    xs = np.arange(-2750., 2751., 250.)
    stations = [(a, b, 0.) for a in xs for b in xs] + [(0., 0., -d) for d in (10., 100., 1000.)]
    nsta, n, nt = len(stations), 121, 8
    rng = np.random.default_rng(1)
    gain = np.exp(-np.hypot(*np.array(stations)[:, :2].T) / 1500.)       # stations far from the centre see little
    A = rng.standard_normal((nsta, nt, 3, n)) * gain[:, None, None, None]

    class Fake:
        size = n
        cfg = SimpleNamespace(stations=stations, dt=0.1, weights=None, misfit_quantity="displacement")
        dobs = np.zeros((1, nsta, nt, 3))

        def evaluate(self, x, tag, grad=True):
            return None, np.einsum("stcn,n->stc", A, x)[None], None
    monkeypatch.setattr(r, "ROOT", str(tmp_path))
    monkeypatch.setattr(r, "make_problem", lambda args, work: (Fake(), None, None))
    args = argparse.Namespace(fmax=0.5, nsources=1, station_step=250., param="interface", bedrock="f1_t24", seed=0,
                              ndir=8, eps=0.05, nsel=10, heldout=12, stations=None, data_nsed=None,
                              data_hex27=False)
    r.sensors(args)
    d = json.load(open(tmp_path / "sensors_f0.5_s1_st250_interface_bedrock-f1_t24_n10.json"))
    sets = d["sets"]
    assert d["nsta"] == nsta and len(sets["heldout"]) == 12 and d["linearity"] < 1e-6
    for k in ("dopt", "spread", "random"):
        assert len(sets[k]) == 10 and not set(sets[k]) & set(sets["heldout"]) and max(sets[k]) < nsta - 3
    assert d["logdet"]["dopt"] > max(d["logdet"]["spread"], d["logdet"]["random"])
    w = np.array(r.station_weights(argparse.Namespace(stations="sensors_f0.5_s1_st250_interface_bedrock-f1_t24_n10.json:dopt"), nsta))
    assert set(np.nonzero(w[:, 0])[0]) == set(sets["dopt"]) and np.all(w.sum(1) % 3 == 0)


def test_data_config(tmp_path, monkeypatch):
    """Data on another mesh (--data-nsed, --data-hex27): elements of 200 m against 250 m at 0.5 Hz, 27-node elements,
    0.2 s longer, own directory, and the mesh builds (topography zero over the PMLs); without them, the tags of the
    problems and the directory of the data of the campaigns are unchanged."""
    import argparse
    import run_e2vp3d as r
    from semfwi import hexmesh
    npz = tmp_path / "basin.npz"
    e2vp2.prepare(npz, half=3000., margin=200.)
    monkeypatch.setattr(r, "ROOT", str(tmp_path))
    monkeypatch.setattr(r, "NPZ", str(npz))
    a = argparse.Namespace(fmax=0.5, nsources=1, nprocs=4, station_step=500., data_npml=4, data_ngll=5, data_nsed=None,
                           data_hex27=False)
    assert r.data_tag(a) == "" and not r.other_data_mesh(a)
    ref, _ = r.data_config(a)
    assert ref.workdir.endswith("data_f0.5_s1_npml4_g5") and not ref.mesh_hex27 and ref.h_elem == 250.
    b = argparse.Namespace(**{**vars(a), "data_nsed": 5, "data_hex27": True})
    data, _ = r.data_config(b)
    assert r.data_tag(b) == "_data-npml4-g5-e5-h27" and data.workdir.endswith("data_f0.5_s1_npml4_g5_e5_h27")
    assert data.mesh_hex27 and data.h_elem == 200. and data.sim_time > ref.sim_time + 0.1
    nodes, elems, _, _ = hexmesh.build(data)
    assert elems.shape[1] == 27 and len(data.stations) == len(ref.stations)
