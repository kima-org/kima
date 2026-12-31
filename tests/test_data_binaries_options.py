"""Regression tests for data loading, binaries, ETV, and model option fixes."""
from pathlib import Path

import numpy as np
import pytest

import kima
from kima import distributions as D
from kima.pykima.utils import chdir

RUN = dict(
    num_threads=1,
    num_particles=1,
    seed=1,
    new_level_interval=500,
    save_interval=20,
    max_num_levels=10,
)


def run(model, path, steps=100, **kwargs):
    Path(path).mkdir(parents=True, exist_ok=True)
    with chdir(path):
        kima.run(model, steps=steps, **{**RUN, **kwargs})
        with open('sample.txt') as f:
            names = f.readline().replace('#', '').split()
        sample = np.atleast_2d(np.loadtxt('sample.txt'))
        logL = np.atleast_2d(np.loadtxt('sample_info.txt'))[:, 1]
    return [dict(zip(names, s)) for s in sample], sample, logL


def gaussian(r, var):
    return np.sum(-0.5 * np.log(2 * np.pi * var) - 0.5 * r**2 / var)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_short_datasets(rng, tmp_path):
    t = np.sort(rng.uniform(0, 1.0, 20))
    d = kima.RVdata(t, rng.normal(0, 5, 20), np.ones(20))
    kima.RVmodel(True, 1, d)
    kima.GPmodel(True, 1, d)

    # mean error larger than RV span
    d_noisy = kima.RVdata(np.arange(4) * 10.0, [1.0, 2.0, 1.5, 3.0], np.full(4, 3.0))
    kima.RVmodel(True, 1, d_noisy)

    # light curve shorter than 1 day
    tlc = np.arange(0, 0.5, 0.01)
    lc_file = tmp_path / 'lc.txt'
    np.savetxt(lc_file, np.c_[tlc, 1 + rng.normal(0, 1e-3, tlc.size), np.full(tlc.size, 1e-3)])
    kima.TRANSITmodel(True, 1, kima.PHOTdata(str(lc_file)))


def test_sb2_data_from_several_files(tmp_path, rng):
    files = []
    for i in range(2):
        t = np.sort(rng.uniform(0, 100, 10))
        f = tmp_path / f'{i}.txt'
        files.append(str(f))
        np.savetxt(f, np.c_[t, -t, np.ones(10), 1000 + t, 2 + t])
    d = kima.RVdata(files, double_lined=True)
    np.testing.assert_allclose(d.y2, 1000 + np.array(d.t))
    np.testing.assert_allclose(d.sig2, 2 + np.array(d.t))


def test_sb2_multi_instrument_secondary_jitters(tmp_path, rng):
    n = 24
    t = np.sort(rng.uniform(0, 100, n))
    o = rng.integers(1, 3, n)
    o[:2] = 1, 2
    sb2_file = tmp_path / 'sb2.txt'
    np.savetxt(sb2_file, np.c_[t, 20 * np.sin(t), np.ones(n), -20 * np.sin(t), np.full(n, 2.0), o])
    d = kima.RVdata(str(sb2_file), multi=True, double_lined=True)
    m = kima.BINARIESmodel(True, 0, d)
    m.double_lined = True
    m.KO_Pprior = [D.Uniform(5, 7)]
    m.KO_Kprior = [D.Uniform(0, 40)]
    m.KO_eprior = [D.Uniform(0, 0.5)]
    m.KO_phiprior = [D.UniformAngle()]
    m.KO_wprior = [D.UniformAngle()]
    m.KO_wdotprior = [D.Fixed(0.0)]
    m.KO_qprior = [D.Uniform(0.5, 1.0)]
    m.KO_cosiprior = [D.Fixed(0.0)]
    s, _, logL = run(m, tmp_path / 'run')
    for q, L in zip(s, logL):
        mu = kima.keplerian(t, q['KO_P1'], q['KO_K1'], q['KO_ecc1'], q['KO_w1'], q['KO_phi1'], d.M0_epoch)
        off1 = np.where(o == 1, q['offset1'], 0.0)
        off2 = np.where(o == 1, q['offset_sec1'], 0.0)
        j1 = np.array([q[f'jitter{i}'] for i in o])
        j2 = np.array([q[f'jitter_sec{i}'] for i in o])
        ref = (
            gaussian(np.array(d.y) - q['vsys'] - off1 - mu, 1.0 + j1**2)
            + gaussian(np.array(d.y2) - q['vsys_sec'] - off2 + mu / q['KO_q1'], 4.0 + j2**2)
        )
        assert L == pytest.approx(ref, abs=1e-2)


def test_binaries_two_known_objects_phase(tmp_path, rng):
    t = np.sort(rng.uniform(0, 100, 30))
    d = kima.RVdata(t, 20 * np.sin(t), np.ones(30))
    m = kima.BINARIESmodel(True, 0, d)
    m.n_known_object = 2
    m.KO_Pprior = [D.Uniform(5, 7), D.Uniform(20, 30)]
    m.KO_Kprior = [D.Uniform(0, 40)] * 2
    m.KO_eprior = [D.Uniform(0, 0.5)] * 2
    m.KO_phiprior = [D.Uniform(0, 1), D.Uniform(5, 6)]
    m.KO_wprior = [D.UniformAngle()] * 2
    m.KO_wdotprior = [D.Fixed(0.0)] * 2
    m.KO_cosiprior = [D.Fixed(0.0)] * 2
    s, _, _ = run(m, tmp_path / 'run')
    phi1 = np.array([q['KO_phi1'] for q in s])
    phi2 = np.array([q['KO_phi2'] for q in s])
    assert np.all((phi1 >= 0.0) & (phi1 <= 1.0))
    assert np.all((phi2 >= 5.0) & (phi2 <= 6.0))


def test_binaries_two_known_objects_default_cosi_prior(tmp_path, rng):
    t = np.sort(rng.uniform(0, 100, 20))
    d = kima.RVdata(t, 20 * np.sin(t), np.ones(20))
    m = kima.BINARIESmodel(True, 0, d)
    m.n_known_object = 2
    m.KO_Pprior = [D.Uniform(5, 7), D.Uniform(20, 30)]
    m.KO_Kprior = [D.Uniform(0, 40)] * 2
    m.KO_eprior = [D.Uniform(0, 0.5)] * 2
    m.KO_phiprior = [D.UniformAngle()] * 2
    m.KO_wprior = [D.UniformAngle()] * 2
    m.KO_wdotprior = [D.Fixed(0.0)] * 2
    _, _, logL = run(m, tmp_path / 'run', steps=20)
    assert np.all(np.isfinite(logL))


def test_ETVmodel_recalculates_signals_on_ephem1_change(tmp_path):
    from kima.kepler import keplerian_etv
    E = np.arange(0, 400, 10.0)
    etv_file = tmp_path / 'etv.txt'
    np.savetxt(etv_file, np.c_[E, 1000 + 2.5 * E + 1e-3 * np.sin(E / 50), np.full(E.size, 1e-4)])
    d = kima.ETVData(str(etv_file))
    m = kima.ETVmodel(True, 1, d)
    m.ephem1_prior = D.Gaussian(2.5, 0.01)
    m.ref_time_prior = D.Gaussian(1000, 1e-3)
    m.conditional.eprior = D.Uniform(0, 0.7)
    m.conditional.Kprior = D.Uniform(0, 300)
    m.conditional.Pprior = D.LogUniform(50, 1000)
    s, sample, logL = run(m, tmp_path / 'run', steps=200)
    with open(tmp_path / 'run' / 'sample.txt') as f:
        names = f.readline().replace('#', '').split()
    j0 = names.index('Np') + 1
    for q, row, L in zip(s, sample, logL):
        P, K, phi, e, w = row[j0:j0 + 5]
        t_ep = E * q['ephem1']
        tau = keplerian_etv(E, P, K, e, w, phi, q['ephem1']) / 86400.0
        mu = q['ref_time'] + t_ep + tau
        ref = gaussian(np.array(d.et) - mu, 1e-8 + (q['jitter'] / 86400.0) ** 2)
        assert L == pytest.approx(ref, rel=1e-6, abs=1e-1)


def test_instrument_ids_with_gaps(tmp_path, rng):
    o = np.array([1, 3, 3, 1, 7])
    rv_file = tmp_path / 'rv.txt'
    np.savetxt(rv_file, np.c_[np.arange(5), rng.normal(size=(5, 2)), o])
    d = kima.RVdata(str(rv_file), multi=True)
    assert d.obsi == [1, 2, 2, 1, 3]
    assert d.instruments == ['1', '3', '7']


def test_astrometry_array_default_M0_epoch(rng):
    t = np.sort(rng.uniform(0, 100, 10))
    g = kima.GAIAdata(t + 57000, t, t, t, t, 'mas')
    h = kima.HIPPARCOSdata(t + 48000, t, t, t, t, 'mas')
    assert g.M0_epoch == 57936.875
    assert h.M0_epoch == 48348.5625


def test_normalized_actind_single_file_list_and_nan(tmp_path, rng):
    n = 20
    t = np.sort(rng.uniform(0, 100, n))
    ind = rng.normal(5000, 20, n)
    rv_file = tmp_path / 'ind.txt'
    np.savetxt(rv_file, np.c_[t, t, np.ones(n), ind])
    d = kima.RVdata([str(rv_file)], indicators=['fwhm'])
    a = np.array(d.normalized_actind[0])
    assert a.min() == pytest.approx(0.0, abs=1e-9)
    assert a.max() == pytest.approx(1.0, abs=1e-9)

    ind_nan = ind.copy()
    ind_nan[0] = np.nan
    d_nan = kima.RVdata(t, t, np.ones(n), [ind_nan])
    a_nan = np.array(d_nan.normalized_actind[0])
    assert np.isfinite(a_nan).sum() == n - 1
    assert np.nanmin(a_nan) == pytest.approx(0.0, abs=1e-9)
    assert np.nanmax(a_nan) == pytest.approx(1.0, abs=1e-9)


def test_eta2_larger_eta3_no_hang(tmp_path, rng):
    n = 20
    t = np.sort(rng.uniform(0, 30, n))
    d = kima.RVdata(t, rng.normal(0, 5, n), np.ones(n))
    m = kima.GPmodel(True, 0, d)
    m.eta2_larger_eta3(2.0)
    s, _, _ = run(m, tmp_path / 'gp', steps=100)
    assert all(q['eta2'] >= 2.0 * q['eta3'] for q in s)

    # Impossible constraint raises logic_error / ValueError / RuntimeError
    m_bad = kima.GPmodel(True, 0, d)
    m_bad.eta2_prior = D.Uniform(1.0, 5.0)
    m_bad.eta3_prior = D.Uniform(10.0, 20.0)
    m_bad.eta2_larger_eta3(2.0)
    with pytest.raises((ValueError, RuntimeError)):
        run(m_bad, tmp_path / 'bad', steps=5)


def test_fix_and_npmax_read_only(rng):
    t = np.sort(rng.uniform(0, 100, 10))
    d = kima.RVdata(t, rng.normal(0, 5, 10), np.ones(10))
    m = kima.RVmodel(True, 1, d)
    with pytest.raises(AttributeError):
        m.npmax = 3
    with pytest.raises(AttributeError):
        m.fix = False


def test_remove_label_switching_swaps_all_parameters(tmp_path, rng):
    n = 30
    t = np.sort(rng.uniform(0, 300, n))
    d = kima.RVdata(t, rng.normal(0, 5, n), np.ones(n))
    m = kima.ApodizedRVmodel(True, 2, d)
    m.remove_label_switching_degeneracy = True
    s, sample, logL = run(m, tmp_path / 'run', steps=300)
    with open(tmp_path / 'run' / 'sample.txt') as f:
        names = f.readline().replace('#', '').split()
    j0 = names.index('Np') + 1
    for q, row, L in zip(s, sample, logL):
        mu = np.full(n, q['vsys'])
        for P, K, phi, e, w, tau, t0, _ in row[j0:j0 + 16].reshape(8, 2).T:
            vk = kima.keplerian(t, P, K, e, w, phi, d.M0_epoch)
            win = np.exp(-0.5 * ((t - t0) / tau) ** 2)
            mu = mu + vk * win
        ref = gaussian(np.array(d.y) - mu, 1.0 + q['jitter'] ** 2)
        assert L == pytest.approx(ref, rel=1e-6, abs=1e-1)
