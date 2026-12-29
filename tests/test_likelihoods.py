"""Regression tests for likelihood and model sampling fixes."""
import numpy as np
import pytest

import kima
from kima import distributions as D
from kima.GP import KernelType as K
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
    from pathlib import Path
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


def mvn(r, C):
    z = np.linalg.solve(np.linalg.cholesky(C), r)
    return -0.5 * (r.size * np.log(2 * np.pi) + np.linalg.slogdet(C)[1] + z @ z)


def qp(t, eta1, eta2, eta3, eta4):
    r = t[:, None] - t
    return eta1**2 * np.exp(-0.5 * (r / eta2) ** 2 - 2 * (np.sin(np.pi * r / eta3) / eta4) ** 2)


def per(t, eta5, eta6, eta7):
    r = t[:, None] - t
    return eta5**2 * np.exp(-2 * (np.sin(np.pi * r / eta6) / eta7) ** 2)


def matern32_multi(t, eta1, eta2, a1, b1, a2, b2):
    r = t[:, None] - t
    lam = np.sqrt(3.0) / eta2
    x = lam * np.abs(r)
    e = np.exp(-x) * eta1**2
    k = (1.0 + x) * e
    dk = -lam * lam * r * e
    ddk = lam * lam * (x - 1.0) * e
    return a1 * a2 * k + b1 * a2 * dk - a1 * b2 * dk - b1 * b2 * ddk


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def rv_data(rng, ni=1, n_ind=0, n=20, span=300):
    T = [np.sort(rng.uniform(0, span, n)) for _ in range(ni)]
    Y = [rng.normal(0, 5, n) for _ in T]
    ind = [
        [rng.normal(20, 3, n) if k % 2 == 0 else np.full(n, 1.0 + k) for _ in T]
        for k in range(n_ind)
    ]
    if ni == 1:
        return kima.RVdata(T[0], Y[0], np.ones(n), [i[0] for i in ind])
    return kima.RVdata(T, Y, [np.ones(n)] * ni, ind, instruments=[f'i{i}' for i in range(ni)])


@pytest.mark.parametrize('npmax', [2, 3])
def test_GAIAmodel_removed_orbits(npmax, rng, tmp_path):
    n = 30
    t = np.sort(rng.uniform(57000, 58800, n))
    psi = rng.uniform(0, 2 * np.pi, n)
    d = kima.GAIAdata(t, rng.normal(0, 1, n), np.full(n, 0.5), psi, np.cos(psi), 'mas')
    d.M0_epoch = 57936.875
    m = kima.GAIAmodel(True, npmax, d)
    _, sample, logL = run(m, tmp_path)
    ref = [m.get_log_likelihood(s) for s in sample]
    np.testing.assert_allclose(logL, ref, atol=1e-1, rtol=1e-5)


def test_TRANSITmodel_limb_darkening(tmp_path):
    from kima import transits
    t = np.linspace(4.0, 6.0, 501)
    lc_file = tmp_path / 'lc.txt'
    np.savetxt(lc_file, np.c_[t, np.ones_like(t), np.full_like(t, 1e-4)])
    d = kima.PHOTdata(str(lc_file))

    def make_model(kipping, l1, l2):
        m = kima.TRANSITmodel(True, 1, d)
        m.kipping_ld = kipping
        m.ld1_prior = l1
        m.ld2_prior = l2
        c = m.conditional
        F = D.Fixed
        c.Pprior, c.t0prior, c.RPprior = F(3.0), F(5.0), F(0.1)
        c.aprior, c.incprior, c.eprior, c.wprior = F(8.0), F(np.pi / 2), F(0.0), F(0.0)
        m.Cprior = F(1.0)
        m.Jprior = F(0.0)
        return m

    # (a) kipping_ld=False uses quadratic_ld directly
    _, _, logL_quad = run(make_model(False, D.Fixed(0.4), D.Fixed(0.3)), tmp_path / 'quad', steps=5, save_interval=1)
    f_ref = transits.transit_model(t, 3.0, 5.0, 0.1, 8.0, np.pi / 2, 0.0, 0.0, 0.4, 0.3)
    ref_logL_quad = gaussian(1.0 - f_ref, np.full_like(t, 1e-8))
    assert logL_quad[0] == pytest.approx(ref_logL_quad, abs=1e-2)

    # (b) kipping_ld=True with (q1, q2) = (0.36, 0.3) matches quadratic(q1, q2) closely
    q1, q2 = 0.36, 0.3
    _, _, logL_kip = run(make_model(True, D.Fixed(q1), D.Fixed(q2)), tmp_path / 'kip', steps=5, save_interval=1)
    u1 = 2 * np.sqrt(q1) * q2
    u2 = np.sqrt(q1) * (1 - 2 * q2)
    f_kip_ref = transits.transit_model(t, 3.0, 5.0, 0.1, 8.0, np.pi / 2, 0.0, 0.0, u1, u2)
    ref_logL_kip = gaussian(1.0 - f_kip_ref, np.full_like(t, 1e-8))
    # Corrected hybrid2 stays within ~2% of quadratic(q1, q2); before fix w2 has wrong sign
    assert logL_kip[0] == pytest.approx(ref_logL_kip, rel=0.03)

    # (c) ld_is_valid accepts all (q1, q2) in [0, 1]^2, including small q2 where u1 < 0 in quadratic rules
    s_valid, _, _ = run(
        make_model(True, D.Uniform(0.0, 1.0), D.Uniform(0.0, 1.0)),
        tmp_path / 'valid',
        steps=2000,
        new_level_interval=10**9,
        max_num_levels=1,
    )
    ld2_vals = np.array([q['q2'] for q in s_valid])
    assert np.any(ld2_vals < 0.09)


@pytest.mark.parametrize('ni', [1, 2, 3])
def test_RVFWHMRHKmodel_instruments(ni, rng, tmp_path):
    d = rv_data(rng, ni, n_ind=4)
    s, _, logL = run(kima.RVFWHMRHKmodel(True, 0, d), tmp_path)
    t, o = np.array(d.t), np.array(d.obsi)
    F, eF, H, eH = np.array(d.actind)
    series = (
        (np.array(d.y), np.array(d.sig), 'vsys', 'eta1'),
        (F, eF, 'cfwhm', 'eta1_fwhm'),
        (H, eH, 'crhk', 'eta1_rhk'),
    )
    for q, L in zip(s, logL):
        ref = 0.0
        for k, (y, e, c, eta1) in enumerate(series):
            mu = q[c] + np.array([q[f'offset{k * (ni - 1) + i}'] if i < ni else 0.0 for i in o])
            j = np.array([q[f'jitter{k * ni + i}'] for i in o])
            ref += mvn(y - mu, qp(t, q[eta1], q['eta2'], q['eta3'], q['eta4']) + np.diag(e**2 + j**2))
        assert L == pytest.approx(ref, abs=1e-2)


@pytest.mark.parametrize('ns', [2, 3])
def test_SPLEAFmodel_multi_instrument(ns, rng, tmp_path):
    ni, n = 2, 10
    d = rv_data(rng, ni=ni, n_ind=2 * (ns - 1), n=n, span=100)
    m = kima.SPLEAFmodel(True, 0, d)
    s, sample, logL = run(m, tmp_path)
    with open(tmp_path / 'sample.txt') as f:
        names = f.readline().replace('#', '').split()
    t, o = np.array(d.t), np.array(d.obsi)
    N = t.size
    i0 = names.index('staleness') + 1
    for q, row, L in zip(s, sample, logL):
        zp = row[i0:i0 + ni * (ns - 1)]
        sj = row[ni:ni + ni * (ns - 1)]
        C = np.zeros((ns * N, ns * N))
        r = []
        for a in range(ns):
            if a == 0:
                off = np.array([row[names.index(f'offset{i}')] if i < ni else 0.0 for i in o])
                r.append(np.array(d.y) - q['vsys'] - off)
                v = np.array(d.sig) ** 2 + row[:ni][o - 1] ** 2
            else:
                g = (o - 1) + (a - 1) * ni
                r.append(np.array(d.actind[2 * a - 2]) - zp[g])
                v = np.array(d.actind[2 * a - 1]) ** 2 + sj[g] ** 2
            for b in range(ns):
                C[a * N:(a + 1) * N, b * N:(b + 1) * N] = matern32_multi(
                    t, q['eta1'], q['eta2'],
                    q[f'alpha{a + 1}'], q[f'beta{a + 1}'],
                    q[f'alpha{b + 1}'], q[f'beta{b + 1}'],
                )
            C[a * N:(a + 1) * N, a * N:(a + 1) * N] += np.diag(v)
        assert L == pytest.approx(mvn(np.concatenate(r), C), abs=1e-2)


def test_SPLEAFmodel_nan_indicator(rng, tmp_path):
    n = 15
    t = np.sort(rng.uniform(0, 100, n))
    y = rng.normal(0, 5, n)
    fwhm = rng.normal(20, 3, n)
    fwhm[3] = np.nan
    d = kima.RVdata(t, y, np.ones(n), [fwhm, np.ones(n)])
    m = kima.SPLEAFmodel(True, 0, d)
    s, sample, logL = run(m, tmp_path, steps=40)
    assert np.all(np.isfinite(logL))
    # Verify likelihood matches dense covariance restricted to non-NaN observations
    with open(tmp_path / 'sample.txt') as f:
        names = f.readline().replace('#', '').split()
    i0 = names.index('staleness') + 1
    keep = np.concatenate([np.ones(n, dtype=bool), np.isfinite(fwhm)])
    for q, row, L in zip(s, sample, logL):
        zp = row[i0]
        sj = row[1]
        C = np.zeros((2 * n, 2 * n))
        for a in range(2):
            for b in range(2):
                C[a * n:(a + 1) * n, b * n:(b + 1) * n] = matern32_multi(
                    t, q['eta1'], q['eta2'],
                    q[f'alpha{a + 1}'], q[f'beta{a + 1}'],
                    q[f'alpha{b + 1}'], q[f'beta{b + 1}'],
                )
        C[:n, :n] += np.eye(n) * (1.0 + row[0] ** 2)
        C[n:, n:] += np.eye(n) * (1.0 + sj ** 2)
        r = np.concatenate([y - q['vsys'], fwhm - zp])[keep]
        assert L == pytest.approx(mvn(r, C[np.ix_(keep, keep)]), abs=1e-2)


def test_magnetic_cycle_kernel(rng, tmp_path):
    d = rv_data(rng, span=3000)
    m = kima.GPmodel(True, 0, d)
    m.magnetic_cycle_kernel = True
    t, y = np.array(d.t), np.array(d.y)
    s, _, logL = run(m, tmp_path / 'gp')
    for q, L in zip(s, logL):
        C = qp(t, q['eta1'], q['eta2'], q['eta3'], q['eta4'])
        C += per(t, q['eta5'], q['eta6'], q['eta7'])
        C += np.eye(t.size) * (1 + q['jitter'] ** 2)
        assert L == pytest.approx(mvn(y - q['vsys'], C), abs=1e-2)

    # RVFWHMRHKmodel with magnetic_cycle_kernel
    d3 = rv_data(rng, n_ind=4, span=3000)
    m3 = kima.RVFWHMRHKmodel(True, 0, d3)
    m3.magnetic_cycle_kernel = True
    s3, _, logL3 = run(m3, tmp_path / 'rhk')
    t3 = np.array(d3.t)
    F, eF, H, eH = np.array(d3.actind)
    for q, L in zip(s3, logL3):
        ref = 0.0
        for yk, ek, ck, e1, e5, jk in (
            (np.array(d3.y), np.array(d3.sig), 'vsys', 'eta1', 'eta5', 'jitter1'),
            (F, eF, 'cfwhm', 'eta1_fwhm', 'eta5_fw', 'jitter2'),
            (H, eH, 'crhk', 'eta1_rhk', 'eta5_rhk', 'jitter3'),
        ):
            C = qp(t3, q[e1], q['eta2'], q['eta3'], q['eta4']) + per(t3, q[e5], q['eta6'], q['eta7'])
            C += np.diag(ek**2 + q[jk] ** 2)
            ref += mvn(yk - q[ck], C)
        assert L == pytest.approx(ref, abs=1e-2)

    # Unsupported kernel raises an error instead of silently ignoring magnetic_cycle_kernel
    m_bad = kima.GPmodel(True, 0, d)
    m_bad.kernel = K.spleaf_matern32
    m_bad.magnetic_cycle_kernel = True
    with pytest.raises(RuntimeError):
        run(m_bad, tmp_path / 'bad', steps=5)


def test_user_priors_are_kept(rng, tmp_path):
    d = rv_data(rng, n_ind=1)
    for Model in (kima.RVmodel, kima.GPmodel, kima.ApodizedRVmodel):
        m = Model(True, 0, d)
        m.indicator_correlations = True
        m.beta_prior = D.Uniform(-50, 50)
        sub = tmp_path / Model.__name__
        sub.mkdir()
        run(m, sub, steps=5)
        assert 'beta_prior: Uniform(-50' in (sub / 'kima_model_setup.txt').read_text()

    etv_file = tmp_path / 'etv.txt'
    E = np.arange(30, dtype=float)
    np.savetxt(etv_file, np.c_[E, 1000 + 2.5 * E, np.full(30, 1e-3)])
    m_etv = kima.ETVmodel(True, 0, kima.ETVData(str(etv_file)))
    m_etv.studentt = True
    m_etv.nu_prior = D.Fixed(5.0)
    sub_etv = tmp_path / 'ETVmodel'
    sub_etv.mkdir()
    run(m_etv, sub_etv, steps=5)
    assert 'nu_prior: Fixed(5' in (sub_etv / 'kima_model_setup.txt').read_text()


def test_spleaf_exp_kernel(rng, tmp_path):
    from kima.pykima.GP import EXPkernel

    d = rv_data(rng, n=25, span=100)
    m = kima.GPmodel(True, 0, d)
    m.kernel = K.spleaf_exp
    t, y = np.array(d.t), np.array(d.y)
    r = np.abs(t[:, None] - t)
    s, _, logL = run(m, tmp_path, steps=40)
    for q, L in zip(s, logL):
        C = q['eta1'] ** 2 * np.exp(-r / q['eta2']) + np.eye(t.size) * (1 + q['jitter'] ** 2)
        assert L == pytest.approx(mvn(y - q['vsys'], C), abs=1e-2)
    # pykima EXPkernel uses the same convention eta1^2 * exp(-dt / eta2)
    k_py = np.array(EXPkernel(3.0, 10.0)(np.array([0.0]), np.array([10.0])))[0, 0]
    assert k_py == pytest.approx(9.0 * np.exp(-1.0), rel=1e-6)


def test_spleaf_unsorted_times_and_kernel_check(rng, tmp_path):
    t = rng.uniform(0, 100, 20)
    if np.all(np.diff(t) >= 0):
        t[0], t[-1] = t[-1], t[0]
    d = kima.RVdata(t, rng.normal(0, 5, 20), np.ones(20))

    m_gp = kima.GPmodel(True, 0, d)
    m_gp.kernel = K.spleaf_matern32
    with pytest.raises(RuntimeError):
        run(m_gp, tmp_path / 'gp', steps=5)

    with pytest.raises(RuntimeError):
        kima.SPLEAFmodel(True, 0, d)

    d_sorted = rv_data(rng, n=15, span=100)
    m_sp = kima.SPLEAFmodel(True, 0, d_sorted)
    with pytest.raises(ValueError):
        m_sp.kernel = K.spleaf_es


def test_marginalise_C_with_jitter_propto_indicator(rng, tmp_path):
    n = 25
    t = np.sort(rng.uniform(0, 300, n))
    y = rng.normal(0, 5, n)
    a = rng.normal(0, 1, n)
    d = kima.RVdata(t, y, np.ones(n), [a])
    an = (a - a.min()) / np.ptp(a)

    m = kima.RVmodel(True, 0, d)
    m.Cprior = D.Gaussian(0, 10)
    m.jitter_propto_indicator = True
    m.marginalise_C = True
    s, _, logL = run(m, tmp_path)
    for q, L in zip(s, logL):
        var = 1.0 + q['jitter'] ** 2 + (q['jitter_slope'] * an) ** 2
        assert L == pytest.approx(mvn(y, np.diag(var) + 100.0), abs=1e-2)


def test_RVFWHM_initial_hyperparameters(rng, tmp_path):
    d = rv_data(rng, n_ind=2, n=15, span=200)
    t, y = np.array(d.t), np.array(d.y)
    f, ef = np.array(d.actind)
    for seed in range(1, 10):
        m = kima.RVFWHMmodel(True, 0, d)
        m.eta4_prior = D.Uniform(2, 5)
        sub = tmp_path / f'fwhm_{seed}'
        sub.mkdir()
        s, _, logL = run(m, sub, steps=1, seed=seed, save_interval=1, thread_steps=1)
        q = s[0]
        assert 2.0 <= q['eta4'] <= 5.0
        ref = (
            mvn(y - q['vsys'], qp(t, q['eta1'], q['eta2'], q['eta3'], q['eta4']) + np.eye(t.size) * (1 + q['jitter1'] ** 2))
            + mvn(f - q['cfwhm'], qp(t, q['eta1_fwhm'], q['eta2'], q['eta3'], q['eta4']) + np.diag(ef**2 + q['jitter2'] ** 2))
        )
        assert logL[0] == pytest.approx(ref, abs=1e-2)

    d3 = rv_data(rng, n_ind=4, n=15, span=200)
    t3, y3 = np.array(d3.t), np.array(d3.y)
    F, eF, H, eH = np.array(d3.actind)
    for seed in range(1, 6):
        m3 = kima.RVFWHMRHKmodel(True, 0, d3)
        sub = tmp_path / f'rhk_{seed}'
        sub.mkdir()
        s, _, logL = run(m3, sub, steps=1, seed=seed, save_interval=1, thread_steps=1)
        q = s[0]
        ref = (
            mvn(y3 - q['vsys'], qp(t3, q['eta1'], q['eta2'], q['eta3'], q['eta4']) + np.eye(t3.size) * (1 + q['jitter1'] ** 2))
            + mvn(F - q['cfwhm'], qp(t3, q['eta1_fwhm'], q['eta2'], q['eta3'], q['eta4']) + np.diag(eF**2 + q['jitter2'] ** 2))
            + mvn(H - q['crhk'], qp(t3, q['eta1_rhk'], q['eta2'], q['eta3'], q['eta4']) + np.diag(eH**2 + q['jitter3'] ** 2))
        )
        assert logL[0] == pytest.approx(ref, abs=1e-2)
