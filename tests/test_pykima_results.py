"""Regression tests for pykima results loading, post-processing, and distribution logpdf."""
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.integrate import quad

import kima
from kima import distributions as D
from kima.pykima import analysis as A
from kima.pykima.utils import chdir, get_planet_teq, get_prior_monotransits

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


@pytest.mark.parametrize('dist', [D.TruncatedRayleigh(0.2, 0, 1), D.InverseMoment(1, 10)])
def test_logpdf_is_normalized(dist):
    integral, _ = quad(lambda x: np.exp(dist.logpdf(x)), 1e-6, dist.ppf(1.0) * 0.999999)
    assert integral == pytest.approx(1.0, abs=1e-4)


def test_time_of_periastron(rng, tmp_path):
    m = kima.RVmodel(True, 1, rv_data(rng))
    run(m, tmp_path)
    res = kima.load_results(m)
    P, phi, Tp = (getattr(res.posteriors, k)[:, 0] for k in ('P', 'φ', 'Tp'))
    M = 2 * np.pi * (Tp - res.M0_epoch) / P + phi
    np.testing.assert_allclose(M, 0.0, atol=1e-6)


@pytest.mark.parametrize('from_file', [True, False])
def test_residuals_with_indicators(from_file, rng, tmp_path):
    d = rv_data(rng, n_ind=1)
    if from_file:
        rv_file = tmp_path / 'rv.txt'
        np.savetxt(rv_file, np.c_[d.t, d.y, d.sig, d.actind[0]])
        d = kima.RVdata(str(rv_file), indicators=['bis'])
    m = kima.RVmodel(True, 1, d)
    m.indicator_correlations = True
    s, sample, logL = run(m, tmp_path / 'run')
    res = kima.load_results(m)
    ref = [gaussian(res.residuals(p), 1 + q['jitter'] ** 2) for p, q in zip(sample, s)]
    np.testing.assert_allclose(logL, ref, atol=1e-1, rtol=1e-4)


def test_eval_model_trend_epoch(rng, tmp_path):
    d = rv_data(rng)
    d.trend_epoch = 0.0
    m = kima.RVmodel(True, 0, d)
    m.trend = True
    m.degree = 1
    s, sample, logL = run(m, tmp_path)
    res = kima.load_results(m)
    ref = [gaussian(res.residuals(p), 1 + q['jitter'] ** 2) for p, q in zip(sample, s)]
    np.testing.assert_allclose(logL, ref, atol=1e-1, rtol=1e-4)


def test_load_and_eval_ApodizedRVmodel_multi(rng, tmp_path):
    d = rv_data(rng, ni=2)
    m = kima.ApodizedRVmodel(True, 1, d)
    m.conditional.Pprior = D.Uniform(5, 6)
    s, sample, logL = run(m, tmp_path)
    res = kima.load_results(m)
    assert np.all((res.posteriors.P >= 5) & (res.posteriors.P <= 6))
    o = np.array(d.obsi)
    ref = []
    for p, q in zip(sample, s):
        j_inst = np.array([q[f'jitter{i}'] for i in o])
        var = 1.0 + q['stellar_jitter'] ** 2 + j_inst**2
        ref.append(gaussian(res.residuals(p), var))
    np.testing.assert_allclose(logL, ref, atol=1e-1, rtol=1e-4)


def test_OutlierRVmodel_directory_and_eval_model(rng, tmp_path):
    d = rv_data(rng)
    m = kima.OutlierRVmodel(True, 1, d)
    run(m, tmp_path / 'run')
    # load_results outside the run directory uses m.directory
    res = kima.load_results(m)
    v = res.eval_model(res.posterior_sample[0])
    assert v.shape == (d.N,)


def test_load_RVFWHMRHKmodel_and_stochastic_std(rng, tmp_path):
    n = 20
    t = np.sort(rng.uniform(0, 300, n))
    d = kima.RVdata(
        t,
        rng.normal(0, 5, n),
        np.ones(n),
        [rng.normal(7000, 5, n), np.full(n, 2.0), rng.normal(-5, 0.1, n), np.full(n, 0.02)],
    )
    m = kima.RVFWHMRHKmodel(True, 0, d)
    m.Cfwhm_prior, m.Crhk_prior = D.Uniform(6900, 7100), D.Uniform(-6, -4)
    run(m, tmp_path)
    res = kima.load_results(m)
    assert np.all(res.cfwhm > 0) and np.all(res.crhk < 0)
    _, std = res.stochastic_model(res.posterior_sample[0], return_std=True)
    assert not np.allclose(std[0], std[1])


def test_load_SPLEAFmodel_and_stochastic_timescale(rng, tmp_path):
    pytest.importorskip('spleaf')
    d = rv_data(rng)
    m = kima.SPLEAFmodel(True, 0, d)
    m.eta2_prior = D.Fixed(20.0)
    m.beta_prior = [D.Fixed(0.0)]
    s, sample, _ = run(m, tmp_path, steps=40)
    res = kima.load_results(m)
    x = res.posterior_sample[0]
    with open(tmp_path / 'sample.txt') as f:
        names = f.readline().replace('#', '').split()
    q = dict(zip(names, x))
    t = np.array(d.t)
    y = np.array(d.y)
    T = np.linspace(0, 300, 7)

    def mat32(a, b, ell):
        r = np.abs(a[:, None] - b)
        return (q['eta1'] * q['alpha1']) ** 2 * (1 + np.sqrt(3) * r / ell) * np.exp(-np.sqrt(3) * r / ell)

    ref = mat32(T, t, 20.0) @ np.linalg.solve(mat32(t, t, 20.0) + np.eye(t.size) * (1 + x[0] ** 2), y - q['vsys'])
    pred = res.stochastic_model(x, T)[0]
    np.testing.assert_allclose(pred, ref, atol=1e-3, rtol=1e-3)


def test_load_GaussianMixture_and_SpikeAndSlab_priors(rng, tmp_path):
    d = rv_data(rng)
    for idx, (attr, prior) in enumerate([
        ('Pprior', get_prior_monotransits(2000.0, 2100.0)),
        ('Pprior', D.GaussianMixture([10.0, 20.0], [1.0, 2.0], [0.2, 0.8], -np.inf, np.inf)),
        ('eprior', D.SpikeAndSlab(0.5, D.Uniform(0, 1))),
    ]):
        m = kima.RVmodel(True, 1, d)
        setattr(m.conditional, attr, prior)
        sub = tmp_path / f'prior_{idx}'
        run(m, sub, steps=20)
        res = kima.load_results(m)
        assert attr in res.priors
        if idx == 1:
            assert res.priors['Pprior'].cdf(15.0) == pytest.approx(prior.cdf(15.0), abs=1e-4)


def test_plot_hgpm():
    from kima.pykima.display import plot_hgpm

    def make_plot(**kwargs):
        fig, axs = plt.subplots(2, 2)
        return fig, axs.ravel()

    pm_data = SimpleNamespace(
        epoch_ra_hip=48000.0,
        epoch_ra_gaia=57400.0,
        epoch_dec_hip=48000.0,
        epoch_dec_gaia=57400.0,
        plot=make_plot,
    )
    sample = np.array([[25.0, 1000.0, 10.0, 0.1, 0.5, 1.0, 1.2, 0.3, 1.0, 10.0, -20.0]])
    res = SimpleNamespace(
        model=kima.MODELS.RVHGPMmodel,
        max_components=1,
        ESS=1,
        KO=False,
        nKO=0,
        M0_epoch=55000.0,
        data=SimpleNamespace(t=np.linspace(55000.0, 56000.0, 10)),
        posterior_sample=sample,
        indices={
            'parallax': 0,
            'planets.P': slice(1, 2),
            'planets.K': slice(2, 3),
            'planets.e': slice(3, 4),
            'planets.w': slice(4, 5),
            'planets.φ': slice(5, 6),
            'planets.i': slice(6, 7),
            'planets.W': slice(7, 8),
            'np': 8,
            'pm_ra_bary': 9,
            'pm_dec_bary': 10,
        },
        return_figs=True,
    )
    fig = plot_hgpm(res, pm_data, ncurves=1)
    plt.close(fig)


def test_ETVmodel_cubic_ephemeris_eval_model(tmp_path):
    E = np.arange(0, 1000, 25.0)
    et = 1000 + 2.5 * E + 0.5 * 1e-8 * 2.5 * E**2 + 1e-10 * 2.5**2 * E**3 / 6.0
    etv_file = tmp_path / 'etv.txt'
    np.savetxt(etv_file, np.c_[E, et, np.full(E.size, 1e-4)])
    m = kima.ETVmodel(True, 0, kima.ETVData(str(etv_file)))
    m.ephemeris = 3
    m.ref_time_prior = D.Fixed(1000.0)
    m.ephem1_prior = D.Fixed(2.5)
    m.ephem2_prior = D.Fixed(1e-8)
    m.ephem3_prior = D.Fixed(1e-10)
    run(m, tmp_path / 'run', steps=20)
    res = kima.load_results(m)
    assert np.abs(res.residuals(res.posterior_sample[0])).max() < 1e-6


def test_planet_teq_Rstar():
    assert get_planet_teq(Rstar=2.0) == pytest.approx(np.sqrt(2.0) * get_planet_teq(Rstar=1.0))


def test_planet_mass_and_sma_1d_star_mass_uncertainty():
    P = np.array([10.0, 10.5, 9.8, 10.2])
    K = np.array([5.0, 5.1, 4.9, 5.2])
    e = np.array([0.05, 0.04, 0.06, 0.05])
    m_res = A.get_planet_mass(P, K, e, star_mass=(1.0, 0.05))
    a_res = A.get_planet_semimajor_axis(P, star_mass=(1.0, 0.05))
    assert np.isfinite(m_res[0]) and m_res[0] > 0
    assert np.isfinite(a_res[0]) and a_res[0] > 0


def test_planet_mass_GAIA_scalar_P_array_a0_raises():
    with pytest.raises(TypeError):
        A.get_planet_mass_GAIA(1000.0, np.array([0.1, 0.1]), 10.0)


def test_FIP_include_transiting_planet(rng, tmp_path):
    d = rv_data(rng)
    m = kima.RVmodel(True, 1, d)
    m.set_transiting_planet(1)
    m.TR_Pprior = [D.Uniform(5, 6)]
    m.TR_Kprior = [D.Uniform(0, 5)]
    m.TR_eprior = [D.Uniform(0, 0.1)]
    m.TR_Tcprior = [D.Uniform(100, 101)]
    m.TR_wprior = [D.UniformAngle()]
    run(m, tmp_path, steps=100)
    res = kima.load_results(m)
    _, fip = A.FIP(res, plot=False, include_transiting_planet=True)
    assert np.all(np.isfinite(fip))


def test_GPmodel_stochastic_model_derivative(rng, tmp_path):
    d = rv_data(rng)
    m = kima.GPmodel(True, 0, d)
    run(m, tmp_path, steps=50)
    res = kima.load_results(m)
    p = res.posterior_sample[0]
    T = np.linspace(100, 110, 5)
    pred = res.stochastic_model(p, T, derivative=False)
    deriv = res.stochastic_model(p, T, derivative=True)
    assert not np.allclose(pred, deriv)
    eps = 1e-4
    num_deriv = (res.stochastic_model(p, T + eps) - res.stochastic_model(p, T - eps)) / (2 * eps)
    np.testing.assert_allclose(deriv, num_deriv, atol=1e-3, rtol=1e-2)


def test_parameter_priors_KO_and_RVFWHM_jitters(rng, tmp_path):
    d2 = rv_data(rng, n_ind=2)
    m = kima.RVFWHMmodel(True, 0, d2)
    m.set_known_object(1)
    m.KO_Pprior = [D.Uniform(5, 6)]
    m.KO_Kprior = [D.Uniform(0, 5)]
    m.KO_eprior = [D.Uniform(0, 0.1)]
    m.KO_phiprior = [D.UniformAngle()]
    m.KO_wprior = [D.UniformAngle()]
    m.Jprior = D.Uniform(0, 10)
    m.Jfwhm_prior = D.Uniform(0, 50)
    run(m, tmp_path / 'fwhm', steps=40)
    res = kima.load_results(m)
    pp = res.parameter_priors
    assert pp[0] == res.priors['Jprior']
    assert pp[1] == res.priors['Jfwhm_prior']

    d1 = rv_data(rng, n_ind=1)
    m_rv = kima.RVmodel(True, 0, d1)
    m_rv.jitter_propto_indicator = True
    run(m_rv, tmp_path / 'rv', steps=40)
    res_rv = kima.load_results(m_rv)
    idx_js = res_rv._parameters.index('jitter_slope')
    assert res_rv.parameter_priors[idx_js] == res_rv.priors['jitter_slope_prior']


def test_relabel_posterior_and_reorder_P5_ast(rng, tmp_path):
    # relabel_posterior: w_deg, phi_deg, Tp stay consistent with w, phi
    t = np.sort(rng.uniform(0, 300, 30))
    yy = (
        kima.keplerian(t, 11.0, 30.0, 0.1, 1.0, 1.0, 150.0)
        + kima.keplerian(t, 37.0, 20.0, 0.2, 2.0, 2.0, 150.0)
        + rng.normal(0, 1, 30)
    )
    m = kima.RVmodel(True, 2, kima.RVdata(t, yy, np.ones(30)))
    m.conditional.Pprior = D.LogUniform(5, 60)
    run(m, tmp_path / 'rv', steps=1000, new_level_interval=10**9, max_num_levels=1)
    res = kima.load_results(m)
    q = A.relabel_posterior(res, until_detected=False)
    np.testing.assert_allclose(np.rad2deg(q.w), q.w_deg, atol=1e-6)
    np.testing.assert_allclose(np.rad2deg(q.φ), q.φ_deg, atol=1e-6)
    np.testing.assert_allclose(q.Tp, res.M0_epoch - (q.P * q.φ) / (2 * np.pi), atol=1e-6)

    # reorder_P5_ast: W / Omega is actually swapped when P is swapped
    n = 30
    tg = np.sort(rng.uniform(57000, 58800, n))
    psi = rng.uniform(0, 2 * np.pi, n)
    gd = kima.GAIAdata(tg, rng.normal(0, 1, n), np.full(n, 50.0), psi, np.cos(psi), 'mas')
    gd.M0_epoch = 57936.875
    mg = kima.GAIAmodel(True, 2, gd)
    mg.conditional.Pprior = D.LogUniform(100, 1000)
    mg.mua_prior = mg.mud_prior = D.Fixed(0.0)
    mg.parallax_prior = D.Fixed(1.0)
    run(mg, tmp_path / 'gaia', steps=400, new_level_interval=10**9, max_num_levels=1)
    rg = kima.load_results(mg)
    qg = A.reorder_P5_ast(rg, until_detected=False)
    swapped = rg.posteriors.P[:, 0] != qg.P[:, 0]
    assert swapped.sum() > 0
    assert np.all(rg.posteriors.W[swapped, 0] == qg.W[swapped, 1])


def test_phase_plot_multi_instrument_jitter(rng, tmp_path):
    d = rv_data(rng, ni=2, n=15)
    m = kima.RVmodel(True, 1, d)
    run(m, tmp_path, steps=50)
    res = kima.load_results(m)
    p = res.posterior_sample[0].copy()
    p[res.indices['jitter']] = [0.0, 3.0, 7.0]
    res.return_figs = True
    fig = res.phase_plot(p, include_jitter=True)
    ax = fig.axes[0]
    errs = {
        c.get_label(): float(np.ptp(c[2][0].get_segments()[0][:, 1]) / 2.0)
        for c in ax.containers
        if c.get_label() in ('i0', 'i1')
    }
    plt.close(fig)
    assert errs['i0'] == pytest.approx(np.hypot(1.0, 3.0), rel=1e-3)
    assert errs['i1'] == pytest.approx(np.hypot(1.0, 7.0), rel=1e-3)


def test_sb2_residual_std_and_rms_print_secondary(rng, tmp_path, capsys):
    n = 16
    t = np.sort(rng.uniform(0, 100, n))
    obs = np.array([1] * (n // 2) + [2] * (n // 2))
    sb2_file = tmp_path / 'sb2.txt'
    np.savetxt(sb2_file, np.c_[t, rng.normal(0, 2, n), np.ones(n), rng.normal(0, 20, n), np.ones(n), obs])
    d = kima.RVdata(str(sb2_file), multi=True, double_lined=True)
    m = kima.BINARIESmodel(True, 0, d)
    m.double_lined = True
    m.KO_Pprior = [D.Fixed(10.0)]
    m.KO_Kprior = [D.Fixed(0.0)]
    m.KO_eprior = [D.Fixed(0.0)]
    m.KO_phiprior = [D.Fixed(0.0)]
    m.KO_wprior = [D.Fixed(0.0)]
    m.KO_wdotprior = [D.Fixed(0.0)]
    m.KO_qprior = [D.Fixed(1.0)]
    m.KO_cosiprior = [D.Fixed(0.0)]
    run(m, tmp_path / 'run', steps=20)
    res = kima.load_results(m)
    capsys.readouterr()
    s1, s2 = res.residual_std(res.posterior_sample[0], printit=True)
    out_std = capsys.readouterr().out
    assert f'{res.instruments[0]} primary: {s1[1]:.3f}' in out_std
    assert f'{res.instruments[0]} secondary: {s2[1]:.3f}' in out_std
    r1, r2 = res.residual_rms(res.posterior_sample[0], printit=True)
    out_rms = capsys.readouterr().out
    assert f'{res.instruments[0]} primary: {r1[1]:.3f}' in out_rms
    assert f'{res.instruments[0]} secondary: {r2[1]:.3f}' in out_rms
