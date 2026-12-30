import pytest
import os

from common import (
    cleanup_after_running, gaussian, path_to_test_data, simulated1, simulated4, 
    rng, rv_data,
)
import numpy as np

import kima

def test_trend_degree_issues(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    res.plot_random_samples()
    res.hist_trend(show_prior=True, show_title=False)


def test_attributes(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    res.model
    res.priors
    res.ESS
    res.evidence
    res.information
    res.data
    res.posteriors
    res.parameter_priors

def test_methods(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    res.to_parquet
    res.save_pickle


def test_methods_RVmodel(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    sample = res.posterior_sample[0]
    logL = res.log_likelihood(sample)
    np.testing.assert_allclose(logL, res.posterior_lnlike[0][1])
    res.log_prior(sample)
    res.log_posterior(sample)
    res.maximum_likelihood_sample()
    res.map_sample()
    res.median_sample()
    res.eval_model(sample)
    res.planet_model(sample)
    res.full_model(sample)
    res.stochastic_model(sample)
    res.burst_model(sample)


def test_methods_RVmodel_KOTR(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2

    m.set_known_object(1)
    m.KO_Pprior = [kima.distributions.Gaussian(10, 0.1)]
    m.KO_Kprior = [kima.distributions.Uniform(0, 100)]
    m.KO_eprior = [kima.distributions.Uniform(0, 1)]
    m.KO_phiprior = [kima.distributions.UniformAngle()]
    m.KO_wprior = [kima.distributions.UniformAngle()]

    m.set_transiting_planet(1)
    m.TR_Pprior = [kima.distributions.Gaussian(20, 0.1)]
    m.TR_Kprior = [kima.distributions.Uniform(0, 100)]
    m.TR_eprior = [kima.distributions.Uniform(0, 1)]
    m.TR_Tcprior = [kima.distributions.Gaussian(simulated1.t[0], 0.1)]
    m.TR_wprior = [kima.distributions.UniformAngle()]

    kima.run(m, steps=100)

    res = kima.load_results(m)
    sample = res.posterior_sample[0]
    res.log_prior(sample)
    res.log_likelihood(sample)
    res.log_posterior(sample)
    res.maximum_likelihood_sample()
    res.map_sample()
    res.median_sample()
    res.eval_model(sample)
    res.planet_model(sample)
    res.full_model(sample)
    res.stochastic_model(sample)
    res.burst_model(sample)


def test_methods_GPmodel(cleanup_after_running, simulated1):
    m = kima.GPmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    sample = res.posterior_sample[0]
    res.log_prior(sample)
    res.log_likelihood(sample)
    res.log_posterior(sample)
    res.maximum_likelihood_sample(printit=os.name != 'nt')
    res.map_sample(printit=os.name != 'nt')
    res.median_sample(printit=os.name != 'nt')
    res.eval_model(sample)
    res.planet_model(sample)
    res.full_model(sample)
    res.stochastic_model(sample)
    res.burst_model(sample)



def test_methods_GAIAmodel(cleanup_after_running, simulated4):
    data = simulated4
    m = kima.GAIAmodel(True, 1, data)
    kima.run(m, steps=1000)

    res = kima.load_results(m)

    sample = res.posterior_sample[0]
    logL = res.log_likelihood(sample)
    np.testing.assert_allclose(logL, res.posterior_lnlike[0][1])
    res.log_prior(sample)
    res.log_posterior(sample)
    res.maximum_likelihood_sample()
    # res.map_sample()
    res.median_sample()
    res.eval_model(sample)
    res.planet_model(sample)
    res.full_model(sample)
    res.stochastic_model(sample)
    res.burst_model(sample)


def test_methods_RVGAIAmodel(path_to_test_data, cleanup_after_running):
    rvdata = kima.RVdata(path_to_test_data("target_5_rvs.csv"), skip=1)
    gdata = kima.GAIAdata(path_to_test_data("target_5_kima.csv"), skip=1)
    m = kima.RVGAIAmodel(fix=True, npmax=1, GAIAdata=gdata, RVdata=rvdata)
    kima.run(m, steps=2_000)

    res = kima.load_results(m)

    sample = res.posterior_sample[0]
    logL = res.log_likelihood(sample)
    np.testing.assert_allclose(logL, res.posterior_lnlike[0][1])
    res.log_prior(sample)
    res.log_posterior(sample)
    # res.maximum_likelihood_sample()
    # res.map_sample()
    # res.median_sample()
    # res.eval_model(sample)
    # res.planet_model(sample)
    # res.full_model(sample)
    # res.stochastic_model(sample)
    # res.burst_model(sample)

def test_methods_ApodizedRVmodel(cleanup_after_running, simulated1):
    m = kima.ApodizedRVmodel(True, 1, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    sample = res.posterior_sample[0]
    logL = res.log_likelihood(sample)
    np.testing.assert_allclose(logL, res.posterior_lnlike[0][1])
    res.log_prior(sample)
    res.log_posterior(sample)
    # res.maximum_likelihood_sample()
    # res.map_sample()
    # res.median_sample()
    # res.eval_model(sample)
    # res.planet_model(sample)
    # res.full_model(sample)
    # res.stochastic_model(sample)
    # res.burst_model(sample)

def test_pickling(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    pkl = res.save_pickle()
    os.remove(pkl)


def test_pickling_compressed(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)
    # no compression
    pkl = res.save_pickle()
    os.remove(pkl)
    # default compression
    pkl = res.save_pickle(compress=True)
    os.remove(pkl)
    for comp in ("bz2", "gzip", "lz4", "lzma", "pickle", "zipfile"):
        pkl = res.save_pickle(compress=comp)
        os.remove(pkl)


def test_log_posterior(cleanup_after_running, simulated1):
    m = kima.RVmodel(True, 0, simulated1)
    m.trend = True
    m.degree = 2
    kima.run(m, steps=100)

    res = kima.load_results(m)

    logp = res.log_prior(res.posterior_sample[0])
    assert np.isfinite(logp)
    logl = res.log_likelihood(res.posterior_sample[0])
    assert np.isfinite(logl)
    np.testing.assert_allclose(logl, res.posterior_lnlike[0, 1])


def test_moved_datafile(path_to_test_data):
    import shutil, os, tempfile
    from kima.pykima.utils import chdir
    from kima.pykima.cli import cli_clean
    with tempfile.TemporaryDirectory() as tmpdir:
        shutil.copy(path_to_test_data('simulated1.txt'), tmpdir)
        with chdir(tmpdir):
            # build the model
            m = kima.RVmodel(True, 0, kima.RVdata('simulated1.txt'))
            # run it
            kima.run(m, steps=100)
            # remove the datafile
            os.remove('simulated1.txt')
            assert 'simulated1.txt' not in os.listdir('.')
            # load the results
            res = kima.load_results(m)
            assert res.data.N == 40
            res.plot_random_samples()
            # cleanup
            cli_clean(check=False, output=True)


def test_np_bayes_factor_threshold():
    from dataclasses import dataclass
    from kima.pykima.analysis import np_bayes_factor_threshold

    @dataclass
    class FakeKimaResults:
        max_components: int
        Np: np.ndarray

    # no planets, 10 samples
    res = FakeKimaResults(0, np.zeros(10))
    np.testing.assert_equal(np_bayes_factor_threshold(res), 0)

    # up to 1 planet, 10 samples with 0 planets
    res = FakeKimaResults(1, np.zeros(10))
    np.testing.assert_equal(np_bayes_factor_threshold(res), 0)

    # up to 1 planet, 10 samples with 1 planet
    res = FakeKimaResults(1, np.ones(10))
    np.testing.assert_equal(np_bayes_factor_threshold(res), 1)

    # up to 2 planets, 10 samples with 1 planet
    res = FakeKimaResults(2, np.ones(10))
    np.testing.assert_equal(np_bayes_factor_threshold(res), 1)

    # probabilities 0, 1 = 0.9, 0.1
    res = FakeKimaResults(1, np.random.choice([0, 1], size=100, p=[0.9, 0.1]))
    np.testing.assert_equal(np_bayes_factor_threshold(res), 0)


def test_out_of_order(cleanup_after_running):
    times = [
        np.array([66, 67, 104, 142, 156, 170]),
        np.array([460, 498, 763, 778, 825, 840, 1579, 1835]),
        np.array([6600, 6730]), 
        np.array([3000, 4099, 4430, 5265, 6215, 6367])
    ]
    vrad = [np.random.normal(0, 1, size=t.shape) for t in times]
    err = [0.1 * np.ones_like(t) for t in times]
    instruments = ['A', 'B', 'D', 'C']
    data = kima.RVdata(times, vrad, err, instruments=instruments)
    model = kima.RVmodel(fix=True, npmax=1, data=data)
    kima.run(model, steps=500)
    res = kima.load_results(model)
    assert res.instruments == ['A', 'B', 'D', 'C']
    np.testing.assert_allclose(
        res.data.obs, 
        [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 3, 3]
    )
    fig = res.plot_random_samples()


def test_time_of_periastron(cleanup_after_running, rng):
    m = kima.RVmodel(True, 1, rv_data(rng))
    kima.run(m)
    res = kima.load_results(m)
    P, phi, Tp = (getattr(res.posteriors, k)[:, 0] for k in ('P', 'φ', 'Tp'))
    M = 2 * np.pi * (Tp - res.M0_epoch) / P + phi
    np.testing.assert_allclose(M, 0.0, atol=1e-6)

def test_eval_model_trend_epoch(cleanup_after_running, rng):
    d = rv_data(rng)
    d.trend_epoch = 0.0
    m = kima.RVmodel(True, 0, d)
    m.trend = True
    m.degree = 1
    kima.run(m)
    res = kima.load_results(m)
    logL = res.sample_info[:, 1]
    ref = np.apply_along_axis(res.log_likelihood, 1, res.sample)
    np.testing.assert_allclose(logL, ref, atol=1e-1, rtol=1e-4)

def test_load_and_eval_ApodizedRVmodel_multi(cleanup_after_running, rng):
    from kima.distributions import Uniform
    d = rv_data(rng, ni=2)
    m = kima.ApodizedRVmodel(True, 1, d)
    m.conditional.Pprior = Uniform(5, 6)
    kima.run(m)
    res = kima.load_results(m)
    assert np.all((res.posteriors.P >= 5) & (res.posteriors.P <= 6))
    logL = res.sample_info[:, 1]
    ref = np.apply_along_axis(res.log_likelihood, 1, res.sample)
    np.testing.assert_allclose(logL, ref, atol=1e-1, rtol=1e-4)

def test_OutlierRVmodel_directory_and_eval_model(cleanup_after_running, rng):
    d = rv_data(rng)
    m = kima.OutlierRVmodel(True, 1, d)
    kima.run(m)
    res = kima.load_results(m)
    v = res.eval_model(res.posterior_sample[0])
    assert v.shape == (d.N,)
