"""Regression test for ContinuousDistribution::perturb returning non-zero logH."""
import numpy as np
import pytest
from scipy.stats import kstest

import kima
from kima import distributions as D
from kima.pykima.utils import chdir


@pytest.mark.parametrize('Model', [kima.RVmodel, kima.GPmodel])
def test_sampler_recovers_prior(Model, tmp_path):
    rng = np.random.default_rng(42)
    t = np.sort(rng.uniform(0, 300, 5))
    d = kima.RVdata(t, rng.normal(0, 5, 5), np.ones(5))
    m = Model(True, 0, d)
    m.Cprior = D.Gaussian(0, 2)
    m.Jprior = D.LogUniform(1, 100)
    # With a single level, all particles are samples from the prior
    with chdir(tmp_path):
        kima.run(
            m,
            steps=20000,
            num_threads=1,
            num_particles=1,
            seed=1,
            new_level_interval=10**9,
            save_interval=20,
            max_num_levels=1,
        )
        with open('sample.txt') as f:
            names = f.readline().replace('#', '').split()
        sample = np.atleast_2d(np.loadtxt('sample.txt'))

    vsys = sample[:, names.index('vsys')]
    jitter = sample[:, names.index('jitter')]
    assert np.std(vsys) == pytest.approx(2.0, rel=0.05)
    assert kstest(vsys[::20] / 2.0, 'norm').pvalue > 1e-3
    assert np.mean(jitter) == pytest.approx(99.0 / np.log(100.0), rel=0.15)
