# ruff: noqa: F401, F811
import pytest
from common import path_to_test_data

import numpy as np
from numpy.testing import assert_allclose, assert_equal

import kima


def test_RVdata(path_to_test_data):
    # one instrument
    D = kima.RVdata(path_to_test_data('simulated1.txt'))
    assert_equal(D.N, 40)
    assert_equal(len(D.t), 40)
    assert_equal(np.array(D.obsi), 1)

    assert_allclose(D.M0_epoch, 7.49793)
    D.M0_epoch = 0.0
    assert_allclose(D.M0_epoch, 0.0)

    assert hasattr(D, 'plot')

    # two instruments
    D = kima.RVdata([
            path_to_test_data('simulated1.txt'),
            path_to_test_data('simulated2.txt')
    ])
    assert_equal(D.N, 80)

    # two instruments but only one file
    D = kima.RVdata(path_to_test_data('simulated2.txt'), multi=True)
    assert_equal(D.N, 40)
    assert(D.multi)
    assert_equal(len(D.obsi), 40)
    assert_equal((np.array(D.obsi) == 1).sum(), 21)
    assert_equal((np.array(D.obsi) == 2).sum(), 19)

    # should fail on a file that doesn't have the 4th column
    with pytest.raises(RuntimeError):
        D = kima.RVdata(path_to_test_data('simulated1.txt'), multi=True)


    # read indicators too
    D = kima.RVdata(path_to_test_data('simulated2.txt'), indicators=['i', 'j'])
    assert_equal(D.N, 40)

    # fail for one character file name
    with pytest.raises(RuntimeError):
        D = kima.RVdata('i')

    # max_rows
    D = kima.RVdata(path_to_test_data('simulated2.txt'), max_rows=20)
    assert_equal(D.N, 20)

    # load from arrays
    t, y, sig = np.random.rand(3, 50)
    D = kima.RVdata(t, y, sig, units='ms')
    assert_equal(D.N, 50)
    assert_equal(len(D.t), len(D.y))
    assert_equal(len(D.t), len(D.sig))
    assert_equal(np.array(D.obsi), 1)

    t2, y2, sig2 = np.random.rand(3, 20)
    D = kima.RVdata([t, t2], [y, y2], [sig, sig2], units='ms', instruments=['I1', 'I2'])
    assert_equal(D.N, 70)
    assert_equal(len(D.t), len(D.y))
    assert_equal(len(D.t), len(D.sig))
    assert_equal(np.unique(D.obsi), [1, 2])


def test_RVdata_stats(path_to_test_data):
    # one instrument
    D = kima.RVdata(path_to_test_data('simulated1.txt'))
    assert_equal(D.N, 40)

    assert_allclose(D.get_t_min(), np.min(D.t))
    assert_allclose(D.get_t_max(), np.max(D.t))
    assert_allclose(D.get_timespan(), np.ptp(D.t))
    assert_allclose(D.get_t_middle(), np.min(D.t) + 0.5 * np.ptp(D.t))
    assert_allclose(D.get_RV_min(), np.min(D.y))
    assert_allclose(D.get_RV_max(), np.max(D.y))
    assert_allclose(D.get_RV_span(), np.ptp(D.y))
    assert_allclose(D.get_max_RV_span(), np.ptp(D.y))
    assert_allclose(D.get_RV_mean(), np.mean(D.y))
    assert_allclose(D.get_RV_var(), np.var(D.y, ddof=1))
    assert_allclose(D.get_RV_std(), np.std(D.y, ddof=1))
    assert_allclose(D.get_sig_mean(), np.mean(D.sig))
    assert_allclose(D.topslope(), np.ptp(D.y) / np.ptp(D.t))


def test_RVdata_missing_indicators(path_to_test_data):
    # test the issue described in https://github.com/kima-org/kima/issues/22

    # simulated2.txt is missing the 7th column
    with pytest.raises(RuntimeError):
        _ = kima.RVdata(path_to_test_data('simulated2.txt'),
                        indicators=['i', 'j', 'n', 'missing'])

    # simulated1.txt is missing the 3rd column
    with pytest.raises(RuntimeError):
        files = map(path_to_test_data, ['simulated2.txt', 'simulated1.txt'])
        _ = kima.RVdata(list(files), indicators=['i', 'j'])

def test_delimiter(path_to_test_data):
    D = kima.RVdata(path_to_test_data('simulated2.txt'), delimiter='\t')
    assert_equal(D.N, 40)


def test_RVdata_skip_indicators(path_to_test_data):
    # skip the 4th column of simulated2.txt
    D = kima.RVdata(path_to_test_data('simulated2.txt'), indicators=['', 'j'])
    assert_equal(D.N, 40)
    assert_equal(np.shape(D.actind), (1, D.N))
    assert_equal(D.indicator_names, ['j'])
    assert_allclose(D.actind[0][0], 0.43098)


def test_RVdata_normalized_actind(path_to_test_data):
    D = kima.RVdata(path_to_test_data('simulated2.txt'), indicators=['i'])
    assert_equal(np.shape(D.actind), (1, D.N))
    assert_equal(np.shape(D.normalized_actind), (1, D.N))
    assert_equal(np.min(D.normalized_actind), 0.0)
    assert_equal(np.max(D.normalized_actind), 1.0)
    ai = np.array(D.actind)
    assert_allclose(D.normalized_actind, (ai - np.min(ai)) / np.ptp(ai))


def test_bad_file(path_to_test_data):
    D = kima.RVdata(path_to_test_data('bad_file.txt'), skip=1)
    assert_equal(D.N, 2)

    D = kima.RVdata(path_to_test_data('bad_file.txt'), skip=1, delimiter='\t')
    assert_equal(D.N, 2)


def test_ETVData(path_to_test_data):
    D = kima.ETVData(path_to_test_data('simulated3.txt'))
    assert_equal(D.N, 20)

    D = kima.ETVData(path_to_test_data('ETVtest.txt'), skip=2)
    assert_equal(D.N, 3)

def test_GaiaData(path_to_test_data):
    D = kima.GAIAdata(path_to_test_data('simulated4.txt'))
    assert_equal(D.N, 13)
    assert_allclose(D.psi[0], -1.030560)

    assert hasattr(D, 'plot')


def test_deprecation():
    with pytest.deprecated_call():
        from kima import RVData
