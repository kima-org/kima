# ruff: noqa: I001

def test_get_ephemeris():
    from kima.pykima.utils import get_ephemeris
    get_ephemeris()


def test_get_parallax_factors():
    from kima.pykima.utils import get_parallax_factors
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    # c = SkyCoord.from_name('51 Peg')
    c = SkyCoord(344.36658536, 20.76883251, unit='deg') # to work offline

    get_parallax_factors(c.ra.value, c.dec.value, Time('2024-01-01').jd)

def test_percentile68_ranges_latex():
    from numpy.random import rand, randn
    from kima.pykima.utils import percentile68_ranges_latex
    percentile68_ranges_latex(rand(100))
    percentile68_ranges_latex(rand(100), common_exponent=False)
    percentile68_ranges_latex(randn(1000), collapse=True)
