# ruff: noqa: I001

def test_get_ephemeris():
    from kima.pykima.utils import get_ephemeris
    get_ephemeris()


def test_get_parallax_factors():
    from kima.pykima.utils import get_parallax_factors
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    c = SkyCoord.from_name('51 Peg')
    get_parallax_factors(c.ra.value, c.dec.value, Time('2024-01-01').jd)

