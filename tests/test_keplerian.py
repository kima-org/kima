import numpy as np
import pytest


def test_import():
    from kima import kepler, keplerian, post_keplerian, postkepler

def test_keplerian_is_array():
    from kima import keplerian

    t = np.linspace(0, 1, 10)
    P, K, ecc, w, M0, M0_epoch = 1.0, 1.0, 0.0, 0.0, 0.0, 0.0
    v = keplerian(t, P, K, ecc, w, M0, M0_epoch)
    assert isinstance(v, np.ndarray)

    from kima.kepler import keplerian_etv

    epochs = np.linspace(0,10,11,dtype=int)
    P, K, ecc, w, M0, ephem1 = 1.0, 1.0, 0.0, 0.0, 0.0, 0.1
    tau = keplerian_etv(epochs, P, K, ecc, w, M0, ephem1)
    assert isinstance(tau, np.ndarray)

    from kima.kepler import keplerian_gaia

    t = np.linspace(0, 1, 10)
    psi = np.linspace(0,2*np.pi,10)
    A, B, F, G, ecc, P, M0, M0_epoch = 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0
    wk = keplerian_gaia(t, psi, A, B, F, G, ecc, P, M0, M0_epoch)
    assert isinstance(wk, np.ndarray)

    from kima.postkepler import post_keplerian

    t = np.linspace(0, 1, 10)
    P, K, ecc, w, wdot, M0, M0_epoch, cosi, M1, M2, R1, GR, Tid, Kprec = 1.0, 1.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, True, True, 200
    v = post_keplerian(t, P, K, ecc, w, wdot, M0, M0_epoch, cosi, M1, M2, R1, GR, Tid, Kprec)
    assert isinstance(v, np.ndarray)

    from kima.postkepler import post_keplerian_sb2

    t = np.linspace(0, 1, 10)
    P, K, q, ecc, w, wdot, M0, M0_epoch, cosi, R1, R2, GR, Tid = 1.0, 1.0, 1.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, True, True
    v1, v2 = post_keplerian_sb2(t, P, K, ecc, w, wdot, M0, M0_epoch, cosi, M1, M2, R1, GR, Tid)
    assert isinstance(v1, np.ndarray)
    assert isinstance(v2, np.ndarray)

    from kima.kepler import keplerian_rvpm

    t_rv = np.linspace(0, 1, 10)
    t_pm = (np.array([0, 1, 2, 3]), np.array([0, 1]), np.array([0, 0, 1, 1]))
    parallax, P, K, ecc, w, M0, M0_epoch, inc, W = \
        1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, np.pi/2, 0.0
    v, pmra, pmdec, pmhg = keplerian_rvpm(
        t_rv, t_pm, parallax, P, K, ecc, w, M0, M0_epoch, inc, W
    )
    assert isinstance(v, np.ndarray)
    assert isinstance(pmra, np.ndarray)
    assert isinstance(pmdec, np.ndarray)
    assert isinstance(pmhg, np.ndarray)

def test_keplerian():
    from kima import keplerian, kepler

    t = np.linspace(0, 1, 10)
    P, K, ecc, w = 1.0, 1.0, 0.0, 0.0

    assert np.isfinite(keplerian([0.0], P, K, ecc, w, 0.0, 0.0))
    assert np.isfinite(keplerian(t, P, K, ecc, w, 0.0, 0.0)).all()
    np.testing.assert_allclose(
        keplerian([0.0, P/2, P], P, K, ecc, w, 0.0, 0.0),
        [K, -K, K]
    )

    ecc = 0.1
    np.testing.assert_allclose(
        keplerian([0.0, P/2, P], P, K, ecc, w, 0.0, 0.0),
        [K+ecc, -K+ecc, K+ecc]
    )

    t = np.sort(np.random.uniform(0, 1, size=100))
    for _ in range(10):
        P = np.random.uniform(2, 8)
        K = np.random.uniform(0.1, 10.0)
        ecc = np.random.uniform(0, 1)
        w = np.random.uniform(0, 2*np.pi)
        np.testing.assert_allclose(
            keplerian(t, P, K, ecc, w, 0.0, 0.0),
            kepler.keplerian2(t, P, K, ecc, w, 0.0, 0.0)
        )

def test_post_keplerians():
    from kima.postkepler import post_keplerian, post_keplerian_sb2
    
    t = np.linspace(0, 1, 10)
    P, K, q, ecc, w, wdot = 1.0, 1.0, 1.0, 0.0, 0.0, 0.0
    cosi, M1, M2, R1, R2, GR, Tid, Kprec = 0.0, 1.0, 1.0, 1.0, 1.0, False, False, 200

    assert np.isfinite(post_keplerian([0.0],P,K,ecc,w,wdot,0.0,0.0,cosi,M1,M2,R1,GR,Tid,Kprec))
    assert np.isfinite(post_keplerian([0.0],P,K,ecc,w,wdot,0.0,0.0,cosi,M1,M2,R1,True,True,Kprec))
    assert np.isfinite(post_keplerian(t,P,K,ecc,w,wdot,0.0,0.0,cosi,M1,M2,R1,GR,Tid,Kprec)).all()
    assert np.isfinite(post_keplerian(t,P,K,ecc,w,wdot,0.0,0.0,cosi,M1,M2,R1,True,True,Kprec)).all()

    assert np.isfinite(post_keplerian_sb2([0.0],P,K,q,ecc,w,wdot,0.0,0.0,cosi,R1,R2,GR,Tid)).all()
    assert np.isfinite(post_keplerian_sb2([0.0],P,K,q,ecc,w,wdot,0.0,0.0,cosi,R1,R2,True,True)).all()
    assert np.isfinite(post_keplerian_sb2(t,P,K,q,ecc,w,wdot,0.0,0.0,cosi,R1,R2,GR,Tid)).all()
    assert np.isfinite(post_keplerian_sb2(t,P,K,q,ecc,w,wdot,0.0,0.0,cosi,R1,R2,True,True)).all()

    np.testing.assert_allclose(
        post_keplerian([0.0, P/2, P], P, K, ecc, w, wdot,0.0,0.0,cosi,M1,M2,R1,GR,Tid,Kprec),
        [K, -K, K]
    )

    q = 0.5
    np.testing.assert_allclose(
        post_keplerian_sb2([0.0, P/2, P], P, K, q, ecc, w, wdot,0.0,0.0,cosi,R1,R2,GR,Tid),
        ([K, -K, K],[-K/q,K/q,-K/q])
    )

    ecc = 0.1
    np.testing.assert_allclose(
        post_keplerian([0.0, P/2, P], P, K, ecc, w,wdot,0.0,0.0,cosi,M1,M2,R1,GR,Tid,Kprec),
        [K+ecc, -K+ecc, K+ecc]
    )

    np.testing.assert_allclose(
        post_keplerian_sb2([0.0, P/2, P], P, K, q, ecc, w, wdot,0.0,0.0,cosi,R1,R2,GR,Tid),
        ([K*(1+ecc), K*(-1 + ecc), K*(1+ecc)],[-K/q*(1+ecc), -K/q*(-1 + ecc), -K/q*(1+ecc)])
    )
    

    # ecc = 0.1
    # np.testing.assert_allclose(
    #     post_keplerian_sb2([0.0, P/2, P], P, K, ecc, w,wdot,0.0,0.0,cosi,M1,M2,R1,GR,Tid),
    #     [K+ecc, -K+ecc, K+ecc]
    # )


def test_keplerian_etv():
    from kima.kepler import keplerian_etv

    epochs = np.linspace(0, 10, 11, dtype=int)
    P, K, ecc, w, eph1 = 1.0, 1.0, 0.0, np.pi/2, 0.01
    
    assert np.isfinite(keplerian_etv([0.0], P, K, ecc, w, 0.0, eph1))
    assert np.isfinite(keplerian_etv(epochs, P, K, ecc, w, 0.0, eph1)).all()
    np.testing.assert_allclose(
        keplerian_etv([0.0, P/2/eph1, P/eph1], P, K, ecc, w, 0.0, eph1),
        [K, -K, K]
    )

    ecc = 0.1
    cnu1 = -0.19738041725338823
    snu1 = 0.9803269714155979
    np.testing.assert_allclose(
        keplerian_etv([0.0, P/4/eph1, P/2/eph1], P, K, ecc, w, 0.0, eph1),
        [K, K*((1-ecc**2)/(1+ecc*cnu1)*cnu1+ecc), -K]
    )
    
    w=0
    np.testing.assert_allclose(
        keplerian_etv([0.0, P/4/eph1, P/2/eph1], P, K, ecc, w, 0.0, eph1),
        [0, K*((1-ecc**2)**0.5)/(1+ecc*cnu1)*snu1, 0]
    )

def test_keplerian_gaia():
    from kima.kepler import keplerian_gaia

    t = np.linspace(0, 1, 10)
    psi = np.linspace(0,2*np.pi,10)
    P, ecc, A, B, F, G = 1.0, 0.0, 1.0, -1.0, 1.0, -1.0
    
    assert np.isfinite(keplerian_gaia([0.0],[0.0],A,B,F,G,ecc,P,0.0,0.0))
    assert np.isfinite(keplerian_gaia(t,psi,A,B,F,G,ecc,P,0.0,0.0)).all()


    ecc=0.1
    
    np.testing.assert_allclose(
        keplerian_gaia([0.0,P/4 - ecc*P/2/np.pi,P/2],[0.0,0.0,np.pi/2],A,B,F,G,ecc,P,0.0,0.0),
        [1-ecc, (1-ecc**2)**(0.5) - ecc, 1+ecc]
    )


@pytest.mark.parametrize("wdot", [0.0, -5000.0, 100.0, 5000.0])
def test_period_correction(wdot):
    from kima import postkepler as pk
    ARCSEC_YR = np.pi / 180 / 3600 / 365.25  # arcsec/yr -> rad/day
    P = 25.0
    expected = P * (1 + wdot * ARCSEC_YR * P / (2 * np.pi))
    assert pk.period_correction(P, wdot) == pytest.approx(expected, rel=1e-14)


# --- a0fromK / Kfroma0 ------------------------------------------------------

def test_a0fromK_earth_sun_reflex():
    from kima import postkepler as pk
    # P = 1 yr, i = 90 deg, plx = 1000 mas, K = 2*pi*(1 AU * m_earth/M) / yr
    DAY = 86400.0
    a_star_au = 3.0e-6
    K = 2 * np.pi * a_star_au * 149597870700 / (365.25 * DAY)
    assert pk.a0fromK(365.25, K, 0.0, 0.0, 1000.0) == pytest.approx(1000.0 * a_star_au, rel=1e-12)


@pytest.mark.parametrize("ecc", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("cosi", [-0.7, 0.0, 0.7])
def test_a0_K_round_trip(ecc, cosi):
    from kima import postkepler as pk
    P, K, plx = 420.0, 1234.0, 25.0
    a0 = pk.a0fromK(P, K, ecc, cosi, plx)
    assert a0 > 0
    assert pk.Kfroma0(P, a0, ecc, cosi, plx) == pytest.approx(K, rel=1e-12)


def test_Kfroma0_zero_period():
    from kima import postkepler as pk
    assert pk.Kfroma0(0.0, 1.0, 0.1, 0.2, 10.0) == 0.0


@pytest.mark.skip(reason="only for testing")
def test_speed():
    import perfplot
    from kima import keplerian, kepler
    from radvel.kepler import rv_drive
    P, K, w, M0, M0_epoch = 1.0, 1.0, 0.0, 0.0, 0.0
    ecc = 0.2
    perfplot.show(
        #setup=lambda n: np.random.rand(n, n),  # or setup=np.random.rand
        setup=lambda n: np.linspace(0, 1, n),
        kernels=[
            lambda t: keplerian(t, P, K, ecc, w, M0, M0_epoch),
            lambda t: kepler.keplerian2(t, P, K, ecc, w, M0, M0_epoch),
            lambda t: rv_drive(t, [P, 0.0, ecc, w, K]),
        ],
        labels=['kima', 'kima array', 'radvel'],
        equality_check=None,
        n_range=[2**k for k in range(2, 10)],
    )