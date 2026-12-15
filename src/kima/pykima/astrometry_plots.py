""" Plots of Gaia astrometric fits done with kima. """

# plot_astrometry(res, ...)
#     One panel per orbit (KO, TR and fitted planets), each showing
#       * the data, with every *other* model component removed (reference sample),
#       * the orbit of the reference sample (bold),
#       * the orbits of N random posterior samples, each one together with the
#         data as reduced by *that same sample* (faint dots): curves and data
#         stay comparable even though the nuisance parameters (parallax, proper
#         motion, acceleration, scan-angle bias) differ from sample to sample,
#       * posterior summaries (P, e, a0, i) for each orbit.
# 
#     With ``summary=True`` there is a proper motion + parallax panel, an 
#     acceleration panel, a scan-angle-bias panel and the along-scan residuals.
# 
# plot_random_samples_astrometry, astrometry_phase_plot
#     Aliases of the two modes above, for backwards compatibility.


import warnings
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from ..kepler import keplerian_gaia
from .utils import get_parallax_factors, percentile68_ranges_latex
from .analysis import campbell_to_thiele_innes

# times are in days; (proper) motions in mas/yr, mas/yr^2, mas/yr^3
DAY2YR = 1.0 / 365.25  
HALF_PI = 0.5 * np.pi
TWO_PI = 2.0 * np.pi
MJD_TO_JD = 2400000.5
ENS_COLOR = 'tab:blue'
XLABEL = r'$\Delta\alpha\cos\delta$ [mas]'
YLABEL = r'$\Delta\delta$ [mas]'




# ----------------------------------------------------------------------------
# Parameters of one posterior sample
# ----------------------------------------------------------------------------
@dataclass
class Orbit:
    """One photocentre orbit, always stored as Thiele-Innes constants."""
    kind: str  # 'planet', 'KO' or 'TR'
    P: float
    phi: float  # mean anomaly at `epoch`
    e: float
    A: float; B: float; F: float; G: float
    epoch: float

    def along_scan(self, t, psi):
        """
        Along-scan displacement [mas]. This is the same function used by the
        likelihood of the GAIAmodel.
        """
        return keplerian_gaia(t, psi, self.A, self.B, self.F, self.G,
                              self.e, self.P, self.phi, self.epoch)

    def sky(self, t):
        """
        (Delta alpha*, Delta delta) [mas]. With scan angle pi/2 this is RA, with
        scan angle 0 it is Dec
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return (self.along_scan(t, np.full_like(t, HALF_PI)),
                self.along_scan(t, np.zeros_like(t)))

    @property
    def t_peri(self):
        return self.epoch - self.P * self.phi / TWO_PI

    def summary(self):
        """
        [P, e, a0, i] with a0 the photocentre semi-major axis [mas], 
        i in degrees
        """
        u = 0.5 * (self.A**2 + self.B**2 + self.F**2 + self.G**2)
        v = self.A * self.G - self.B * self.F  # = a0^2 cos(i)
        a02 = u + np.sqrt(max(u * u - v * v, 0.0))
        return [
            self.P,
            self.e,
            np.sqrt(a02),
            np.degrees(np.arccos(np.clip(v / a02, -1, 1))),
        ]


@dataclass
class Fit:
    """All the astrometric parameters of one posterior sample"""
    sample: np.ndarray
    orbits: list  # known objects, then transiting planets, then fitted planets
    pm: tuple  # offsets (da, dd) [mas], proper motion (mua, mud) [mas/yr], parallax [mas]
    accel: tuple  # acceleration (a_a, a_d) [mas/yr^2], jerk (j_a, j_d) [mas/yr^3]
    scan: list  # scan-angle bias terms (amplitude, phase, harmonic order)


def get_orbits(res, sample, sort_by_period=True):
    """
    Get orbits from one sample. Fitted planets are sorted by period so the
    panels mean the same thing in every sample
    """
    idx = res.indices
    orbits = []

    if res.KO:  # blocks of nKO values: P, phi, e, a, w, cosi, W
        n, p = res.nKO, sample[idx['KOpars']]
        for i in range(n):
            P, phi, e, a, w, cosi, W = (p[i + j * n] for j in range(7))
            orbits.append(
                Orbit('KO', P, phi, e, *campbell_to_thiele_innes(a, None, W, w, cosi), res.M0_epoch)
            )

    if res.TR:  # blocks of nTR values: P, a, Tc, e, w, cosi, W
        n, p = res.nTR, sample[idx['TRpars']]
        for i in range(n):
            P, a, Tc, e, w, cosi, W = (p[i + j * n] for j in range(7))
            f = HALF_PI - w  # true anomaly at conjunction
            E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
            # phi is the mean anomaly at conjunction, which happens at Tc
            orbits.append(
                Orbit('TR', P, E - e * np.sin(E), e, *campbell_to_thiele_innes(a, None, W, w, cosi), Tc)
            )

    planets = []
    names = 'ABFG' if res.thiele_innes else ('a', 'w', 'cosi', 'W')
    for i in range(_n_planets(res, sample)):
        P, phi, e = (sample[idx[f'planets.{k}']][i] for k in ('P', 'φ', 'e'))
        pars = [sample[idx[f'planets.{k}']][i] for k in names]
        if not res.thiele_innes:
            a, w, cosi, W = pars
            pars = campbell_to_thiele_innes(a, None, W, w, cosi)
        planets.append(Orbit('planet', P, phi, e, *pars, res.M0_epoch))
    if sort_by_period:
        planets.sort(key=lambda o: o.P)
    return orbits + planets


def get_fit(res, sample):
    idx = res.indices
    accel = np.zeros(4)
    if res.n_accel_params:  # (a_a, a_d) or (a_a, a_d, j_a, j_d)
        accel[:res.n_accel_params] = sample[idx['accel_solution']]
    scan = []
    if res.scan_dep_signal:
        m, p = res.n_scan_dep_comps, sample[idx['scan_dep_signal']]
        scan = [(p[j], p[j + m], 2 * j + 3) for j in range(m)]
    return Fit(sample, get_orbits(res, sample), tuple(sample[idx['astrometric_solution']]),
               tuple(accel), scan)


def _n_planets(res, sample):
    return int(np.ravel(sample[res.indices['np']])[0])


def _n_planets_column(res, samples):
    return np.asarray(samples[:, res.indices['np']]).reshape(len(samples), -1)[:, 0]



# ----------------------------------------------------------------------------
# Model: sky-plane contribution of each component
# ----------------------------------------------------------------------------
def component_keys(fit, res):
    return (
        ['pm'] 
        + (['accel'] if res.n_accel_params else [])
        + [f'orbit{k}' for k in range(len(fit.orbits))]
    )


def component_sky(fit, res, key, t, fac=None):
    """(Delta alpha*, Delta delta) [mas] of one model component at times `t`

    Args:
        key: str
            Can be 'pm' (proper motion + parallax, needs fac=(pf_ra, pf_dec)),
            'accel' or 'orbit<k>'

    Returns:
        None if the component cannot be computed
    """
    # days since the reference epoch
    T = np.asarray(t, dtype=float) - res.M0_epoch  
    if key == 'pm':
        if fac is None:
            return None
        da, dd, mua, mud, par = fit.pm
        return da + mua * DAY2YR * T + par * fac[0], dd + mud * DAY2YR * T + par * fac[1]
    if key == 'accel':
        (aa, ad, ja, jd), y = fit.accel, DAY2YR * T
        return 0.5 * aa * y**2 + ja * y**3 / 6, 0.5 * ad * y**2 + jd * y**3 / 6
    return fit.orbits[int(key[len('orbit'):])].sky(t)


def scan_bias(fit, psi):
    """Scan-angle-dependent along-scan signal [mas]"""
    out = np.zeros_like(psi, dtype=float)
    for A, theta, k in fit.scan:
        out += A * np.cos(k * (psi - theta))
    return out


def parallax_factors(res, d, t, at_data=False):
    """(pf_ra, pf_dec) at times `t`
    
    If RA/DEC are unknown (0, 0) this falls back on the along-scan factors,
    which is only possible at the data epochs.
    """
    if res.RA == 0.0 and res.DEC == 0.0:
        return (d.pf * np.sin(d.psi), d.pf * np.cos(d.psi)) if at_data else None
    return get_parallax_factors(res.RA, res.DEC, np.asarray(t) + d.jd_offset)


# ----------------------------------------------------------------------------
# Data as "seen" by one posterior sample
# ----------------------------------------------------------------------------

def make_view(res, d, sample):
    """Data reduced by one posterior sample.

    Returns an object with
      fit    the parameters of the sample
      resid  along-scan O-C [mas] after removing the *whole* model of this sample
      pts    {component: (x, y)}: observed sky position with all the *other*
             components removed, i.e. component(t_i) + resid_i * scan direction_i
    """
    fit = get_fit(res, sample)
    s, c = np.sin(d.psi), np.cos(d.psi)

    # residuals use the along-scan parallax factors, like the likelihood
    own_pf = (d.pf * s, d.pf * c)
    terms = {k: component_sky(fit, res, k, d.t, own_pf) for k in component_keys(fit, res)}
    resid = d.w - scan_bias(fit, d.psi) - sum(x * s + y * c for x, y in terms.values())

    # only for display: use the true parallax ellipse when RA/DEC are known
    terms["pm"] = component_sky(
        fit, res, "pm", d.t, parallax_factors(res, d, d.t, at_data=True)
    )
    pts = {k: (x + resid * s, y + resid * c) for k, (x, y) in terms.items()}
    return SimpleNamespace(fit=fit, resid=resid, pts=pts)


def track(fit, res, d, key, full_orbit=False):
    """
    Smooth sky-plane curve of one component. Orbits are drawn over the time span
    of the data (or over one period if that is shorter or full_orbit=True).
    """
    t0, t1 = d.t.min(), d.t.max()
    if key.startswith('orbit'):
        P = fit.orbits[int(key[len('orbit'):])].P
        t = t0 + np.linspace(0, P if full_orbit else min(P, t1 - t0), 400)
    else:
        t = np.linspace(t0, t1, 400)
    return component_sky(fit, res, key, t, parallax_factors(res, d, t))


# ----------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------

def _title(key, ref, res):
    if key == 'pm':
        return 'proper motion + parallax'
    if key == 'accel':
        return 'acceleration' + (' + jerk' if res.n_accel_params == 4 else '')
    if key == 'scan':
        return 'scan-angle-dependent signal'
    k = int(key[len('orbit'):])
    kind = ref.fit.orbits[k].kind
    return f'photocentre orbit {k + 1}' + ('' if kind == 'planet' else f' ({kind})')


def _summary_lines(x):
    """x: (n_samples, 4) posterior samples of [P, e, a0, i] for one orbit."""
    def line(name, j, unit):
        est = percentile68_ranges_latex(x[:, j], common_exponent=False)
        return f'{name} = {est} {unit}'
    return [line('P', 0, 'd'), line('e', 1, ''), line('$a_0$', 2, 'mas'), line('i', 3, '°')]


def _reference_lines(orbit):
    P, e, a0, inc = orbit.summary()
    return [f'P = {P:.4g} d', f'e = {e:.3g}', f'$a_0$ = {a0:.3g} mas', f'i = {inc:.4g}°']


def _text_legend(ax, title, lines, loc):
    """A legend that only holds text lines (no handles)."""
    leg = ax.legend(
        handles=[Line2D([], [], ls='')] * len(lines), 
        labels=lines, title=title, loc=loc, handlelength=0, handletextpad=0, 
        alignment='left', fontsize=8, title_fontsize=8, framealpha=0.85)
    ax.add_artist(leg)  # keep it when other legends are created on this axes


def _sky_panel(ax, key, ref, views, res, d, opt, orbit_summary=None,
               show_samples_legend=True, show_ref_sample_legend=True):
    # Posterior samples: each curve with the data as reduced by that same sample
    for v in views:
        curve = track(v.fit, res, d, key, opt.full_orbit)
        if curve is not None:
            ax.plot(*curve, color=ENS_COLOR, lw=1, alpha=opt.alpha, zorder=1)
        if opt.ghost:
            ax.scatter(*v.pts[key], s=4, color=ENS_COLOR, alpha=opt.alpha, lw=0, zorder=1)

    # Reference sample: bold curve, data with error bars along the scan direction
    x, y = ref.pts[key]
    s, c = np.sin(d.psi), np.cos(d.psi)
    centre = np.stack([x, y], axis=-1)[:, None, :]
    half = np.stack([opt.sig * s, opt.sig * c], axis=-1)[:, None, :]
    bars = np.concatenate([centre - half, centre + half], axis=1)  # (N, 2, 2)
    lc = LineCollection(bars, cmap=opt.cmap, norm=opt.norm, alpha=0.7, lw=1.2, zorder=4)
    lc.set_array(d.t)
    ax.add_collection(lc)
    ax.scatter(x, y, c=d.t, cmap=opt.cmap, norm=opt.norm, s=18, edgecolor='k', lw=0.3, zorder=5)

    xs, ys = [bars[..., 0]], [bars[..., 1]]
    curve = track(ref.fit, res, d, key, opt.full_orbit)
    if curve is not None:
        ax.plot(*curve, color='k', lw=1.8, zorder=3)
        k = len(curve[0]) // 2
        ax.annotate('', xy=(curve[0][k + 5], curve[1][k + 5]), xytext=(curve[0][k], curve[1][k]),
                    arrowprops=dict(arrowstyle='-|>', color='k', mutation_scale=14), zorder=6)
        xs.append(curve[0]), ys.append(curve[1])

    if key.startswith('orbit'):
        k = int(key[len('orbit'):])
        ax.plot(0, 0, 'x', color='0.4', zorder=2)  # centre of mass
        xp, yp = ref.fit.orbits[k].sky(ref.fit.orbits[k].t_peri)
        ax.plot([0, xp[0]], [0, yp[0]], ':', color='0.4', zorder=2)  # to periastron
        xs.append(np.array([0.0, xp[0]])), ys.append(np.array([0.0, yp[0]]))
        if orbit_summary is not None and show_samples_legend:
            _text_legend(ax, 'posterior samples', _summary_lines(orbit_summary[:, k, :]), 'upper left')
        if show_ref_sample_legend:
            _text_legend(ax, opt.ref_title, _reference_lines(ref.fit.orbits[k]), 'upper right')

    # limits from the reference only, so one crazy posterior sample doesn't
    # destroy the plot (a square box with equal ranges in x and y gives equal
    # scales: e and i look right)
    x_all = np.concatenate([np.ravel(a) for a in xs])
    y_all = np.concatenate([np.ravel(a) for a in ys])
    xc, yc = 0.5 * (x_all.max() + x_all.min()), 0.5 * (y_all.max() + y_all.min())
    half = 0.55 * max(np.ptp(x_all), np.ptp(y_all))
    ax.set_xlim(xc + half, xc - half)  # RA increases to the left
    ax.set_ylim(yc - half, yc + half)
    ax.set_box_aspect(1)
    ax.set(xlabel=XLABEL, ylabel=YLABEL)


def _scan_panel(ax, ref, views, d, opt):
    psis = np.linspace(-np.pi, np.pi, 400)
    for v in views:
        ax.plot(psis, scan_bias(v.fit, psis), color=ENS_COLOR, lw=1, alpha=opt.alpha, zorder=1)
    ax.plot(psis, scan_bias(ref.fit, psis), color='k', lw=1.8, zorder=3)
    y = ref.resid + scan_bias(ref.fit, d.psi)  # O-C with the bias term put back
    ax.errorbar(d.psi, y, yerr=opt.sig, fmt='none', ecolor='0.6', alpha=0.7, zorder=2)
    ax.scatter(d.psi, y, c=d.t, cmap=opt.cmap, norm=opt.norm, s=18, zorder=4)
    ax.axhline(0, color='0.5', lw=0.8, zorder=0)
    ax.set(xlabel=r'$\psi$ [rad]', ylabel='Along-scan O-C [mas]')


def _residual_panel(ax, ref, d, opt, time_label):
    r = ref.resid
    ax.axhline(0, color='0.5', lw=0.8, zorder=1)
    ax.errorbar(d.t, r, yerr=opt.sig, fmt='none', ecolor='0.6', alpha=0.7, zorder=2)
    ax.scatter(d.t, r, c=d.t, cmap=opt.cmap, norm=opt.norm, s=18, zorder=3)
    txt = rf'rms = {np.sqrt(np.mean(r**2)):.3g} mas,  $\chi^2$/N = {np.mean((r / opt.sig)**2):.3g}'
    ax.text(0.01, 0.95, txt, transform=ax.transAxes, va='top', fontsize=8,
            bbox=dict(boxstyle='round', fc='w', ec='0.8', alpha=0.85))
    ax.set(xlabel=time_label, ylabel='Along-scan residuals [mas]')


# ----------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------

def plot_astrometry(res, Np=None, nsamples=30, *, summary=False, samples=None,
                    ref_sample=None, full_orbit=False, show_sample_data=True,
                    include_jitter=False, show_legend=True, show_samples_legend=True, 
                    show_ref_sample_legend=True, seed=None, axs=None,
                    colormap='plasma', colorbar=True, return_colorbar=False,
                    ):
    """Plot a Gaia astrometric fit.

    Parameters
    ----------
    res : KimaResults
        kima results object
    Np : int, optional
        Number of fitted planets. Default is that of the maximum-likelihood
        sample. Only posterior samples with this many planets are used.
    nsamples : int
        Number of random posterior samples to overlay.
    summary : bool
        Also draw the proper motion + parallax, acceleration and scan-angle-bias
        panels and the along-scan residuals.
    samples : array, optional
        Posterior samples to draw from instead of `res.posterior_sample`.
    ref_sample : array, optional
        Sample used for the bold curves and the plotted data. Default: the
        maximum-likelihood sample (with `Np` planets).
    full_orbit : bool
        Draw one full period of each orbit, not only the part covered by the data.
    show_sample_data : bool
        Draw the data as reduced by every posterior sample.
    include_jitter : bool
        Add the (reference) jitter in quadrature to the error bars.
    colorbar : bool
        Whether to show a colorbar for time.
    axs : list of Axes, optional
        Where to draw the orbit panels (only when `summary=False`).

    Returns
    -------
    fig, axs
    """
    rng = np.random.default_rng(seed)

    g = res.GAIAdata
    d = SimpleNamespace(t=np.asarray(g.t, float), w=np.asarray(g.w, float),
                        sig=np.asarray(g.wsig, float), psi=np.asarray(g.psi, float),
                        pf=np.asarray(g.pf, float))
    d.jd_offset = 0.0 if d.t.min() > 2.4e6 else MJD_TO_JD  # kima's Gaia times are MJD
    time_label = 'JD' if d.jd_offset == 0 else 'MJD'

    # Reference and posterior samples (all with the same number of planets)
    ref_is_default = ref_sample is None
    if ref_is_default:
        ref_sample = res.maximum_likelihood_sample(Np=Np, printit=False)
    Np = _n_planets(res, ref_sample)
    pool = np.atleast_2d(res.posterior_sample if samples is None else samples)
    pool = pool[_n_planets_column(res, pool) == Np]
    chosen = pool[rng.choice(len(pool), min(nsamples, len(pool)), replace=False)]

    ref = make_view(res, d, ref_sample)
    views = [make_view(res, d, s) for s in chosen]

    # Panels
    n_orbits = len(ref.fit.orbits)
    keys = [f'orbit{k}' for k in range(n_orbits)]

    if summary:
        keys = (
            ['pm'] 
            + (['accel'] if res.n_accel_params else []) 
            + keys
            + (['scan'] if res.scan_dep_signal else [])
        )
        if res.RA == 0.0 and res.DEC == 0.0:
            warnings.warn('RA and DEC are set to 0: the parallax ellipse cannot be drawn')

    elif n_orbits == 0:
        raise ValueError('No orbits to plot: choose a higher Np')

    n = len(keys)
    ncols = 2 if n == 4 else min(n, 3)
    nrows = -(-n // ncols)
    if axs is None:
        fig = plt.figure(
            figsize=(4.6 * ncols, 4.4 * nrows + (2.4 if summary else 0)),
            layout='compressed' if colorbar else 'constrained'
        )
        gs = fig.add_gridspec(
            nrows + summary, ncols, height_ratios=[1] * nrows + [0.5] * summary
        )
        axs = [fig.add_subplot(gs[i // ncols, i % ncols]) for i in range(n)]
        resax = fig.add_subplot(gs[-1, :]) if summary else None
    else:
        fig = [ax.figure for ax in axs if ax][0]
        resax = None

    jitter = float(np.ravel(ref_sample[res.indices['jitter']])[0]) if include_jitter else 0.0

    ref_label = 'max-likelihood sample' if ref_is_default else 'reference sample'

    opt = SimpleNamespace(
        ref_title=ref_label,
        cmap=colormap, norm=Normalize(d.t.min(), d.t.max()), sig=np.hypot(d.sig, jitter),
        full_orbit=full_orbit, ghost=show_sample_data,
        alpha=float(np.clip(4 / max(len(views), 1), 0.06, 0.5)))

    # Posterior summary of every orbit, from (up to) 2000 samples
    orbit_summary = None
    if n_orbits:
        few = pool if len(pool) <= 2000 else pool[rng.choice(len(pool), 2000, replace=False)]
        orbit_summary = np.array([[o.summary() for o in get_orbits(res, smp)] for smp in few])
        # shape (n_samples, n_orbits, 4): P, e, a0, i

    for ax, key in zip(axs, keys):
        if ax is None:
            continue
        if key == 'scan':
            _scan_panel(ax, ref, views, d, opt)
        else:
            _sky_panel(ax, key, ref, views, res, d, opt, orbit_summary,
                       show_samples_legend, show_ref_sample_legend)
        ax.set_title(_title(key, ref, res), fontsize=10)
    if resax is not None:
        _residual_panel(resax, ref, d, opt, time_label)

    ref_label = 'max-likelihood sample' if ref_is_default else 'reference sample'

    if show_legend:
        handles = [Line2D([], [], color='k', lw=1.8, label=ref_label)]
        if len(views) > 0:
            handles.append(Line2D([], [], color=ENS_COLOR, lw=1, label=f'{len(views)} posterior samples'))
        handles.append(Line2D([], [], marker='o', ls='', mfc='0.7', mec='k', mew=0.3, label='Gaia (O-C + component)'))
        for ax in axs:
            if ax is None:
                continue
            ax.legend(handles=handles, loc='lower left', fontsize=7, framealpha=0.85)
            break

    if colorbar:
        fig.colorbar(
            ScalarMappable(norm=opt.norm, cmap=colormap), 
            ax=list(filter(None, axs)) + ([resax] if resax else []),
            label=time_label, shrink=0.9
        )

    if return_colorbar:
        return fig, axs, ScalarMappable(norm=opt.norm, cmap=colormap)
    return fig, axs


# Backwards-compatible names
plot_random_samples_astrometry = partial(plot_astrometry, summary=False)
astrometry_phase_plot = partial(plot_astrometry, summary=True, colorbar=False)
