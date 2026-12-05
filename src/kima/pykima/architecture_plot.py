"""
"Architecture" plots: all the planets of a system, in 3D, in one small panel.
Heavily inspired by https://arxiv.org/abs/2612.06266.

Needs fits that constrain inclination and node of the planets (P, e, w, i, W),
e.g. the Gaia models; it cannot be done with RVs only.

How it works
------------
1. Each planet gets a 3D orbit from (P, e, w, i, W); the semi-major axis comes from
   Kepler's third law with the stellar mass (planet masses are neglected).
2. Everything is rotated into the frame of the *outermost* planet of the reference
   (max-likelihood) sample: that orbit lies in a fixed plane with its pericentre
   along +x. Mutual inclinations then appear as tilted ellipses.
3. The frame is viewed at a shallow elevation (`view_elevation`), so coplanar
   orbits look like thin ellipses.
4. Bold ellipses: reference sample. Faint ellipses: posterior draws, in the *same*
   frame (so the uncertainty of the outer orbit is visible too). The star is the
   yellow dot and the coloured dots mark the pericentres.

plot_architecture(res, ax)   one system
plot_architectures(results)  grid of systems, with a colour key
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FLAT = ['#66c2a5', '#4aa3a8', '#3d85b0', '#2166ac']  # greens -> blues
INCLINED = ['#fdae61', '#f4834a', '#e8553c', '#d7301f']  # oranges -> reds
STAR_COLOR = 'yellow'


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------

def get_system(res, sample, star_mass):
    """Orbital geometry of the fitted planets of one sample, sorted by period.

    Returns a dict with arrays over planets: a [au], e, and the unit vectors
    Ph (towards pericentre) and Qh (90 deg ahead in the orbit), shape (3, n),
    in the sky frame (north, east, line of sight).

    This is the only function that knows how the parameters are stored. It
    needs 'planets.P', 'planets.e', 'planets.w', 'planets.cosi' (or 'planets.i')
    and 'planets.W' in `res.indices` (angles in radians).
    """
    idx = res.indices
    n = int(np.ravel(sample[idx['np']])[0])

    def col(*names):
        for k in names:
            if f'planets.{k}' in idx:
                return np.asarray(sample[idx[f'planets.{k}']], float)[:n]
        raise KeyError(f'none of planets.{names} found in res.indices: '
                       'this model does not fit the orbital inclination/node?')

    P, e, w, W = col('P'), col('e'), col('w', 'ω'), col('W', 'Ω')
    inc = np.arccos(col('cosi')) if 'planets.cosi' in idx else col('i', 'inc')

    o = np.argsort(P)
    P, e, w, inc, W = P[o], e[o], w[o], inc[o], W[o]
    cw, sw, cW, sW, ci, si = np.cos(w), np.sin(w), np.cos(W), np.sin(W), np.cos(inc), np.sin(inc)
    return dict(
        a=(star_mass * (P / 365.25) ** 2) ** (1 / 3), e=e,
        Ph=np.array([cw * cW - sw * sW * ci, cw * sW + sw * cW * ci, sw * si]),
        Qh=np.array([-sw * cW - cw * sW * ci, -sw * sW + cw * cW * ci, cw * si]))


def reference_frame(system):
    """Rows: pericentre direction, 90 deg ahead, and normal of the outermost orbit."""
    Ph, Qh = system['Ph'][:, -1], system['Qh'][:, -1]
    return np.vstack([Ph, Qh, np.cross(Ph, Qh)])


def project(system, k, R, E, elevation):
    """2D plot coordinates of planet k at eccentric anomalies E (frame R, viewed from
    `elevation` degrees above the reference plane)."""
    a, e, Ph, Qh = system['a'][k], system['e'][k], system['Ph'][:, k], system['Qh'][:, k]
    r = a * ((np.cos(E) - e) * Ph[:, None] + np.sqrt(1 - e * e) * np.sin(E) * Qh[:, None])
    u, v, w = R @ r
    el = np.radians(elevation)
    return u, v * np.sin(el) + w * np.cos(el)


def mutual_inclinations(res, samples, star_mass):
    """Angles [deg] between the orbital planes of consecutive planets (sorted by
    period): array (n_samples, n_planets - 1)."""
    out = []
    for s in samples:
        sys_ = get_system(res, s, star_mass)
        N = np.cross(sys_['Ph'], sys_['Qh'], axis=0)
        out.append(np.degrees(np.arccos(np.clip((N[:, :-1] * N[:, 1:]).sum(0), -1, 1))))
    return np.array(out)


def _colors(palette, n):
    anchors = FLAT if palette == 'flat' else INCLINED
    if n <= len(anchors):
        return anchors[:n]
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('p', anchors)
    return [cmap(x) for x in np.linspace(0, 1, n)]


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def plot_architecture(res, ax=None, Np=None, nsamples=20, ref_sample=None, star_mass=None,
                      view_elevation=15.0, palette='auto', hot_deg=1.0, title=None, seed=None):
    """Draw the architecture of one system.

    Parameters
    ----------
    res : kima results with planets that have inclination and node
    Np : int, optional
        Number of planets. Default: that of the max-likelihood sample. Only
        posterior samples with this many planets are used.
    nsamples : int
        Posterior draws to overlay.
    ref_sample : array, optional
        Sample for the bold orbits and for the reference frame (default: the
        max-likelihood sample).
    star_mass : float, optional
        [Msun] for the semi-major axes. Default: `res.star_mass` if it exists, else 1.
    view_elevation : float
        Viewing angle above the reference plane [deg]: 90 is face-on, small values
        flatten the orbits and exaggerate mutual inclinations.
    palette : 'auto', 'flat' or 'inclined'
        'auto' uses 'inclined' if, for any pair of consecutive planets, the 0.135th
        percentile (the 3-sigma lower bound) of their mutual inclination is larger
        than `hot_deg` degrees, and 'flat' otherwise.
    """
    rng = np.random.default_rng(seed)
    if ax is None:
        ax = plt.figure(figsize=(4, 2.4)).add_subplot()
    if star_mass is None:
        star_mass = getattr(res, 'star_mass', 1.0)

    if ref_sample is None:
        ref_sample = res.maximum_likelihood_sample(Np=Np, printit=False)
    ref = get_system(res, ref_sample, star_mass)
    n = len(ref['a'])
    if n == 0:
        raise ValueError('No planets to plot: choose a higher Np.')

    pool = np.atleast_2d(res.posterior_sample)
    nps = np.asarray(pool[:, res.indices['np']]).reshape(len(pool), -1)[:, 0]
    pool = pool[nps == n]
    draws = pool[rng.choice(len(pool), min(nsamples, len(pool)), replace=False)]

    if palette == 'auto':
        palette = 'flat'
        if n > 1:
            few = pool if len(pool) <= 2000 else pool[rng.choice(len(pool), 2000, replace=False)]
            low = np.percentile(mutual_inclinations(res, few, star_mass), 0.135, axis=0)
            palette = 'inclined' if np.any(low > hot_deg) else 'flat'
    colors = _colors(palette, n)

    R = reference_frame(ref)
    E = np.linspace(0, 2 * np.pi, 200)

    for s in draws:  # posterior draws, in the frame of the reference sample
        sys_ = get_system(res, s, star_mass)
        for k in range(n):
            ax.plot(*project(sys_, k, R, E, view_elevation), color=colors[k], lw=1,
                    alpha=0.15, zorder=1, solid_capstyle='round')

    xs, ys = [np.zeros(1)], [np.zeros(1)]
    for k in reversed(range(n)):  # outermost first, so that inner orbits stay visible
        x, y = project(ref, k, R, E, view_elevation)
        ax.plot(x, y, color=colors[k], lw=2.5, zorder=2 + (n - k), solid_capstyle='round')
        xp, yp = project(ref, k, R, np.zeros(1), view_elevation)  # pericentre
        ax.plot(xp, yp, 'o', ms=5, mfc=colors[k], mec='k', mew=0.8, zorder=20)
        xs.append(x), ys.append(y)
    ax.plot(0, 0, 'o', ms=4, mfc=STAR_COLOR, mec='k', mew=0.8, zorder=30)

    # Limits from the reference orbits; keep a minimum height so flat systems stay visible
    x, y = np.concatenate(xs), np.concatenate(ys)
    xc, yc = 0.5 * (x.max() + x.min()), 0.5 * (y.max() + y.min())
    hx = 0.58 * np.ptp(x)
    hy = max(0.58 * np.ptp(y), 0.3 * hx)
    ax.set_xlim(xc - hx, xc + hx)
    ax.set_ylim(yc - hy, yc + hy)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_architectures(results, names=None, ncols=4, figwidth_per_col=3.0, **kwargs):
    """Grid of systems (one result each), with the colour key in the last cell.
    `kwargs` are passed to `plot_architecture`."""
    if not isinstance(results, (list, tuple)):
        results = [results]
    names = names if names is not None else [None] * len(results)
    nrows = -(-(len(results) + 1) // ncols)  # +1: a cell for the key
    fig, axs = plt.subplots(nrows, ncols, squeeze=False, layout='constrained',
                            figsize=(figwidth_per_col * ncols, 0.45 * figwidth_per_col * nrows + 0.5))
    cells = axs.ravel()
    for ax, res, name in zip(cells, results, names):
        plot_architecture(res, ax, title=name, **kwargs)
    for ax in cells[len(results):]:
        ax.axis('off')
    key = cells[-1]
    for title, anchors, loc in (('Flat', FLAT, 'center left'), ('Inclined', INCLINED, 'center right')):
        leg = key.legend([Line2D([], [], color=c, lw=3) for c in anchors],
                         [str(i + 1) for i in range(len(anchors))],
                         title=title, loc=loc, fontsize=8, title_fontsize=8)
        key.add_artist(leg)
    key.text(0.5, 0.0, 'planets numbered by period', ha='center', va='bottom',
             fontsize=7, transform=key.transAxes)
    return fig, axs
