"""Newtonian circular-speed curves of baryonic components (v^2 in (km/s)^2).

* Tabulated surface density (gas, or a measured stellar profile): the disc is
  split into rings, and the exact potential of a ring (complete elliptic
  integral) is differentiated numerically. A small vertical softening h stands
  in for the disc's thickness and removes the logarithmic singularity at each
  ring.
* Exponential disc: Freeman (1970) razor-thin formula.
* Sersic bulge: spherical, deprojected with the Prugniel & Simien (1997)
  approximation, b_n = 1.9992 n - 0.3271 (as used by Chemin et al. 2009).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipk, gammainc, i0, i1, k0, k1

G = 4.30091e-6  # kpc (km/s)^2 / Msun


def ring_masses(R_tab, sigma_msun_pc2):
    """Annulus masses for a tabulated surface density (midpoint edges)."""
    R = np.asarray(R_tab, float)
    s = np.asarray(sigma_msun_pc2, float)
    edges = np.concatenate([[0.0], 0.5 * (R[1:] + R[:-1]), [R[-1] + 0.5 * (R[-1] - R[-2])]])
    area_kpc2 = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    return R, s * 1e6 * area_kpc2


def _ring_potential(R, a, m, h):
    S2 = (R + a) ** 2 + h**2
    k2 = 4.0 * R * a / S2
    return -2.0 * G * m * ellipk(np.clip(k2, 0, 1 - 1e-15)) / (np.pi * np.sqrt(S2))


def disc_v2_tabulated(R_eval, R_tab, sigma_msun_pc2, h_kpc=0.02, sub=8):
    """v^2 in the midplane of a disc with tabulated surface density.

    Each tabulated annulus is split into `sub` thinner rings (linear
    interpolation of Sigma) so the result is smooth between table points.
    """
    R_tab = np.asarray(R_tab, float)
    sig = np.asarray(sigma_msun_pc2, float)
    rmax = R_tab[-1] + 0.5 * (R_tab[-1] - R_tab[-2])
    fine = np.linspace(0, rmax, sub * len(R_tab) + 1)
    mid = 0.5 * (fine[1:] + fine[:-1])
    s_fine = np.interp(mid, R_tab, sig, left=sig[0], right=0.0)
    m = s_fine * 1e6 * np.pi * (fine[1:] ** 2 - fine[:-1] ** 2)
    R_eval = np.atleast_1d(np.asarray(R_eval, float))
    dR = 1e-4 * np.maximum(R_eval, 1e-3)
    phi_p = _ring_potential((R_eval + dR)[:, None], mid[None, :], m[None, :], h_kpc).sum(1)
    phi_m = _ring_potential((R_eval - dR)[:, None], mid[None, :], m[None, :], h_kpc).sum(1)
    return R_eval * (phi_p - phi_m) / (2 * dR)


def exp_disc_v2(R, M, Rd):
    """Freeman (1970) razor-thin exponential disc."""
    R = np.asarray(R, float)
    y = np.maximum(R, 1e-6) / (2 * Rd)
    sigma0 = M / (2 * np.pi * Rd**2)
    return 4 * np.pi * G * sigma0 * Rd * y**2 * (i0(y) * k0(y) - i1(y) * k1(y))


def sersic_bulge_v2(R, M, Re, n):
    """Spherical Sersic bulge, Prugniel-Simien deprojection."""
    R = np.maximum(np.asarray(R, float), 1e-6)
    b = 1.9992 * n - 0.3271
    p = 1.0 - 0.6097 / n + 0.05463 / n**2
    menc = M * gammainc((3.0 - p) * n, b * (R / Re) ** (1.0 / n))
    return G * menc / R


def exp_scale_length(R, sigma, R_min, R_max):
    """Exponential scale length from a straight-line fit to ln Sigma."""
    R = np.asarray(R, float)
    sigma = np.asarray(sigma, float)
    m = (R >= R_min) & (R <= R_max) & (sigma > 0)
    slope = np.polyfit(R[m], np.log(sigma[m]), 1)[0]
    return -1.0 / slope
