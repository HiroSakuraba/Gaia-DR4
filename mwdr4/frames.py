"""Galactocentric frame, positions, and the linear map from galactocentric
cylindrical velocities to Gaia observables.

Conventions
-----------
* astropy Galactocentric: Sun at x = -R0, Galactic rotation along +y at the Sun.
* phi is measured from the Sun-GC line as seen from the GC (Sun at phi = 0),
  positive towards Galactic rotation.
* v_phi is positive in the direction of Galactic rotation (Sun: v_phi ~ +248 km/s).
"""
from __future__ import annotations

import numpy as np
import astropy.units as u
from astropy.coordinates import CartesianDifferential, Galactocentric, ICRS, SkyCoord

K = 4.740470463533348  # km/s per (mas/yr * kpc)


def galcen_frame(solar: dict) -> Galactocentric:
    R0 = solar["R0_kpc"]
    v_y = -solar["sgrA_pm_l_masyr"] * K * R0  # total v_phi of the Sun
    return Galactocentric(
        galcen_distance=R0 * u.kpc,
        z_sun=solar["z_sun_pc"] * u.pc,
        galcen_v_sun=CartesianDifferential([solar["U_sun_kms"], v_y, solar["W_sun_kms"]] * u.km / u.s),
    )


def positions(ra, dec, dist_kpc, frame: Galactocentric):
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=dist_kpc * u.kpc, frame="icrs")
    g = c.transform_to(frame)
    x, y, z = g.x.to_value(u.kpc), g.y.to_value(u.kpc), g.z.to_value(u.kpc)
    R = np.hypot(x, y)
    phi = np.arctan2(y, -x)
    return x, y, z, R, phi


def _obs_from_galcen(x, y, z, vx, vy, vz, frame):
    g = SkyCoord(x=x * u.kpc, y=y * u.kpc, z=z * u.kpc,
                 v_x=vx * u.km / u.s, v_y=vy * u.km / u.s, v_z=vz * u.km / u.s,
                 frame=frame)
    c = g.transform_to(ICRS())
    return np.stack([c.pm_ra_cosdec.to_value(u.mas / u.yr),
                     c.pm_dec.to_value(u.mas / u.yr),
                     c.radial_velocity.to_value(u.km / u.s)], axis=-1)


def observable_map(x, y, z, frame):
    """Return (J, b) with obs = J @ (v_R, v_phi, v_z) + b for each star.

    obs = (pmra [mas/yr], pmdec [mas/yr], v_los [km/s]).  The map is exactly
    linear in the velocity at fixed position, so four transforms give it.
    """
    phi_std = np.arctan2(y, x)
    eR = np.stack([np.cos(phi_std), np.sin(phi_std), np.zeros_like(x)], -1)
    ephi = np.stack([np.sin(phi_std), -np.cos(phi_std), np.zeros_like(x)], -1)  # rotation sense
    ez = np.stack([np.zeros_like(x), np.zeros_like(x), np.ones_like(x)], -1)
    zero = np.zeros_like(x)
    b = _obs_from_galcen(x, y, z, zero, zero, zero, frame)
    cols = []
    for e in (eR, ephi, ez):
        o = _obs_from_galcen(x, y, z, e[:, 0], e[:, 1], e[:, 2], frame)
        cols.append(o - b)
    J = np.stack(cols, axis=-1)  # (N, 3 obs, 3 vel)
    return J, b


def cylindrical_velocities(ra, dec, dist_kpc, pmra, pmdec, rv, frame):
    """Direct 6D conversion (used for diagnostics and mocks)."""
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=dist_kpc * u.kpc,
                 pm_ra_cosdec=pmra * u.mas / u.yr, pm_dec=pmdec * u.mas / u.yr,
                 radial_velocity=rv * u.km / u.s, frame="icrs")
    g = c.transform_to(frame)
    x, y = g.x.to_value(u.kpc), g.y.to_value(u.kpc)
    vx, vy, vz = (g.v_x.to_value(u.km / u.s), g.v_y.to_value(u.km / u.s), g.v_z.to_value(u.km / u.s))
    p = np.arctan2(y, x)
    vR = vx * np.cos(p) + vy * np.sin(p)
    vphi = vx * np.sin(p) - vy * np.cos(p)
    return vR, vphi, vz
