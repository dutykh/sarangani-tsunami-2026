# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""
Surface displacement of a uniform-slip rectangular fault in an elastic half-space
(Okada, 1985, BSSA 75, 1135-1154), strike- and dip-slip, Chinnery notation.

Local frame: x along strike, y 90 deg counter-clockwise from x (to the LEFT of strike,
i.e. the up-dip side), z up. The fault spans xi in [0, L] along strike and eta in [0, W]
up-dip, measured from its deep edge (reference corner) at depth d (> 0).
U1 = strike slip (left-lateral positive), U2 = dip slip (reverse positive).
Returns ux, uy, uz in the same units as U. nu = Poisson ratio (0.25 -> lambda = mu).
"""
import numpy as np

def _chinnery(f, x, p, L, W, *args):
    return f(x, p, *args) - f(x, p - W, *args) - f(x - L, p, *args) + f(x - L, p - W, *args)

def _terms(xi, eta, q, dip, nu):
    sd, cd = np.sin(dip), np.cos(dip)
    ytil = eta * cd + q * sd
    dtil = eta * sd - q * cd
    R = np.sqrt(xi**2 + eta**2 + q**2)
    X = np.sqrt(xi**2 + q**2)
    a = 1.0 - 2.0 * nu                       # mu / (lambda + mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        if abs(cd) > 1e-6:
            I5 = a * 2.0 / cd * np.arctan((eta * (X + q * cd) + X * (R + X) * sd) / (xi * (R + X) * cd))
            I5 = np.where(np.abs(xi) < 1e-12, 0.0, I5)
            I4 = a / cd * (np.log(R + dtil) - sd * np.log(R + eta))
            I3 = a * (ytil / (cd * (R + dtil)) - np.log(R + eta)) + sd / cd * I4
            I1 = a * (-xi / (cd * (R + dtil))) - sd / cd * I5
        else:                                 # vertical fault
            I1 = -a / 2.0 * xi * q / (R + dtil) ** 2
            I3 = a / 2.0 * (eta / (R + dtil) + ytil * q / (R + dtil) ** 2 - np.log(R + eta))
            I4 = -a * q / (R + dtil)
            I5 = -a * xi * sd / (R + dtil)
        I2 = a * (-np.log(R + eta)) - I3
        th = np.arctan(xi * eta / (q * R))
        th = np.where(np.abs(q) < 1e-12, 0.0, th)
    return sd, cd, ytil, dtil, R, th, I1, I2, I3, I4, I5

def _ss(xi, eta, q, dip, nu, comp):
    sd, cd, ytil, dtil, R, th, I1, I2, I3, I4, I5 = _terms(xi, eta, q, dip, nu)
    if comp == 0: return xi * q / (R * (R + eta)) + th + I1 * sd
    if comp == 1: return ytil * q / (R * (R + eta)) + q * cd / (R + eta) + I2 * sd
    return dtil * q / (R * (R + eta)) + q * sd / (R + eta) + I4 * sd

def _ds(xi, eta, q, dip, nu, comp):
    sd, cd, ytil, dtil, R, th, I1, I2, I3, I4, I5 = _terms(xi, eta, q, dip, nu)
    if comp == 0: return q / R - I3 * sd * cd
    if comp == 1: return ytil * q / (R * (R + xi)) + cd * th - I1 * sd * cd
    return dtil * q / (R * (R + xi)) + sd * th - I5 * sd * cd

def okada85(x, y, d, dip_deg, L, W, U1, U2, nu=0.25):
    dip = np.radians(dip_deg)
    x = np.asarray(x, float); y = np.asarray(y, float)
    p = y * np.cos(dip) + d * np.sin(dip)
    q = y * np.sin(dip) - d * np.cos(dip)
    out = []
    for comp in range(3):
        fs = lambda xi, eta, c=comp: _ss(xi, eta, q, dip, nu, c)
        fd = lambda xi, eta, c=comp: _ds(xi, eta, q, dip, nu, c)
        us = _chinnery(fs, x, p, L, W)
        ud = _chinnery(fd, x, p, L, W)
        out.append(-(U1 * us + U2 * ud) / (2 * np.pi))
    return tuple(out)
