"""Magnetic anomaly maps: synthetic generator and an EMAG2v3 CSV loader."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EARTH_R = 6_371_000.0


@dataclass
class AnomalyMap:
    """Regular grid of total-field anomaly values (nT) in a local N/E frame (m)."""

    north: np.ndarray   # (ny,) increasing, metres
    east: np.ndarray    # (nx,) increasing, metres
    values: np.ndarray  # (ny, nx) nT

    def __post_init__(self):
        self._dn = float(self.north[1] - self.north[0])
        self._de = float(self.east[1] - self.east[0])
        gn, ge = np.gradient(self.values, self._dn, self._de)
        self._gn, self._ge = gn, ge

    def _interp(self, grid, n, e):
        fn = (np.asarray(n) - self.north[0]) / self._dn
        fe = (np.asarray(e) - self.east[0]) / self._de
        fn = np.clip(fn, 0, len(self.north) - 1.000001)
        fe = np.clip(fe, 0, len(self.east) - 1.000001)
        i, j = np.floor(fn).astype(int), np.floor(fe).astype(int)
        tn, te = fn - i, fe - j
        return ((1 - tn) * (1 - te) * grid[i, j] + tn * (1 - te) * grid[i + 1, j]
                + (1 - tn) * te * grid[i, j + 1] + tn * te * grid[i + 1, j + 1])

    def value(self, n, e):
        return self._interp(self.values, n, e)

    def gradient(self, n, e):
        return self._interp(self._gn, n, e), self._interp(self._ge, n, e)

    def contains(self, n, e) -> bool:
        return bool(self.north[0] <= n <= self.north[-1] and self.east[0] <= e <= self.east[-1])


def synthetic_map(size_m: float = 80_000.0, spacing_m: float = 200.0, std_nt: float = 260.0,
                  corr_len_m: float = 22_000.0, seed: int = 0) -> AnomalyMap:
    """Gaussian random field with a Gaussian spectrum. Synthetic, not real geology.

    Defaults mimic EMAG2v3 at 4 km altitude over the Urals (Ekaterinburg window):
    std 262 nT and median |grad| 13.8 nT/km (physics memo of the team, section 2.2).
    With ``corr_len_m = 22 km`` this generator gives a 1/e autocorrelation length of
    about 31 km and a median gradient of about 14 nT/km. The old defaults
    (100 nT, 3 km) were much more informative than the real global grid.
    """
    n = int(size_m / spacing_m) + 1
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, n))
    k = np.fft.fftfreq(n, d=spacing_m) * 2 * math.pi
    kk = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    spec = np.exp(-(kk * corr_len_m) ** 2 / 4.0)
    field = np.real(np.fft.ifft2(np.fft.fft2(white) * spec))
    field = (field - field.mean()) / field.std() * std_nt
    axis = np.arange(n) * spacing_m - size_m / 2
    return AnomalyMap(axis.copy(), axis.copy(), field)


def load_emag2_csv(path: str | Path, lat0: float, lon0: float, half_size_deg: float = 0.5,
                   lon_col: int = 2, lat_col: int = 3, value_col: int = 5,
                   nodata: float = 99999.0) -> AnomalyMap:
    """Load a lat/lon window from the EMAG2v3 CSV into a local N/E grid.

    Default columns follow the EMAG2v3 CSV layout (i, j, lon, lat, sea-level,
    upward-continued 4 km, code, error); check the readme that ships with
    the data and pass other column indices if needed. EMAG2v3 is NOAA data
    and is marked "Not to be used for navigation" by NCEI.
    """
    lats, lons, vals = [], [], []
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            try:
                lon, lat, v = float(row[lon_col]), float(row[lat_col]), float(row[value_col])
            except (ValueError, IndexError):
                continue
            if lon > 180:
                lon -= 360
            if abs(lat - lat0) <= half_size_deg and abs(lon - lon0) <= half_size_deg and v != nodata:
                lats.append(lat), lons.append(lon), vals.append(v)
    if len(vals) < 4:
        raise ValueError("not enough EMAG2 cells inside the requested window")
    ulat, ulon = np.unique(lats), np.unique(lons)
    grid = np.full((len(ulat), len(ulon)), np.nan)
    ii, jj = np.searchsorted(ulat, lats), np.searchsorted(ulon, lons)
    grid[ii, jj] = vals
    if np.isnan(grid).any():
        grid = np.where(np.isnan(grid), np.nanmean(grid), grid)
    north = (ulat - lat0) * math.pi / 180 * EARTH_R
    east = (ulon - lon0) * math.pi / 180 * EARTH_R * math.cos(math.radians(lat0))
    return AnomalyMap(north, east, grid)
