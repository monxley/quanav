"""Generate assets/banner.svg: anomaly-map contour lines + wordmark. Run from repo root."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quanav import PROJECT_NAME
from quanav.maps import synthetic_map

W, H = 1280, 360
m = synthetic_map(size_m=40_000, spacing_m=100, std_nt=100, corr_len_m=2500, seed=5)
sub = m.values[60:60 + 113, 0:400]  # ~ W:H aspect
cs = plt.contour(np.linspace(0, W, sub.shape[1]), np.linspace(0, H, sub.shape[0]), sub, levels=18)
paths = []
for lev, segs in zip(cs.levels, cs.allsegs, strict=True):
    for seg in segs:
        if len(seg) < 8:
            continue
        d = "M" + " L".join(f"{x:.1f},{H - y:.1f}" for x, y in seg[::2])
        op = 0.10 + 0.22 * (lev - cs.levels.min()) / (np.ptp(cs.levels) or 1)
        paths.append(f'<path d="{d}" fill="none" stroke="#3e7a5f" stroke-opacity="{op:.2f}" stroke-width="1"/>')
plt.close("all")

# flight track: straight then a lawn-mower turn, as a thin orange line with a dot
track = "M 760,300 L 960,120 A 40,40 0 0 1 1016,176 L 836,338"
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"
 aria-label="{PROJECT_NAME}: GNSS-denied navigation on low-cost sensors and open magnetic maps">
  <rect width="{W}" height="{H}" fill="#1B2A4A"/>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#0d1526" opacity="0.55"/>
  <g>{''.join(paths)}</g>
  <path d="{track}" fill="none" stroke="#ff6a2b" stroke-width="2" stroke-dasharray="1 0"/>
  <path d="M 760,300 L 980,96" fill="none" stroke="#e8ecf3" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="4 6"/>
  <circle cx="836" cy="338" r="5" fill="#ff6a2b"/>
  <circle cx="760" cy="300" r="3" fill="#e8ecf3"/>
  <g font-family="'IBM Plex Sans','Inter','Segoe UI',Helvetica,Arial,sans-serif" fill="#e8ecf3">
    <text x="64" y="150" font-size="84" font-weight="600" letter-spacing="-2">{PROJECT_NAME.lower()}</text>
    <text x="68" y="200" font-size="22" fill="#c9d3e3">GPS-free navigation for drones and light aircraft</text>
    <text x="68" y="232" font-size="22" fill="#c9d3e3">on low-cost sensors and open magnetic maps</text>
    <rect x="68" y="262" width="4" height="40" fill="#ff6a2b"/>
    <text x="84" y="279" font-size="15" fill="#8a93a6" font-family="'IBM Plex Mono',Menlo,Consolas,monospace">benchmarked against simulated quantum sensors</text>
    <text x="84" y="299" font-size="15" fill="#8a93a6" font-family="'IBM Plex Mono',Menlo,Consolas,monospace">research prototype · simulation · not for flight use</text>
  </g>
</svg>
'''
Path("assets").mkdir(exist_ok=True)
Path("assets/banner.svg").write_text(svg)
print("wrote assets/banner.svg", len(svg) // 1024, "KiB")
