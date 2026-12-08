"""Figures in the project palette: navy #1B2A4A, green #1F4D3A, orange accent #ff6a2b."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .sim import MonteCarloResult

BG = "#0d1526"
NAVY = "#1B2A4A"
GREEN = "#1F4D3A"
ORANGE = "#ff6a2b"
INK = "#e8ecf3"
MUTED = "#8a93a6"

MAP_CMAP = LinearSegmentedColormap.from_list("quanav", ["#0b1222", NAVY, GREEN, "#3e7a5f", "#c9d6c2"])


def _style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#2a3756")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.grid(True, color="#1f2a44", lw=0.6)


def error_plot(res: MonteCarloResult, out: Path, title: str | None = None) -> list[Path]:
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    fig.patch.set_facecolor(BG)
    _style(ax)
    st = max(1, len(res.t) // 900)  # keep SVG small
    tmin = res.t[::st] / 60.0
    for p in res.profiles:
        med, p90 = res.median[p.key][::st], res.p90[p.key][::st]
        lw = 2.6 if p.key == "mems_magnav" else 1.8
        ax.fill_between(tmin, med, p90, color=p.color, alpha=0.13, lw=0)
        ax.plot(tmin, med, color=p.color, lw=lw, label=p.label)
    ax.set_yscale("log")
    ax.set_ylim(1, None)
    ax.set_xlim(0, tmin[-1])
    ax.set_xlabel("time since GNSS loss, min")
    ax.set_ylabel("horizontal position error, m (simulated)")
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9)
    for txt in leg.get_texts():
        txt.set_color(INK)
    sc = res.scenario
    ax.set_title(title or f"Simulated GNSS outage — {sc.name}: median of {sc.runs} runs, band to 90th percentile",
                 color=INK, fontsize=10.5, loc="left", pad=10)
    fig.text(0.99, 0.01, "SIMULATED · synthetic anomaly map · not flight data", color=MUTED,
             fontsize=7.5, ha="right", va="bottom")
    fig.tight_layout()
    paths = []
    for ext in ("svg", "png"):
        p = out / f"error_vs_time.{ext}"
        fig.savefig(p, facecolor=BG)
        paths.append(p)
    plt.close(fig)
    return paths


def trajectory_plot(res: MonteCarloResult, out: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
    fig.patch.set_facecolor(BG)
    _style(ax)
    m = res.amap
    pad = 4000
    tr = res.traj.pos
    nlo, nhi = tr[:, 0].min() - pad, tr[:, 0].max() + pad
    elo, ehi = tr[:, 1].min() - pad, tr[:, 1].max() + pad
    ax.imshow(m.values, origin="lower", cmap=MAP_CMAP, alpha=0.9,
              extent=[m.east[0] / 1e3, m.east[-1] / 1e3, m.north[0] / 1e3, m.north[-1] / 1e3])
    ax.plot(tr[:, 1] / 1e3, tr[:, 0] / 1e3, color="white", lw=1.4, label="true path")
    st = max(1, len(tr) // 1500)
    tr = tr[::st]
    for p in res.profiles:
        est = res.example[p.key][::st]
        ax.plot(est[:, 1] / 1e3, est[:, 0] / 1e3, color=p.color, lw=1.1, ls="--" if p.key == "mems" else "-",
                label=p.label)
    ax.set_xlim(elo / 1e3, ehi / 1e3)
    ax.set_ylim(nlo / 1e3, nhi / 1e3)
    ax.set_xlabel("east, km")
    ax.set_ylabel("north, km")
    ax.set_aspect("equal")
    leg = ax.legend(loc="lower right", frameon=True, fontsize=8, facecolor=BG, edgecolor="#2a3756")
    for txt in leg.get_texts():
        txt.set_color(INK)
    ax.set_title("One simulated run over a synthetic anomaly map", color=INK, fontsize=10.5, loc="left")
    fig.tight_layout()
    paths = []
    for ext in ("svg", "png"):
        p = out / f"trajectory.{ext}"
        fig.savefig(p, facecolor=BG)
        paths.append(p)
    plt.close(fig)
    return paths


def error_gif(res: MonteCarloResult, out: Path, frames: int = 48) -> Path:
    """Animated version of the error plot (curves grow over time)."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(8, 4), dpi=90)
    fig.patch.set_facecolor(BG)
    _style(ax)
    tmin = res.t / 60.0
    ymax = max(float(v.max()) for v in res.median.values()) * 1.5
    ax.set_yscale("log")
    ax.set_xlim(0, tmin[-1])
    ax.set_ylim(1, ymax)
    ax.set_xlabel("time since GNSS loss, min")
    ax.set_ylabel("horizontal error, m (simulated)")
    lines = {}
    for p in res.profiles:
        (lines[p.key],) = ax.plot([], [], color=p.color, lw=2.4 if p.key == "mems_magnav" else 1.6, label=p.label)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=8)
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.text(0.99, 0.01, "SIMULATED", color=MUTED, fontsize=7, ha="right", va="bottom")
    fig.tight_layout()
    n = len(tmin)
    idx = np.linspace(2, n, frames).astype(int)

    def draw(f):
        k = idx[f]
        for p in res.profiles:
            lines[p.key].set_data(tmin[:k], res.median[p.key][:k])
        return list(lines.values())

    anim = FuncAnimation(fig, draw, frames=frames, blit=True)
    p = out / "error_vs_time.gif"
    anim.save(p, writer=PillowWriter(fps=12))
    plt.close(fig)
    return p
