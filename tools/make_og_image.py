"""Draw nba_dashboard/og.png, the picture link previews show: a player's shots this season.

    python tools/make_og_image.py [player key]

Reads the published JSON, so the picture shows the same shots as the site. Needs matplotlib and Pillow.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "nba_dashboard"
BG, COURT, INK, MUTED, MADE, MISSED = "#050b14", "#3f6171", "#e8f8ff", "#a9c6d3", "#4df0ff", "#ff5c8a"


def half_court(ax) -> None:
    kw = dict(fill=False, ec=COURT, lw=1.8)
    for x, w, h in ((-250, 500, 470), (-80, 160, 190), (-60, 120, 190)):
        ax.add_patch(Rectangle((x, -47.5), w, h, **kw))
    ax.add_patch(Circle((0, 142.5), 60, **kw))
    ax.add_patch(Circle((0, 0), 7.5, fill=False, ec="#ec7607", lw=2))
    for x in (-220, 220):
        ax.plot([x, x], [-47.5, 92.5], color=COURT, lw=1.8)
    ax.add_patch(Arc((0, 0), 475, 475, theta1=22, theta2=158, ec=COURT, lw=1.8))


def main() -> None:
    key = sys.argv[1] if len(sys.argv) > 1 else "deni_avdija"
    p = json.loads((DATA / "data" / f"{key}.json").read_text(encoding="utf-8"))
    season = max(p["shot_charts"])
    pts = [s for s in p["shot_charts"][season]["points"] if s["y"] <= 422.5]
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=BG)
    ax = fig.add_axes((0.46, 0.04, 0.52, 0.92))
    half_court(ax)
    ax.set(xlim=(-255, 255), ylim=(-52, 427), aspect="equal")
    ax.axis("off")
    for made, col, mark in ((False, MISSED, "x"), (True, MADE, "o")):
        q = [s for s in pts if s["made"] is made]
        ax.scatter([s["x"] for s in q], [s["y"] for s in q], s=34, c=col, marker=mark, alpha=0.75, linewidths=1.6)
    n = p["shot_charts"][season]["points"]
    fig.text(0.04, 0.80, "Israeli NBA Analytics", color=INK, fontsize=29, fontweight="bold")
    fig.text(0.04, 0.60, p["player_name"], color=MADE, fontsize=25, fontweight="bold")
    fig.text(0.04, 0.53, f"{p['team_full']}, {season}", color=MUTED, fontsize=16)
    fig.text(0.04, 0.36, f"{sum(s['made'] for s in n)} made", color=MADE, fontsize=18, fontweight="bold")
    fig.text(0.18, 0.36, f"{sum(not s['made'] for s in n)} missed", color=MISSED, fontsize=18, fontweight="bold")
    fig.text(0.04, 0.12, "Game logs, shot maps, career trends.\nRefreshed every day.", color=MUTED, fontsize=16, linespacing=1.5)
    out = DATA / "og.png"
    fig.savefig(out, facecolor=BG)
    Image.open(out).convert("RGB").quantize(128).save(out, optimize=True)
    print(f"{p['player_name']} {season}: {len(n)} shots -> {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
