"""Draw paired TwoRoom trajectories from the recorded simulator positions."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parents[1] / "assets"
INK = "#192e43"
GREEN = "#00785e"


def draw_room(draw, x, y, episode, score, step):
    path = episode[score]
    t = min(step, len(path) - 1)
    bg = tuple(episode.get("bg", [255, 255, 255]))
    draw.rectangle((x + 10, y + 10, x + 213, y + 213), fill=bg, outline=INK, width=4)
    layout = episode.get("layout", {"position": [49], "size": [15]})
    doors = sorted((c - s, c + s) for c, s in zip(layout["position"], layout["size"]))
    cursor = 10
    for lo, hi in doors:
        draw.rectangle((x + 107, y + cursor, x + 117, y + lo), fill=INK)
        cursor = hi
    draw.rectangle((x + 107, y + cursor, x + 117, y + 213), fill=INK)

    def circle(point, radius, **style):
        a, b = point
        draw.ellipse((x + a - radius, y + b - radius, x + a + radius, y + b + radius), **style)

    if t:
        draw.line([(x + a, y + b) for a, b in path[:t+1]], fill="#9bb6d4", width=3)
    circle(episode["goal"], 16, outline=GREEN, width=3)
    circle(path[t], 7, fill="#db4538")
    label = f"Step {t}"
    if t == len(path) - 1:
        label = f"Reached in {t} steps" if episode[score + "_hit"] else f"Timeout at {t} steps"
    draw.text((x + 112, y + 240), label, font=ImageFont.load_default(size=15), anchor="mm", fill=INK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costs", action="store_true", help="Render Experiment 2")
    args = parser.parse_args()
    if args.costs:
        source, output = "cost_trajectories.json", "costs.gif"
        columns = [(20, "terminal", "Terminal cost"), (262, "sum", "Summed cost")]
    else:
        source, output = "trajectories.json", "tworoom.gif"
        columns = [(20, "latent", "Embedding only"), (262, "anchored", "Embedding + position")]
    episodes = json.loads((ASSETS / source).read_text())["examples"]
    length = max(len(ep[key]) for ep in episodes for _, key, _ in columns)
    frames = []
    for t in range(length):
        frame = Image.new("RGB", (506, 572), "#f3f6fa")
        draw = ImageDraw.Draw(frame)
        for x, score, title in columns:
            draw.text((x + 112, 23), title, font=ImageFont.load_default(size=19), anchor="mm", fill=INK)
            for row, example in enumerate(episodes):
                draw_room(draw, x, 44 + row * 263, example, score, t)
        frames.append(frame)
    frames[0].save(ASSETS / output, save_all=True, append_images=frames[1:],
                   duration=[850] + [65 if args.costs else 50] * (length - 2) + [1800], loop=0)


if __name__ == "__main__":
    main()
