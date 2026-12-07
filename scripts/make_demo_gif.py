"""Render docs/demo.gif from the real output of examples/demo.py.

pip install pillow
python scripts/make_demo_gif.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo.gif"
COMMAND = "python examples/demo.py"

WIDTH, PAD, LINE_H, FONT_SIZE, TITLE_H = 980, 22, 22, 15, 34
BG, TITLE_BG, FG, DIM, PROMPT = "#0d1117", "#161b22", "#c9d1d9", "#8b949e", "#58a6ff"
TAGS = {
    "[plan]": "#79c0ff",
    "[act]": "#e3b341",
    "[approve]": "#ff7b72",
    "[execute]": "#56d364",
    "[reflect]": "#d2a8ff",
}

FONT_CANDIDATES = [
    "C:/Windows/Fonts/CascadiaMono.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]


def load_font(bold: bool = False) -> ImageFont.FreeTypeFont:
    names = FONT_CANDIDATES
    if bold:
        names = ["C:/Windows/Fonts/consolab.ttf", *names]
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, FONT_SIZE)
    return ImageFont.load_default()


def demo_output() -> list[str]:
    env = os.environ | {"PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [sys.executable, "examples/demo.py", "--auto-approve"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    return result.stdout.rstrip("\n").splitlines()


def line_color(line: str, in_log: bool) -> str:
    if in_log:
        return DIM if line.lstrip().startswith("seq") else FG
    for tag, color in TAGS.items():
        if line.startswith(tag):
            return color
    if line.startswith(("completed", "goal:")):
        return "#56d364" if line.startswith("completed") else FG
    return FG


class Terminal:
    def __init__(self, rows: int) -> None:
        self.height = TITLE_H + PAD * 2 + rows * LINE_H
        self.font = load_font()
        self.bold = load_font(bold=True)
        self.lines: list[tuple[str, str]] = []
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []

    def render(self, cursor: bool = False) -> Image.Image:
        img = Image.new("RGB", (WIDTH, self.height), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, WIDTH, TITLE_H], fill=TITLE_BG)
        for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
            d.ellipse([16 + i * 22, 11, 28 + i * 22, 23], fill=c)
        d.text(
            (WIDTH // 2, TITLE_H // 2), "agent-orchestrator", fill=DIM, font=self.font, anchor="mm"
        )
        y = TITLE_H + PAD
        for text, color in self.lines:
            if text.startswith("$ "):
                d.text((PAD, y), "$", fill=PROMPT, font=self.bold)
                d.text((PAD + 18, y), text[2:], fill=FG, font=self.font)
            else:
                d.text((PAD, y), text, fill=color, font=self.font)
            y += LINE_H
        if cursor and self.lines:
            last = self.lines[-1][0]
            if last.startswith("$ "):
                x = PAD + 18 + int(d.textlength(last[2:], font=self.font))
            else:
                x = PAD + int(d.textlength(last, font=self.font))
            d.rectangle([x + 2, y - LINE_H + 3, x + 10, y - 3], fill=FG)
        return img

    def snap(self, ms: int, cursor: bool = False) -> None:
        self.frames.append(self.render(cursor))
        self.durations.append(ms)

    def type_line(self, text: str, color: str, prefix: str = "", per_char: int = 45) -> None:
        self.lines.append((prefix, color))
        for i in range(1, len(text) + 1):
            self.lines[-1] = (prefix + text[:i], color)
            self.snap(per_char, cursor=True)

    def print_line(self, text: str, color: str, ms: int) -> None:
        self.lines.append((text, color))
        self.snap(ms)


def build(output: list[str]) -> Terminal:
    term = Terminal(rows=len(output) + 2)
    term.lines.append(("$ ", FG))
    term.snap(600, cursor=True)
    term.lines.pop()
    term.type_line(COMMAND, FG, prefix="$ ")
    term.snap(400, cursor=True)

    in_log = False
    for line in output:
        if line.startswith("step log"):
            in_log = True
        if line.endswith("approve? [y/N] y"):
            question = line[:-1]
            term.print_line(question, "#ff7b72", 900)
            term.lines[-1] = (line, "#ff7b72")
            term.snap(700)
            continue
        if line.startswith("[approve] paused"):
            term.print_line(line, line_color(line, in_log), 900)
            continue
        delay = 120 if in_log else (650 if line.startswith("[") else 250)
        term.print_line(line, line_color(line, in_log), delay)
    term.snap(5000)
    return term


def main() -> int:
    term = build(demo_output())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for f in term.frames]
    frames[0].save(
        OUT,
        save_all=True,
        append_images=frames[1:],
        duration=term.durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({len(frames)} frames, {OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
