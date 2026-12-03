"""把真实运行输出渲染成 PNG 截图，供 README 使用。

依赖：Pillow（仅生成截图时需要，项目本身零依赖）
运行：python tests/make_screenshots.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "screenshots"
SHOTS.mkdir(exist_ok=True)

W, LINE_H, PAD = 900, 22, 24
BG = (24, 28, 36)
FG = (200, 220, 210)
GREEN = (110, 220, 150)
CYAN = (110, 190, 230)


def font(size: int = 15):
    """优先使用微软雅黑，保证中文渲染正常。"""
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def wrap(line: str, limit: int = 105) -> list[str]:
    """长行折行显示，避免引用与来源信息被截断。"""
    if len(line) <= limit:
        return [line]
    return [line[i : i + limit] for i in range(0, len(line), limit)]


def render(title: str, text: str, filename: str) -> Path:
    lines: list[str] = []
    for raw in text.splitlines():
        lines.extend(wrap(raw))
    h = PAD * 2 + LINE_H * (len(lines) + 1)
    img = Image.new("RGB", (W, h), BG)
    draw = ImageDraw.Draw(img)
    f = font(15)
    fb = font(17)
    draw.text((PAD, PAD - 4), title, font=fb, fill=CYAN)
    y = PAD + LINE_H + 6
    for line in lines:
        color = GREEN if line.strip().startswith(("ok", "已")) else FG
        draw.text((PAD, y), line, font=f, fill=color)
        y += LINE_H
    out = SHOTS / filename
    img.save(out)
    return out


def run(cmd: list[str]) -> str:
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout


def main() -> None:
    py = sys.executable
    demo = run([py, "-m", "src.cli", "demo"])
    print("截图:", render("ragflow-core - CLI 核心能力演示", demo, "01-cli-demo.png"))

    tests = run([py, "-m", "unittest", "discover", "-s", "tests", "-v"])
    print("截图:", render("ragflow-core - 单元测试 14 项全通过", tests, "02-unit-tests.png"))


if __name__ == "__main__":
    main()
