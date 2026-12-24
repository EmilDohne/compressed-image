"""
A small writer for the diagrams of the documentation.

The colors are classes, so a diagram follows the system theme if it is opened on its own and the theme of the page if it
is embedded (see _static/custom.css).
"""

import base64
import io
import pathlib
from xml.sax.saxutils import escape, quoteattr

OUTPUT = pathlib.Path(__file__).parents[1] / "images" / "diagrams"
WIDTH = 800
MARGIN = 20

LIGHT = {"bg": "#ffffff", "ink": "#0b0b0b", "mute": "#52514e", "line": "#e7e6e2", "hot": "#2a78d6", "bar": "#aaa69a"}
DARK = {"bg": "#131416", "ink": "#e8e6e3", "mute": "#a8a49d", "line": "#343230", "hot": "#3987e5", "bar": "#6f6a61"}


def _rules(colors):
    return "".join(f".d-{name}{{fill:{c}}}.d-s-{name}{{stroke:{c}}}" for name, c in colors.items())


STYLE = f"<style>{_rules(LIGHT)}@media (prefers-color-scheme: dark){{{_rules(DARK)}}}</style>"


class Figure:
    """A diagram with a title and one line below it."""

    def __init__(self, name, height, title, subtitle, label):
        self.name = name
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" class="diagram" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" font-family="system-ui, sans-serif" role="img" '
            f"aria-label={quoteattr(label)}>{STYLE}",
            f'<rect width="{WIDTH}" height="{height}" class="d-bg"/>',
        ]
        self.text(MARGIN, 30, title, size=20, bold=True)
        self.text(MARGIN, 53, subtitle, size=14, color="mute")

    def text(self, x, y, content, size=13, color="ink", anchor="start", bold=False, mono=False):
        extra = ' font-weight="bold"' if bold else ""
        extra += ' font-family="ui-monospace, Consolas, monospace"' if mono else ""
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" class="d-{color}" font-size="{size}" text-anchor="{anchor}"{extra}>'
            f"{escape(str(content))}</text>")

    def lines(self, x, y, content, step=18, **style):
        for i, line in enumerate(content):
            self.text(x, y + i * step, line, **style)

    def rect(self, x, y, width, height, fill="line", stroke=None, opacity=None, radius=3, stroke_width=1):
        classes = [f"d-{fill}"] if fill else []
        classes += [f"d-s-{stroke}"] if stroke else []
        extra = "" if fill else ' fill="none"'
        extra += f' fill-opacity="{opacity:.2f}"' if opacity is not None else ""
        extra += f' stroke-width="{stroke_width}"' if stroke else ""
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" rx="{radius}" '
            f'class="{" ".join(classes)}"{extra}/>')

    def tile(self, x, y, size, strength=0.0, width=None, empty=False):
        """A tile that is gray for a strength of 0 and a stronger blue the closer it is to 1."""
        width = width or size
        if empty:
            self.rect(x + 0.5, y + 0.5, width - 1, size - 1, fill=None, stroke="line")
            return
        self.rect(x, y, width, size)
        if strength > 0:
            self.rect(x, y, width, size, fill="hot", opacity=strength)

    def outline(self, x, y, width, height):
        self.rect(x, y, width, height, fill=None, stroke="ink", stroke_width=2.5)

    def line(self, x1, y1, x2, y2, color="line", width=1):
        self.parts.append(
            f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" class="d-s-{color}" stroke-width="{width}"/>')

    def polyline(self, points, color="hot", width=2):
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{path}" fill="none" class="d-s-{color}" stroke-width="{width}" '
            'stroke-linejoin="round" stroke-linecap="round"/>')

    def arrow(self, x1, y1, x2, y2, color="mute"):
        """A horizontal or vertical arrow."""
        self.line(x1, y1, x2, y2, color, 1.5)
        if y1 == y2:
            back = -6 if x2 > x1 else 6
            self.polyline([(x2 + back, y2 - 5), (x2, y2), (x2 + back, y2 + 5)], color, 1.5)
        else:
            back = -6 if y2 > y1 else 6
            self.polyline([(x2 - 5, y2 + back), (x2, y2), (x2 + 5, y2 + back)], color, 1.5)

    def bar(self, x, y, width, height=14, color="hot"):
        """A horizontal bar whose right end is rounded."""
        r = min(4, width / 2)
        self.parts.append(
            f'<path d="M{x:g} {y:g}h{width - r:.1f}a{r:g} {r:g} 0 0 1 {r:g} {r:g}v{height - 2 * r:g}'
            f'a{r:g} {r:g} 0 0 1 -{r:g} {r:g}h-{width - r:.1f}z" class="d-{color}"/>')

    def box(self, x, y, width, height, title, note=None, hot=False):
        """A labelled step of a process."""
        self.rect(x, y, width, height, radius=6)
        if hot:
            self.rect(x, y, width, height, fill="hot", opacity=0.22, radius=6)
        middle = y + height / 2
        self.text(x + width / 2, middle + (5 if note is None else -2), title, anchor="middle", bold=True)
        if note is not None:
            self.text(x + width / 2, middle + 15, note, size=12, color="mute", anchor="middle")

    def image(self, x, y, width, height, picture):
        buffer = io.BytesIO()
        picture.save(buffer, "PNG", optimize=True)
        data = base64.b64encode(buffer.getvalue()).decode()
        self.parts.append(
            f'<image x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" href="data:image/png;base64,{data}"/>')

    def caption(self, content):
        self.text(MARGIN, self.height - 14, content, size=12, color="mute")

    def save(self):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        path = OUTPUT / f"{self.name}.svg"
        path.write_text("".join(self.parts) + "</svg>\n", encoding="utf-8", newline="\n")
        print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
