#!/usr/bin/env python3
"""Generate the Psychohistory favicon.

Draws the brand mark — a crystal ball (the 🔮 of the README) holding a
branching future-tree, echoing the engine's 3^d graph — and writes it to
``src/app/favicon.ico`` at 16/32/48/64/128/256 px.

Why a script: the previous favicon was the stock Next.js icon dropped in by
``create-next-app``. Keeping the generator in the repo means the mark can be
tweaked and re-rendered instead of being an opaque binary.

Usage:
    python3 scripts/make-favicon.py          # rewrites src/app/favicon.ico
"""
from __future__ import annotations

import io
import struct
from pathlib import Path

from PIL import Image, ImageDraw

# --- brand palette -----------------------------------------------------------
BG_TOP = (22, 13, 43)        # deep indigo, top of the tile
BG_BOTTOM = (48, 24, 92)     # violet, bottom of the tile
BALL_EDGE = (16, 88, 124)    # sphere rim, deep petrol blue
BALL_MID = (53, 184, 216)    # sphere body, cyan
BALL_CORE = (198, 244, 255)  # sphere core, near-white glow
TREE = (234, 252, 255)       # branches, pale cyan-white

TILE_RADIUS = 56 / 256       # corner radius as a fraction of the tile
BALL_CENTER = (128, 116)     # sphere centre, in the 256-space
BALL_RADIUS = 74             # sphere radius, in the 256-space

# Branch geometry in the 256-space. The trunk rises from the lower third of the
# sphere and forks three ways — the engine's continuation/optimistic/
# pessimistic split — and each fork splits again when there is room for it.
TRUNK = ((128, 174), (128, 132))
LEVEL1 = [((128, 132), (103, 106)), ((128, 132), (128, 97)), ((128, 132), (153, 106))]
LEVEL2 = [
    ((103, 106), (90, 92)), ((103, 106), (114, 94)),
    ((128, 97), (117, 84)), ((128, 97), (139, 84)),
    ((153, 106), (142, 94)), ((153, 106), (166, 92)),
]


def _gradient(size: int) -> Image.Image:
    """Vertical indigo-to-violet wash."""
    img = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(img)
    for y in range(size):
        t = y / max(1, size - 1)
        colour = tuple(
            int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM)
        ) + (255,)
        draw.line([(0, y), (size, y)], fill=colour)
    return img


def _sphere(draw: ImageDraw.ImageDraw, cx: float, cy: float, radius: float) -> None:
    """Three-stop radial gradient: glow at the core, petrol blue at the rim.

    Rings are painted rim-inward so each smaller circle covers the one before
    it, leaving the final colour a function of distance from the centre. The
    two segments meet at BALL_MID so the transition has no visible seam.
    """
    for i in range(int(radius), 0, -1):
        t = i / radius                       # 1 at the rim, 0 at the core
        if t < 0.6:
            k = t / 0.6
            stops = (BALL_CORE, BALL_MID)
        else:
            k = (t - 0.6) / 0.4
            stops = (BALL_MID, BALL_EDGE)
        colour = tuple(
            int(stops[0][j] + (stops[1][j] - stops[0][j]) * k) for j in range(3)
        ) + (255,)
        draw.ellipse([cx - i, cy - i, cx + i, cy + i], fill=colour)


def _branch(draw: ImageDraw.ImageDraw, seg, width: float, k: float) -> None:
    """Stroke one branch in 256-space scaled by ``k``, with rounded joints."""
    (x0, y0), (x1, y1) = seg
    points = [(x0 * k, y0 * k), (x1 * k, y1 * k)]
    draw.line(
        points,
        fill=TREE + (255,),
        width=max(1, int(round(width))),
        joint="curve",
    )
    radius = width / 2
    for px, py in points:
        draw.ellipse([px - radius, py - radius, px + radius, py + radius],
                     fill=TREE + (255,))


def render(size: int) -> Image.Image:
    """Draw the mark at ``size`` px, supersampled for clean edges.

    Layers back to front: rounded tile, halo, sphere, branches clipped to the
    sphere, specular highlight. Returns the anti-aliased ``size`` square.
    """
    detail = size >= 48          # twigs turn to mush below 48px
    work = size * 4              # supersample factor
    k = work / 256.0             # 256-space -> canvas

    tile = _gradient(work)
    tile_mask = Image.new("L", (work, work), 0)
    ImageDraw.Draw(tile_mask).rounded_rectangle(
        [0, 0, work - 1, work - 1],
        radius=int(TILE_RADIUS * work),
        fill=255,
    )
    img = Image.new("RGBA", (work, work), (0, 0, 0, 0))
    img.paste(tile, (0, 0), tile_mask)
    draw = ImageDraw.Draw(img)

    cx, cy = BALL_CENTER[0] * k, BALL_CENTER[1] * k
    radius = BALL_RADIUS * k

    # Soft halo so the ball separates from the tile at small sizes.
    halo = max(2, int(radius * 0.16))
    for i in range(halo, 0, -1):
        alpha = int(70 * (1 - i / halo))
        draw.ellipse(
            [cx - radius - i, cy - radius - i, cx + radius + i, cy + radius + i],
            outline=(140, 230, 255, alpha),
            width=2,
        )

    _sphere(draw, cx, cy, radius)

    # Line weights are fractions of the canvas, not 256-space constants: a
    # fixed 256-space width leaves sub-pixel strokes at 16px that vanish
    # entirely, so small frames get deliberately heavier forks.
    trunk_w = work * (0.030 if detail else 0.075)
    fork_w = work * (0.021 if detail else 0.052)
    twig_w = work * 0.014

    tree = Image.new("RGBA", (work, work), (0, 0, 0, 0))
    tree_draw = ImageDraw.Draw(tree)
    _branch(tree_draw, TRUNK, trunk_w, k)
    for seg in LEVEL1:
        _branch(tree_draw, seg, fork_w, k)
    if detail:
        for seg in LEVEL2:
            _branch(tree_draw, seg, twig_w, k)

    # Clip the tree to the sphere. This must be a composite, not a paste onto
    # `img`: the tree layer is transparent except for its strokes, so pasting
    # it with a solid mask would blank the whole sphere interior.
    ball_mask = Image.new("L", (work, work), 0)
    ImageDraw.Draw(ball_mask).ellipse(
        [cx - radius + 2, cy - radius + 2, cx + radius - 2, cy + radius - 2],
        fill=255,
    )
    clipped = Image.new("RGBA", (work, work), (0, 0, 0, 0))
    clipped.paste(tree, (0, 0), ball_mask)
    img = Image.alpha_composite(img, clipped)

    # Specular gleam last: a crescent hugging the upper-left rim rather than a
    # filled blob. The blob sat on top of the branches and read as a mistake;
    # an inset arc stays outside the branch tips (which reach ~0.6r from the
    # centre) and reads as light catching glass.
    inset = radius * 0.86
    ImageDraw.Draw(img).arc(
        [cx - inset, cy - inset, cx + inset, cy + inset],
        start=196,
        end=264,
        fill=(255, 255, 255, 115),
        width=max(2, int(radius * 0.085)),
    )

    return img.resize((size, size), Image.LANCZOS)


def write_ico(path: Path, images: dict[int, Image.Image]) -> None:
    """Pack per-size RGBA frames into a single ICO container.

    Written by hand rather than via ``Image.save(..., format="ICO")`` because
    PIL derives every mip from one base image, which would force the detailed
    256px artwork down to 16px where its twigs turn to mush. PNG-compressed
    entries are legal in ICO (Vista+) and keep each frame exactly as drawn.
    """
    frames = []
    for size in sorted(images, reverse=True):          # largest first
        buf = io.BytesIO()
        images[size].convert("RGBA").save(buf, format="PNG")
        frames.append((size, buf.getvalue()))

    offset = 6 + 16 * len(frames)
    entries = b""
    for size, data in frames:
        # 0 encodes 256 in the ICO header; every other edge is literal.
        edge = 0 if size >= 256 else size
        entries += struct.pack(
            "<BBBBHHII", edge, edge, 0, 0, 1, 32, len(data), offset
        )
        offset += len(data)

    path.write_bytes(
        struct.pack("<HHH", 0, 1, len(frames)) + entries
        + b"".join(data for _, data in frames)
    )


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "src" / "app" / "favicon.ico"
    sizes = [16, 32, 48, 64, 128, 256]
    write_ico(out, {s: render(s) for s in sizes})

    check = Image.open(out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print(f"  frames: {sorted(check.info.get('sizes', []))}")


if __name__ == "__main__":
    main()
