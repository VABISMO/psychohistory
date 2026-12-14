"""Figlet-style banner for the Psychohistory console client.

The art is generated once with pyfiglet (fonts ``standard`` and ``small``) and
embedded as constants: shipping pyfiglet as a dependency to draw five lines on
startup would be a poor trade, and the fonts are fixed, so the output never
needs to be regenerated at runtime.

Two widths are kept because the wide rendering is 72 columns — it needs a full
80-column terminal, and clipped ASCII art looks worse than no art at all. On a
narrower terminal the small face (65 columns) is used instead.
"""
from __future__ import annotations

import shutil

# pyfiglet, font="standard" — 72 columns.
WIDE = r"""
 ____  ______   ______ _   _  ___  _   _ ___ ____ _____ ___  ______   __
|  _ \/ ___\ \ / / ___| | | |/ _ \| | | |_ _/ ___|_   _/ _ \|  _ \ \ / /
| |_) \___ \\ V / |   | |_| | | | | |_| || |\___ \ | || | | | |_) \ V /
|  __/ ___) || || |___|  _  | |_| |  _  || | ___) || || |_| |  _ < | |
|_|   |____/ |_| \____|_| |_|\___/|_| |_|___|____/ |_| \___/|_| \_\|_|
""".strip("\n").splitlines()

# pyfiglet, font="small" — 65 columns, for terminals under 76 wide.
NARROW = r"""
 ___  _____   _____ _  _  ___  _  _ ___ ___ _____ ___  _____   __
| _ \/ __\ \ / / __| || |/ _ \| || |_ _/ __|_   _/ _ \| _ \ \ / /
|  _/\__ \\ V / (__| __ | (_) | __ || |\__ \ | || (_) |   /\ V /
|_|  |___/ |_| \___|_||_|\___/|_||_|___|___/ |_| \___/|_|_\\ |_|
""".strip("\n").splitlines()

SUBTITLE = "Future Graph Dynamics · console client"


def _terminal_width() -> int:
    """Usable width; 80 when there is no terminal (CI, pipes, notebooks)."""
    try:
        return shutil.get_terminal_size(fallback=(80, 24)).columns
    except Exception:
        return 80


def render(indent: int = 2, with_subtitle: bool = True) -> str:
    """Return the banner for the current terminal width.

    Picks the widest face that actually fits; if neither does (under ~67
    columns) it returns the subtitle alone rather than art that would wrap
    into an unreadable smear. Returns a string with no trailing newline so
    callers decide how to terminate it.
    """
    width = _terminal_width()
    art = None
    for candidate in (WIDE, NARROW):
        if width >= max(len(line) for line in candidate) + indent:
            art = candidate
            break

    pad = " " * indent
    lines = [pad + line.rstrip() for line in (art or [])]
    if with_subtitle:
        if lines:
            lines.append("")
        lines.append(pad + SUBTITLE)
    return "\n".join(lines)


def fits(width: int) -> bool:
    """Whether the wide face fits in ``width`` columns."""
    return width >= max(len(line) for line in WIDE) + 2
