"""Catppuccin palette tokens, RGB interpolation, 256-color fallback, and icon sets (UI-02, UI-01.7)."""

from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Palette:
    name: str
    base: str
    mantle: str
    crust: str
    surface0: str
    surface1: str
    overlay0: str
    text: str
    subtext0: str
    mauve: str
    lavender: str
    blue: str
    green: str
    peach: str
    yellow: str
    red: str


# Exact Catppuccin Mocha tokens from SRS §4.2 (single source of truth)
CATPPUCCIN_MOCHA = Palette(
    name="catppuccin-mocha",
    base="#1e1e2e",
    mantle="#181825",
    crust="#11111b",
    surface0="#313244",
    surface1="#45475a",
    overlay0="#6c7086",
    text="#cdd6f4",
    subtext0="#a6adc8",
    mauve="#cba6f7",
    lavender="#b4befe",
    blue="#89b4fa",
    green="#a6e3a1",
    peach="#fab387",
    yellow="#f9e2af",
    red="#f38ba8",
)

CATPPUCCIN_LATTE = Palette(
    name="catppuccin-latte",
    base="#eff1f5",
    mantle="#e6e9ef",
    crust="#dce0e8",
    surface0="#ccd0da",
    surface1="#bcc0cc",
    overlay0="#9ca0b0",
    text="#4c4f69",
    subtext0="#6c6f85",
    mauve="#8839ef",
    lavender="#7287fd",
    blue="#1e66f5",
    green="#40a02b",
    peach="#fe640b",
    yellow="#df8e1d",
    red="#d20f39",
)

CATPPUCCIN_FRAPPE = Palette(
    name="catppuccin-frappe",
    base="#303446",
    mantle="#292c3c",
    crust="#232634",
    surface0="#414559",
    surface1="#51576d",
    overlay0="#737994",
    text="#c6d0f5",
    subtext0="#a5adce",
    mauve="#ca9ee6",
    lavender="#babbf1",
    blue="#8caaee",
    green="#a6d189",
    peach="#ef9f76",
    yellow="#e5c890",
    red="#e78284",
)

CATPPUCCIN_MACCHIATO = Palette(
    name="catppuccin-macchiato",
    base="#24273a",
    mantle="#1e2030",
    crust="#181926",
    surface0="#363a4f",
    surface1="#494d64",
    overlay0="#6e738d",
    text="#cad3f5",
    subtext0="#a5adcb",
    mauve="#c6a0f6",
    lavender="#b7bdf8",
    blue="#8aadf4",
    green="#a6da95",
    peach="#f5a97f",
    yellow="#eed49f",
    red="#ed8796",
)

PALETTES: dict[str, Palette] = {
    "catppuccin-mocha": CATPPUCCIN_MOCHA,
    "catppuccin-latte": CATPPUCCIN_LATTE,
    "catppuccin-frappe": CATPPUCCIN_FRAPPE,
    "catppuccin-macchiato": CATPPUCCIN_MACCHIATO,
}


def get_palette(name: str = "catppuccin-mocha") -> Palette:
    return PALETTES.get(name, CATPPUCCIN_MOCHA)


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_hex(r: int, g: int, b: int) -> str:
    rc = max(0, min(255, int(round(r))))
    gc = max(0, min(255, int(round(g))))
    bc = max(0, min(255, int(round(b))))
    return f"#{rc:02x}{gc:02x}{bc:02x}"


def lerp_hex(start_hex: str, end_hex: str, t: float) -> str:
    """Linear RGB interpolation between two hex colors (UI-03.5)."""
    clamped = max(0.0, min(1.0, float(t)))
    r1, g1, b1 = hex_to_rgb(start_hex)
    r2, g2, b2 = hex_to_rgb(end_hex)
    return rgb_to_hex(
        r1 + (r2 - r1) * clamped,
        g1 + (g2 - g1) * clamped,
        b1 + (b2 - b1) * clamped,
    )


def _rgb_to_ansi256(r: int, g: int, b: int) -> int:
    """Map RGB to nearest xterm 256-color index (UI-01.7 fallback)."""
    if r == g == b:
        if r < 8:
            return 16
        if r > 248:
            return 231
        return int(round(((r - 8) / 247) * 24)) + 232
    ri = int(round(r / 255 * 5))
    gi = int(round(g / 255 * 5))
    bi = int(round(b / 255 * 5))
    return 16 + (36 * ri) + (6 * gi) + bi


def detect_truecolor(env: dict[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    ct = e.get("COLORTERM", "").lower()
    if ct in ("truecolor", "24bit"):
        return True
    term = e.get("TERM", "").lower()
    if "direct" in term or "kitty" in term or "alacritty" in term or "wezterm" in term:
        return True
    return False


def fg_ansi(hex_color: str, truecolor: bool = True) -> str:
    r, g, b = hex_to_rgb(hex_color)
    if truecolor:
        return f"\x1b[38;2;{r};{g};{b}m"
    return f"\x1b[38;5;{_rgb_to_ansi256(r, g, b)}m"


def bg_ansi(hex_color: str, truecolor: bool = True) -> str:
    r, g, b = hex_to_rgb(hex_color)
    if truecolor:
        return f"\x1b[48;2;{r};{g};{b}m"
    return f"\x1b[48;5;{_rgb_to_ansi256(r, g, b)}m"


ANSI_RESET = "\x1b[0m"
ANSI_BOLD = "\x1b[1m"


@dataclass(frozen=True)
class IconSet:
    folder: str
    audio: str
    video: str
    subtitle: str
    markdown: str
    check: str
    error: str
    pause: str
    active: str
    spinner_frames: tuple[str, ...]
    progress_blocks: tuple[str, ...]


NERD_ICONS = IconSet(
    folder="󰉋",
    audio="󰎈",
    video="󰕧",
    subtitle="󰨖",
    markdown="󰍔",
    check="✓",
    error="✗",
    pause="⏸",
    active="●",
    spinner_frames=("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"),
    progress_blocks=(" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█"),
)

ASCII_ICONS = IconSet(
    folder="[D]",
    audio="[A]",
    video="[V]",
    subtitle="[S]",
    markdown="[M]",
    check="OK",
    error="ERR",
    pause="||",
    active="*",
    spinner_frames=("|", "/", "-", "\\"),
    progress_blocks=(" ", ".", ":", "=", "#"),
)


def get_icons(nerd_font: bool = True) -> IconSet:
    return NERD_ICONS if nerd_font else ASCII_ICONS


def badge_color_token(state: str, palette: Palette) -> str:
    """Return palette hex color for a job state; never conveyed by color alone (UI-02.1)."""
    mapping = {
        "QUEUED": palette.lavender,
        "PREPARING": palette.peach,
        "TRANSCRIBING": palette.peach,
        "SUMMARIZING": palette.peach,
        "TRANSLATING": palette.peach,
        "WRITING": palette.blue,
        "DONE": palette.green,
        "ERROR": palette.red,
        "CANCELLED": palette.overlay0,
        "PAUSED": palette.yellow,
    }
    return mapping.get(state.upper(), palette.subtext0)


def format_status_badge(state: str) -> str:
    """Always pair badge status with an explicit text label (UI-02.1)."""
    return f"[{state.upper()}]"
