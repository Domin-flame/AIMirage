"""Composition d'affiche : fond genere + texte, logo, photo client, badge d'offre.

Tout ce qui doit etre net et lisible (texte, logo, coordonnees) est dessine ici
avec de vraies polices, pas par le modele d'image.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .briefs import STYLES

FONT_DIR = Path(__file__).parent / "fonts"
_FONT_FILES = {"regular": "Poppins-Regular.ttf", "bold": "Poppins-Bold.ttf", "black": "Poppins-ExtraBold.ttf"}
UPPERCASE_STYLES = {"promo", "street"}

_measure = ImageDraw.Draw(Image.new("L", (1, 1)))


@dataclass
class PosterSpec:
    business_name: str
    headline: str
    subline: str = ""
    offer: str = ""
    contact: str = ""
    style: str = "promo"
    logo: Image.Image | None = None
    photo: Image.Image | None = None


def load_font(size: int, weight: str = "bold"):
    try:
        return ImageFont.truetype(str(FONT_DIR / _FONT_FILES[weight]), size)
    except OSError:  # police absente : repli sur la police integree de Pillow
        return ImageFont.load_default(size=size)


def glue_numbers(text: str) -> str:
    """Colle les groupes de chiffres et les unites (2 500 F, 50 000 F/mois, -30 %) avec des espaces
    insecables pour qu'un prix ne soit jamais coupe en fin de ligne."""
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "\u00a0", text)
    return re.sub(r"(?<=\d) (?=(?:F|FCFA|XAF|CFA|%|€|\$)(?!\w))", "\u00a0", text)


def _wrap(text: str, font, max_w: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in (w for w in glue_numbers(text).split(" ") if w):
        trial = f"{current} {word}".strip()
        if not current or _measure.textlength(trial, font=font) <= max_w:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def fit_text(text: str, weight: str, box_w: int, box_h: int, max_size: int, min_size: int = 20, spacing: float = 1.15):
    """Plus grande taille de police pour laquelle le texte tient dans la boite."""
    size = max(max_size, min_size)
    while True:
        font = load_font(size, weight)
        lines = _wrap(text, font, box_w)
        line_h = int(size * spacing)
        widest = max((_measure.textlength(line, font=font) for line in lines), default=0)
        if (widest <= box_w and line_h * len(lines) <= box_h) or size <= min_size:
            return font, lines, line_h
        size -= 2


def _text_block(canvas, lines, font, x, y, line_h, fill, box_w=0, align="left", shadow=True) -> int:
    """Dessine des lignes (avec ombre douce) et retourne le y de fin."""
    def x_for(line):
        if align == "center":
            return x + (box_w - _measure.textlength(line, font=font)) / 2
        return x

    if shadow:
        layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(layer)
        off = max(2, font.size // 22)
        for i, line in enumerate(lines):
            sd.text((x_for(line) + off, y + i * line_h + off), line, font=font, fill=(0, 0, 0, 150))
        canvas.alpha_composite(layer.filter(ImageFilter.GaussianBlur(max(2, font.size // 18))))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((x_for(line), y + i * line_h), line, font=font, fill=fill)
    return y + len(lines) * line_h


def _gradient_overlay(size, color, anchor: str, strength: float, coverage: float, gamma: float = 1.5) -> Image.Image:
    w, h = size
    ch = int(h * coverage)
    ramp = Image.linear_gradient("L").resize((w, ch))  # 0 en haut -> 255 en bas
    if anchor == "top":
        ramp = ImageOps.invert(ramp)
    ramp = ramp.point(lambda v: int(255 * ((v / 255) ** gamma) * strength))
    mask = Image.new("L", (w, h), 0)
    mask.paste(ramp, (0, 0 if anchor == "top" else h - ch))
    layer = Image.new("RGBA", (w, h), (*color, 0))
    layer.putalpha(mask)
    return layer


def _starburst(draw, cx, cy, r_outer, r_inner, spikes, fill, rotation=-10):
    pts = []
    for i in range(spikes * 2):
        r = r_outer if i % 2 == 0 else r_inner
        a = math.pi * i / spikes + math.radians(rotation)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    draw.polygon(pts, fill=fill)


def _prepare_photo(photo: Image.Image, max_w: int, max_h: int) -> Image.Image:
    photo = photo.convert("RGBA")
    photo.thumbnail((max_w, max_h), Image.LANCZOS)
    if photo.getchannel("A").getextrema()[0] >= 250:  # pas de detourage : cadre arrondi
        radius = max(12, min(photo.size) // 20)
        border = max(6, min(photo.size) // 60)
        framed = Image.new("RGBA", (photo.width + 2 * border, photo.height + 2 * border), (255, 255, 255, 255))
        framed.paste(photo, (border, border))
        mask = Image.new("L", framed.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, *framed.size), radius=radius, fill=255)
        framed.putalpha(mask)
        photo = framed
    return photo


def _paste_with_shadow(canvas, img: Image.Image, x: int, y: int) -> None:
    pad = 40
    shadow = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    alpha = img.getchannel("A").point(lambda v: int(v * 0.55))
    shadow.paste((0, 0, 0, 255), (pad, pad + 14), alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    sx, sy = x - pad, y - pad
    canvas.alpha_composite(shadow, dest=(max(0, sx), max(0, sy)), source=(max(0, -sx), max(0, -sy)))
    canvas.alpha_composite(img, dest=(x, y))


def compose_poster(background: Image.Image, spec: PosterSpec, size: tuple[int, int], grain: bool = True) -> Image.Image:
    W, H = size
    cfg = STYLES.get(spec.style, STYLES["promo"])
    accent, dark, anchor = cfg["accent"], cfg["dark"], cfg["text_anchor"]
    landscape = W > H * 1.2

    # 1. Fond : recadrage plein cadre + leger grain pour casser l'aspect "plastique".
    bg = ImageOps.fit(background.convert("RGB"), size, Image.LANCZOS)
    if grain:  # inutile (et nuisible) sur une vraie photo
        bg = Image.blend(bg, Image.effect_noise(size, 18).convert("RGB"), 0.035)
    canvas = bg.convert("RGBA")
    # Une vraie photo peut etre tres claire : degrade plus couvrant et plus lineaire pour garder le texte lisible.
    strength, coverage, gamma = (0.88, 0.70, 1.5) if grain else (0.93, 0.85, 1.0)
    canvas.alpha_composite(_gradient_overlay(size, dark, anchor, strength, coverage, gamma))
    if anchor == "bottom":
        canvas.alpha_composite(_gradient_overlay(size, dark, "top", 0.5, 0.25))
    draw = ImageDraw.Draw(canvas)

    m = int(min(W, H) * 0.06)
    bar_h = max(int(H * 0.075), 64) if spec.contact else 0
    bar_top = H - bar_h

    if spec.style == "street":
        draw.polygon([(0, 0), (int(W * 0.38), 0), (0, int(H * 0.17))], fill=(*accent, 235))

    # 2. En-tete : logo (sur pastille claire) + nom du commerce.
    x = m
    header_bottom = m
    if spec.logo is not None:
        logo = spec.logo.convert("RGBA")
        logo.thumbnail((int(W * 0.28), int(H * 0.07)), Image.LANCZOS)
        pad = max(8, logo.height // 6)
        plate = Image.new("RGBA", (logo.width + 2 * pad, logo.height + 2 * pad), (0, 0, 0, 0))
        pd = ImageDraw.Draw(plate)
        pd.rounded_rectangle((0, 0, *plate.size), radius=pad * 2, fill=(255, 255, 255, 235))
        plate.alpha_composite(logo, dest=(pad, pad))
        canvas.alpha_composite(plate, dest=(x, m))
        x += plate.width + m // 2
        header_bottom = m + plate.height
    name_font, name_lines, name_lh = fit_text(
        spec.business_name.upper(), "bold", W - x - m, int(H * 0.05), int(H * 0.03), min_size=18
    )
    name_y = m + max(0, (header_bottom - m - name_lh) // 2) if spec.logo is not None else m
    # Sur le style "street", le nom chevauche la bande d'accent : il passe en blanc pour rester lisible.
    name_color = (255, 255, 255, 255) if spec.style == "street" else (*accent, 255)
    name_end = _text_block(canvas, name_lines, name_font, x, name_y, name_lh, name_color)
    header_bottom = max(header_bottom, name_end)

    # 3. Bloc de texte (titre + sous-titre), colonne reduite en paysage.
    tx = m
    tw = int(W * 0.56) - m if landscape else W - 2 * m
    head_text = spec.headline.upper() if spec.style in UPPERCASE_STYLES else spec.headline
    head_h = int(H * (0.36 if landscape else 0.26 if W == H else 0.22))
    h_font, h_lines, h_lh = fit_text(head_text, "black", tw, head_h, int(min(W, H) * 0.13), min_size=28, spacing=1.08)
    block_h = h_lh * len(h_lines)
    if spec.subline:
        s_font, s_lines, s_lh = fit_text(spec.subline, "regular", tw, int(H * 0.10), int(min(W, H) * 0.045), min_size=18)
        block_h += m // 3 + s_lh * len(s_lines)

    gap = int(H * 0.025)
    y0 = header_bottom + gap * 2 if anchor == "top" else bar_top - gap * 2 - block_h
    if spec.style == "premium":
        draw.rectangle((tx, y0 - gap, tx + int(W * 0.12), y0 - gap + 6), fill=accent)
    y = _text_block(canvas, h_lines, h_font, tx, y0, h_lh, (255, 255, 255, 255))
    if spec.subline:
        y = _text_block(canvas, s_lines, s_font, tx, y + m // 3, s_lh, (235, 235, 240, 255))
    text_top, text_bottom = y0, y

    # 4. Photo client (idealement detouree en PNG) dans la zone libre.
    if spec.photo is not None:
        if landscape:
            px0, px1 = int(W * 0.58), W - m
            py0, py1 = header_bottom + gap, bar_top - m
        else:
            px0, px1 = m, W - m
            py0, py1 = (text_bottom + gap, bar_top - m) if anchor == "top" else (header_bottom + gap, text_top - gap * 2)
        if py1 - py0 > H * 0.15 and px1 - px0 > W * 0.15:
            photo = _prepare_photo(spec.photo, px1 - px0, py1 - py0)
            _paste_with_shadow(canvas, photo, px0 + (px1 - px0 - photo.width) // 2, py0 + (py1 - py0 - photo.height) // 2)

    # 5. Badge d'offre : etoile (promo) ou pastille arrondie.
    if spec.offer:
        draw = ImageDraw.Draw(canvas)
        if spec.style == "promo":
            r = int(min(W, H) * 0.17)
            cx = W - m - r
            cy = bar_top - m - r if anchor == "top" else header_bottom + m + r
            _starburst(draw, cx, cy, r, int(r * 0.82), 14, accent)
            side = int(r * 1.35)
            o_font, o_lines, o_lh = fit_text(spec.offer.upper(), "black", side, side, int(r * 0.5), min_size=16, spacing=1.05)
            _text_block(canvas, o_lines, o_font, cx - side // 2, cy - (o_lh * len(o_lines)) // 2, o_lh,
                        (*dark, 255), box_w=side, align="center", shadow=False)
        else:
            bw, bh = int(W * (0.40 if landscape else 0.62)), int(H * 0.11)
            o_font, o_lines, o_lh = fit_text(spec.offer, "bold", bw - 40, bh - 20, int(bh * 0.5), min_size=16, spacing=1.05)
            used_w = int(max(_measure.textlength(line, font=o_font) for line in o_lines)) + 48
            used_h = o_lh * len(o_lines) + 28
            bx = W - m - used_w
            by = bar_top - m - used_h if anchor == "top" else header_bottom + m
            draw.rounded_rectangle((bx, by, bx + used_w, by + used_h), radius=used_h // 4, fill=accent)
            _text_block(canvas, o_lines, o_font, bx + 24, by + 14, o_lh, (*dark, 255), shadow=False)

    # 6. Bandeau de coordonnees.
    if spec.contact:
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, bar_top, W, H), fill=accent)
        c_font, c_lines, c_lh = fit_text(spec.contact, "bold", W - 2 * m, int(bar_h * 0.6), int(bar_h * 0.45), min_size=16, spacing=1.0)
        _text_block(canvas, c_lines, c_font, m, bar_top + (bar_h - c_lh * len(c_lines)) // 2, c_lh,
                    (*dark, 255), box_w=W - 2 * m, align="center", shadow=False)

    return canvas.convert("RGB")
