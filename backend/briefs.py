"""Catalogue metier : secteurs, styles, formats et construction du prompt.

Principe : le modele d'image ne genere que des fonds (decors, produits,
ambiances) SANS personnages. Les humains, le texte et le logo sont ajoutes
ensuite par la composition (voir compose.py). Cela evite les defauts
anatomiques et le texte illisible typiques des modeles de diffusion.
"""

# Elements negatifs communs. Attention : les modeles "turbo" tournent sans
# guidance et ignorent ce champ ; pour eux, seule la formulation du prompt compte.
BASE_NEGATIVE = (
    "people, person, face, hands, fingers, body, text, letters, words, "
    "watermark, logo, signature, blurry, low quality, deformed, "
    "oversaturated, plastic look"
)

SECTORS: dict[str, dict] = {
    "coiffure": {
        "label": "Salon de coiffure / beauté",
        "scene": "hair salon details, combs, scissors and hair care products on a styled counter, warm mirror lights",
    },
    "restaurant": {
        "label": "Restaurant / street food",
        "scene": "close-up of freshly grilled fish with fried plantains and sauces on a wooden table, steam rising",
    },
    "mode": {
        "label": "Boutique de mode",
        "scene": "colorful fabrics and folded garments on a minimalist display, boutique interior",
    },
    "telephonie": {
        "label": "Téléphonie / électronique",
        "scene": "smartphones and accessories arranged on a clean reflective surface, soft neon accents",
    },
    "evenement": {
        "label": "Événement / concert",
        "scene": "stage lights, haze and confetti, festive night atmosphere, empty stage",
    },
    "immobilier": {
        "label": "Immobilier",
        "scene": "modern residential building facade at golden hour, clear sky, tropical vegetation",
    },
    "formation": {
        "label": "Formation / école",
        "scene": "notebooks, laptop and pens on a bright desk, natural window light",
    },
    "generique": {
        "label": "Autre commerce",
        "scene": "abstract modern commercial backdrop, soft gradients, subtle geometric shapes",
    },
}

STYLES: dict[str, dict] = {
    "promo": {
        "label": "Promo percutante",
        "look": "vibrant saturated colors, high contrast, energetic lighting, bold commercial photography",
        "accent": (255, 200, 0),
        "dark": (18, 20, 34),
        "text_anchor": "top",
    },
    "premium": {
        "label": "Premium minimaliste",
        "look": "elegant, muted tones, soft cinematic lighting, generous negative space, luxury product photography",
        "accent": (214, 178, 106),
        "dark": (12, 12, 14),
        "text_anchor": "bottom",
    },
    "street": {
        "label": "Street / urbain",
        "look": "urban street atmosphere, gritty textures, strong colored lighting, contrasty, modern poster art",
        "accent": (255, 64, 129),
        "dark": (10, 10, 20),
        "text_anchor": "top",
    },
}

# nom -> (largeur, hauteur, libelle). Ces tailles conviennent au numerique ;
# pour l'impression grand format, il faudra une generation / un upscale dedie.
FORMATS: dict[str, tuple[int, int, str]] = {
    "carre": (1080, 1080, "Carré (Instagram / Facebook)"),
    "story": (1080, 1920, "Story / Statut WhatsApp"),
    "paysage": (1920, 1080, "Bannière / écran"),
    "affiche": (1414, 2000, "Affiche portrait (ratio A)"),
}


def build_prompt(sector: str, style: str, details: str = "", orientation: str = "square") -> tuple[str, str]:
    """Transforme un brief simple en (prompt, negative_prompt) pour le modele."""
    scene = SECTORS.get(sector, SECTORS["generique"])["scene"]
    look = STYLES.get(style, STYLES["promo"])["look"]
    copy_space = {
        "portrait": "upper and lower thirds",
        "landscape": "left and right sides",
    }.get(orientation, "top and bottom")
    parts = [
        scene,
        details.strip(),
        look,
        f"professional advertising photography, clean uncluttered composition, empty space at the {copy_space} for text, "
        "shallow depth of field, highly detailed, no people",
    ]
    return ", ".join(p for p in parts if p), BASE_NEGATIVE
