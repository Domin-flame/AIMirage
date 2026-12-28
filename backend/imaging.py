"""Generation du fond d'affiche : fournisseur distant -> modele local -> secours.

Contrairement a la premiere version, une panne n'est plus masquee : si aucune
source n'est disponible et que ALLOW_FALLBACK est desactive, une GenerationError
est levee (l'API la transforme en erreur HTTP explicite).
"""

import hashlib
import io
import os
import random

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat

from . import config
from .briefs import STYLES

try:
    from huggingface_hub import InferenceClient
except Exception:  # bibliotheque absente : le mode distant renverra une erreur explicite
    InferenceClient = None

try:
    import torch
    from diffusers import StableDiffusionPipeline
except Exception:  # dependances lourdes optionnelles
    torch = None
    StableDiffusionPipeline = None

_pipe = None


class GenerationError(RuntimeError):
    """Aucune source d'image n'a pu produire un fond.

    fatal=True : inutile de reessayer (token refuse, credits epuises...).
    """

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


HTTP_HINTS = {
    401: ("Token refuse (401) : verifie HF_TOKEN dans .env.", True),
    402: ("Credits Hugging Face epuises ou paiement requis (402) : consulte Billing sur huggingface.co/settings/billing.", True),
    403: ("Acces refuse (403) : le token n'a pas la permission d'appeler les Inference Providers (Edit permissions).", True),
    404: ("Modele introuvable ou non servi par un fournisseur (404) : verifie HF_MODEL.", False),
    429: ("Trop de requetes (429) : attends un peu avant de reessayer.", False),
}


def local_model_available() -> bool:
    return torch is not None and StableDiffusionPipeline is not None


def get_pipe():
    """Charge le pipeline local une seule fois (CPU, lent : usage dev uniquement)."""
    global _pipe
    if _pipe is None and local_model_available():
        torch.set_grad_enabled(False)
        model = os.getenv("HF_MODEL", "").strip() or "stabilityai/sd-turbo"
        _pipe = StableDiffusionPipeline.from_pretrained(model, torch_dtype=torch.float32)
        _pipe.enable_attention_slicing()
        _pipe.to("cpu")
    return _pipe


def _http_status(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None)


def _cloud_image(prompt: str, negative: str, quality: str) -> Image.Image:
    """Appel via Inference Providers (huggingface_hub choisit le fournisseur du modele)."""
    if InferenceClient is None:
        raise GenerationError("La bibliotheque huggingface_hub n'est pas installee (pip install huggingface_hub).")
    cfg = config.hf_config()
    client = InferenceClient(provider=cfg["provider"], api_key=cfg["token"], timeout=90)
    params = (
        {"guidance_scale": 7.5, "num_inference_steps": 25}
        if quality == "quality"
        else {"guidance_scale": 6.0, "num_inference_steps": 12}
    )
    try:
        try:
            image = client.text_to_image(prompt, model=cfg["model"], negative_prompt=negative, **params)
        except Exception as exc:
            # Certains fournisseurs refusent des reglages (prompt negatif, etapes) : on retente sans.
            if _http_status(exc) not in (400, 422):
                raise
            image = client.text_to_image(prompt, model=cfg["model"])
    except GenerationError:
        raise
    except Exception as exc:  # reseau, quota, modele non disponible chez un fournisseur...
        status = _http_status(exc)
        message, fatal = HTTP_HINTS.get(status, (f"Le fournisseur d'images a echoue ({status or type(exc).__name__}).", False))
        raise GenerationError(message, fatal=fatal) from exc
    return image.convert("RGB")


def _local_image(prompt: str, negative: str, quality: str) -> Image.Image | None:
    pipe = get_pipe()
    if pipe is None:
        return None
    steps, side = (8, 640) if quality == "quality" else (4, 512)
    guidance = float(os.getenv("LOCAL_GUIDANCE", "0.0"))
    kwargs = {"negative_prompt": negative} if guidance > 1.0 else {}
    return pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=side,
        width=side,
        **kwargs,
    ).images[0]


def procedural_background(style: str, size: tuple[int, int], seed_text: str = "") -> Image.Image:
    """Fond de secours : degrade + formes floues aux couleurs du style (sans IA)."""
    w, h = size
    cfg = STYLES.get(style, STYLES["promo"])
    top, bottom = cfg["dark"], cfg["accent"]
    base = Image.linear_gradient("L").resize((w, h))  # noir (haut) -> blanc (bas)
    dark = Image.new("RGB", (w, h), top)
    light = Image.new("RGB", (w, h), tuple(int(c * 0.55) for c in bottom))
    image = Image.composite(light, dark, base)

    rng = random.Random(int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16))
    layer = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for _ in range(6):
        r = rng.randint(min(w, h) // 8, min(w, h) // 3)
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        tint = tuple(int(c * rng.uniform(0.35, 0.9)) for c in bottom)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=tint)
    layer = layer.filter(ImageFilter.GaussianBlur(min(w, h) // 10))
    return ImageChops.add(image, layer, scale=1.6)


def sharpness_score(image: Image.Image) -> float:
    """Heuristique simple (variance des contours) pour departager des candidats.

    Ce n'est PAS un detecteur de defauts anatomiques ; elle ecarte surtout les
    images floues ou vides. Un vrai controle qualite viendra plus tard.
    """
    gray = image.convert("L").resize((256, 256))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return ImageStat.Stat(edges).var[0]


def generate_background(
    prompt: str,
    negative: str,
    style: str,
    quality: str,
    candidates: int,
    size: tuple[int, int],
) -> tuple[Image.Image, str]:
    """Retourne (image, source) avec source in {"ai", "fallback"}."""
    use_cloud = config.hf_config() is not None
    results: list[Image.Image] = []
    last_error: Exception | None = None

    for _ in range(max(1, candidates)):
        try:
            image = _cloud_image(prompt, negative, quality) if use_cloud else _local_image(prompt, negative, quality)
        except Exception as exc:  # reseau, quota, modele indisponible...
            last_error = exc
            break
        if image is not None:
            results.append(image)
        else:
            break

    if results:
        best = max(results, key=sharpness_score)
        return best, "ai"

    if config.allow_fallback():
        return procedural_background(style, size, prompt), "fallback"

    if last_error is not None:
        raise GenerationError(str(last_error), fatal=getattr(last_error, "fatal", False)) from last_error
    status = config.hf_status()
    if status["token_set"] and not status["model_set"]:
        hint = "HF_TOKEN est renseigne mais HF_MODEL est vide : ajoute un modele dans .env (python -m bench.find_models)."
    elif status["model_set"] and not status["token_set"]:
        hint = "HF_MODEL est renseigne mais HF_TOKEN est vide : ajoute ton token dans .env (pas dans .env.example)."
    else:
        hint = "HF_TOKEN et HF_MODEL ne sont pas lus : verifie que le fichier s'appelle bien .env, a la racine du projet."
    raise GenerationError(hint)
