"""MirageAI : generateur d'affiches publicitaires pour PME locales.

Le modele d'image fournit uniquement le fond ; le texte, le logo, la photo du
client et les coordonnees sont composes ensuite (voir compose.py).
"""

import gc
import io
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from . import config
from .briefs import FORMATS, SECTORS, STYLES, build_prompt
from .compose import PosterSpec, compose_poster
from .imaging import GenerationError, generate_background, local_model_available

config.load_local_env_file()

MAX_UPLOAD_BYTES = 12 * 1024 * 1024   # les photos de telephone depassent souvent 5 Mo
MAX_UPLOAD_PIXELS = 80_000_000
MAX_SIDE = 2600                       # cote maximal conserve apres lecture

app = FastAPI(
    title="MirageAI",
    version="0.2.0",
    description="Affiches publicitaires pour PME locales : fond IA + composition professionnelle.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Image-Source"],
)


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Protege l'API si MIRAGE_API_KEY est defini (sinon ouverte : usage local)."""
    expected = config.api_key()
    if expected is not None and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Cle d'API absente ou invalide.")


def read_upload_image(upload: UploadFile | None, label: str) -> Image.Image | None:
    """Lit et valide une image envoyee par le client (taille, format, dimensions)."""
    if upload is None or not upload.filename:
        return None
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{label} : fichier trop volumineux (12 Mo maximum).")
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_UPLOAD_PIXELS:
            raise ValueError("dimensions excessives")
        if image.format == "JPEG":
            image.draft("RGB", (MAX_SIDE, MAX_SIDE))  # decodage reduit : rapide et peu gourmand en memoire
        image.load()
        image = ImageOps.exif_transpose(image)  # photos de telephone : applique la rotation EXIF
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    except Exception:
        raise HTTPException(status_code=400, detail=f"{label} : image invalide ou non supportee.") from None
    return image


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "local_model_available": local_model_available(),
        "cloud_model_configured": config.hf_config() is not None,
        "hf_env": config.hf_status(),
        "fallback_enabled": config.allow_fallback(),
    }


@app.get("/options")
def options():
    """Catalogue utilise par le frontend pour construire le formulaire."""
    return {
        "sectors": {key: v["label"] for key, v in SECTORS.items()},
        "styles": {key: v["label"] for key, v in STYLES.items()},
        "formats": {key: {"width": w, "height": h, "label": label} for key, (w, h, label) in FORMATS.items()},
    }


@app.post("/poster", dependencies=[Depends(require_api_key)])
def create_poster(
    business_name: Annotated[str, Form(min_length=1, max_length=60)],
    headline: Annotated[str, Form(min_length=1, max_length=80)],
    sector: Annotated[str, Form()] = "generique",
    style: Annotated[str, Form()] = "promo",
    format: Annotated[str, Form()] = "carre",
    subline: Annotated[str, Form(max_length=140)] = "",
    offer: Annotated[str, Form(max_length=40)] = "",
    contact: Annotated[str, Form(max_length=100)] = "",
    details: Annotated[str, Form(max_length=200)] = "",
    quality: Annotated[str, Form(pattern=r"^(fast|quality)$")] = "fast",
    candidates: Annotated[int, Form(ge=1, le=4)] = 1,
    photo_mode: Annotated[str, Form(pattern=r"^(cadre|fond)$")] = "cadre",
    logo: Annotated[UploadFile | None, File()] = None,
    photo: Annotated[UploadFile | None, File()] = None,
):
    """Genere une affiche PNG. En-tete X-Image-Source : "ai", "photo" ou "fallback"."""
    for value, catalog, label in ((sector, SECTORS, "sector"), (style, STYLES, "style"), (format, FORMATS, "format")):
        if value not in catalog:
            raise HTTPException(status_code=422, detail=f"{label} inconnu : {value!r}. Valeurs : {', '.join(catalog)}.")

    width, height, _ = FORMATS[format]
    orientation = "landscape" if width > height * 1.2 else "portrait" if height > width * 1.2 else "square"
    logo_img = read_upload_image(logo, "Logo")
    photo_img = read_upload_image(photo, "Photo")

    if photo_mode == "fond":
        # La photo du client sert de fond : aucune generation, donc ni modele ni cout.
        if photo_img is None:
            raise HTTPException(status_code=400, detail="Le mode « photo en fond » demande une photo.")
        background, source, poster_photo, grain = photo_img, "photo", None, False
    else:
        prompt, negative = build_prompt(sector, style, details, orientation)
        try:
            background, source = generate_background(prompt, negative, style, quality, candidates, (width, height))
        except GenerationError as exc:
            raise HTTPException(status_code=503, detail=f"Generation d'image indisponible : {exc}") from exc
        poster_photo, grain = photo_img, True

    spec = PosterSpec(
        business_name=business_name.strip(),
        headline=headline.strip(),
        subline=subline.strip(),
        offer=offer.strip(),
        contact=contact.strip(),
        style=style,
        logo=logo_img,
        photo=poster_photo,
    )
    poster = compose_poster(background, spec, (width, height), grain=grain)

    buffer = io.BytesIO()
    poster.save(buffer, format="PNG")
    buffer.seek(0)
    gc.collect()
    return StreamingResponse(
        buffer,
        media_type="image/png",
        headers={"Cache-Control": "no-store", "X-Image-Source": source},
    )


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/app/")


app.mount("/app", StaticFiles(directory=str(config.ROOT / "frontend"), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
