"""Configuration lue depuis l'environnement (et un fichier .env local optionnel).

Les valeurs sont lues a chaque appel (et non a l'import) pour que les tests
et le deploiement puissent les modifier sans recharger le module.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_local_env_file() -> None:
    """Charge ROOT/.env s'il existe, sans ecraser les variables deja definies."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def hf_config() -> dict | None:
    """Parametres du fournisseur d'inference distant, ou None s'il n'est pas configure.

    HF_PROVIDER (optionnel) force un fournisseur d'Inference Providers (ex. "fal-ai",
    "together") ; par defaut "auto", Hugging Face choisit selon tes preferences de compte.
    """
    token = os.getenv("HF_TOKEN", "").strip()
    model = os.getenv("HF_MODEL", "").strip()
    if not token or not model:
        return None
    return {"token": token, "model": model, "provider": os.getenv("HF_PROVIDER", "").strip() or "auto"}


def hf_status() -> dict:
    """Indique quelles variables distantes sont renseignees (sans reveler leur valeur)."""
    return {
        "token_set": bool(os.getenv("HF_TOKEN", "").strip()),
        "model_set": bool(os.getenv("HF_MODEL", "").strip()),
    }


def allow_fallback() -> bool:
    """Si False (defaut), une panne du modele renvoie une vraie erreur HTTP.

    A mettre a True uniquement en developpement / demo, pour obtenir un fond de
    secours procedural quand aucun modele n'est disponible.
    """
    return env_bool("ALLOW_FALLBACK", False)


def cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
    return [o.strip() for o in raw.split(",") if o.strip()]


def api_key() -> str | None:
    """Cle d'API optionnelle. Si definie, tout appel doit envoyer l'en-tete X-API-Key."""
    key = os.getenv("MIRAGE_API_KEY", "").strip()
    return key or None
