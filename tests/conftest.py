import pytest

import backend.imaging as imaging


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Isole chaque test de la machine : pas de .env, pas de modele local, pas de reseau."""
    for var in ("HF_TOKEN", "HF_MODEL", "HF_PROVIDER", "ALLOW_FALLBACK", "MIRAGE_API_KEY", "LOCAL_GUIDANCE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(imaging, "get_pipe", lambda: None)
