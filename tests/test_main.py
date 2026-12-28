import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.imaging as imaging
from backend.briefs import BASE_NEGATIVE, FORMATS, build_prompt
from backend.compose import fit_text
from backend.main import app

client = TestClient(app)

FORM = {"business_name": "Salon Élégance", "headline": "Soldes de la rentrée"}


def png_bytes(size=(64, 64), color=(200, 30, 30), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def open_png(response) -> Image.Image:
    return Image.open(io.BytesIO(response.content))


# --- sante / catalogue -------------------------------------------------------

def test_health_reports_configuration():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["cloud_model_configured"] is False
    assert body["fallback_enabled"] is False


def test_options_expose_catalog():
    body = client.get("/options").json()
    assert {"sectors", "styles", "formats"} <= body.keys()
    assert body["formats"]["story"]["height"] == 1920


# --- erreurs explicites (plus de placeholder silencieux) ---------------------

def test_poster_without_any_model_returns_503():
    response = client.post("/poster", data=FORM)
    assert response.status_code == 503
    assert "indisponible" in response.json()["detail"]


def test_poster_requires_headline_and_name():
    assert client.post("/poster", data={"business_name": "X"}).status_code == 422
    assert client.post("/poster", data={"headline": "X"}).status_code == 422


@pytest.mark.parametrize("field", ["sector", "style", "format"])
def test_unknown_catalog_value_is_rejected(field, monkeypatch):
    monkeypatch.setenv("ALLOW_FALLBACK", "true")
    response = client.post("/poster", data={**FORM, field: "inconnu"})
    assert response.status_code == 422


# --- mode secours + composition ----------------------------------------------

@pytest.mark.parametrize("fmt", list(FORMATS))
def test_fallback_poster_has_expected_size_and_source(fmt, monkeypatch):
    monkeypatch.setenv("ALLOW_FALLBACK", "true")
    response = client.post("/poster", data={**FORM, "format": fmt, "style": "street", "offer": "-30%", "contact": "6 70 00 00 00"})
    assert response.status_code == 200
    assert response.headers["x-image-source"] == "fallback"
    width, height, _ = FORMATS[fmt]
    assert open_png(response).size == (width, height)


@pytest.mark.parametrize("style", ["promo", "premium", "street"])
def test_every_style_renders_with_logo_and_photo(style, monkeypatch):
    monkeypatch.setenv("ALLOW_FALLBACK", "true")
    files = {
        "logo": ("logo.png", png_bytes((120, 60), (255, 255, 255, 255), "RGBA"), "image/png"),
        "photo": ("p.png", png_bytes((400, 300)), "image/png"),
    }
    response = client.post("/poster", data={**FORM, "style": style, "subline": "Coiffures et soins", "offer": "2 pour 1"}, files=files)
    assert response.status_code == 200


# --- fournisseur distant (huggingface_hub) -----------------------------------

class FakeClientFactory:
    """Remplace InferenceClient : enregistre les appels, renvoie une image ou leve une erreur."""

    def __init__(self, fail_with=None, reject_params=False):
        self.fail_with = fail_with
        self.reject_params = reject_params
        self.init_kwargs = None
        self.calls = []

    def __call__(self, **kwargs):
        self.init_kwargs = kwargs
        factory = self

        class Client:
            def text_to_image(self, prompt, **kw):
                factory.calls.append((prompt, kw))
                if factory.reject_params and "negative_prompt" in kw:
                    raise HttpError(422)
                if factory.fail_with is not None:
                    raise factory.fail_with
                return Image.new("RGB", (512, 512), (10, 120, 200))

        return Client()


class HttpError(Exception):
    def __init__(self, status):
        self.response = type("R", (), {"status_code": status})()


def configure_cloud(monkeypatch, factory):
    monkeypatch.setenv("HF_TOKEN", "demo-token")
    monkeypatch.setenv("HF_MODEL", "demo/model")
    monkeypatch.setattr(imaging, "InferenceClient", factory)


def test_cloud_image_is_used_and_receives_negative_prompt(monkeypatch):
    factory = FakeClientFactory()
    configure_cloud(monkeypatch, factory)

    response = client.post("/poster", data=FORM)
    assert response.status_code == 200
    assert response.headers["x-image-source"] == "ai"
    assert factory.init_kwargs["api_key"] == "demo-token"
    assert factory.init_kwargs["provider"] == "auto"
    _, kwargs = factory.calls[0]
    assert kwargs["model"] == "demo/model"
    assert kwargs["negative_prompt"] == BASE_NEGATIVE


def test_provider_can_be_forced(monkeypatch):
    factory = FakeClientFactory()
    configure_cloud(monkeypatch, factory)
    monkeypatch.setenv("HF_PROVIDER", "fal-ai")
    assert client.post("/poster", data=FORM).status_code == 200
    assert factory.init_kwargs["provider"] == "fal-ai"


def test_rejected_parameters_trigger_a_bare_retry(monkeypatch):
    factory = FakeClientFactory(reject_params=True)
    configure_cloud(monkeypatch, factory)

    response = client.post("/poster", data=FORM)
    assert response.status_code == 200
    assert len(factory.calls) == 2 and factory.calls[1][1] == {"model": "demo/model"}


def test_cloud_failure_is_an_error_not_a_placeholder(monkeypatch):
    configure_cloud(monkeypatch, FakeClientFactory(fail_with=HttpError(500)))
    response = client.post("/poster", data=FORM)
    assert response.status_code == 503
    assert "500" in response.json()["detail"]


def test_missing_huggingface_hub_gives_explicit_error(monkeypatch):
    configure_cloud(monkeypatch, None)
    response = client.post("/poster", data=FORM)
    assert response.status_code == 503
    assert "huggingface_hub" in response.json()["detail"]


def test_cloud_failure_with_fallback_enabled_is_flagged(monkeypatch):
    configure_cloud(monkeypatch, FakeClientFactory(fail_with=HttpError(500)))
    monkeypatch.setenv("ALLOW_FALLBACK", "true")
    response = client.post("/poster", data=FORM)
    assert response.status_code == 200
    assert response.headers["x-image-source"] == "fallback"


# --- uploads et securite ------------------------------------------------------

def test_invalid_logo_is_rejected(monkeypatch):
    monkeypatch.setenv("ALLOW_FALLBACK", "true")
    response = client.post("/poster", data=FORM, files={"logo": ("x.png", b"not an image", "image/png")})
    assert response.status_code == 400


def test_oversized_upload_is_rejected(monkeypatch):
    monkeypatch.setenv("ALLOW_FALLBACK", "true")
    big = b"0" * (12 * 1024 * 1024 + 10)
    response = client.post("/poster", data=FORM, files={"photo": ("x.png", big, "image/png")})
    assert response.status_code == 413


def test_api_key_required_when_configured(monkeypatch):
    monkeypatch.setenv("ALLOW_FALLBACK", "true")
    monkeypatch.setenv("MIRAGE_API_KEY", "secret")
    assert client.post("/poster", data=FORM).status_code == 401
    assert client.post("/poster", data=FORM, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/poster", data=FORM, headers={"X-API-Key": "secret"}).status_code == 200


# --- unites -------------------------------------------------------------------

def test_prompt_builder_excludes_people_and_text():
    prompt, negative = build_prompt("restaurant", "premium", "ambiance chaleureuse", "portrait")
    assert "no people" in prompt and "ambiance chaleureuse" in prompt
    assert "hands" in negative and "text" in negative


def test_unknown_sector_uses_generic_scene():
    prompt, _ = build_prompt("nimporte", "promo")
    assert "abstract modern commercial backdrop" in prompt


def test_fit_text_stays_inside_box():
    from backend.compose import _measure

    font, lines, line_h = fit_text("Une phrase assez longue pour devoir passer sur plusieurs lignes", "black", 500, 200, 120)
    assert max(_measure.textlength(line, font=font) for line in lines) <= 500
    assert line_h * len(lines) <= 200


def test_sharpness_prefers_detailed_image():
    flat = Image.new("RGB", (256, 256), (120, 120, 120))
    detailed = Image.effect_noise((256, 256), 40).convert("RGB")
    assert imaging.sharpness_score(detailed) > imaging.sharpness_score(flat)


def test_prices_are_never_split_across_lines():
    from backend.compose import _wrap, glue_numbers, load_font

    assert glue_numbers("2 500 F") == "2\u00a0500\u00a0F"
    assert glue_numbers("Dès 50 000 F/mois") == "Dès 50\u00a0000\u00a0F/mois"
    font = load_font(60, "black")
    lines = _wrap("Promo 2 500 F", font, 300)
    assert not any(line.strip() in ("F", "500 F") for line in lines)


def test_missing_model_variable_is_named_in_the_error(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "demo-token")
    response = client.post("/poster", data=FORM)
    assert response.status_code == 503
    assert "HF_MODEL est vide" in response.json()["detail"]
    assert client.get("/health").json()["hf_env"] == {"token_set": True, "model_set": False}


@pytest.mark.parametrize("status,expected", [(402, "Credits Hugging Face epuises"), (404, "Modele introuvable"), (403, "permission")])
def test_provider_errors_have_actionable_messages(status, expected, monkeypatch):
    configure_cloud(monkeypatch, FakeClientFactory(fail_with=HttpError(status)))
    response = client.post("/poster", data=FORM)
    assert response.status_code == 503
    assert expected in response.json()["detail"]


# --- mode "photo en fond" (sans modele, sans cout) ----------------------------

def jpeg_bytes(size=(400, 200), color=(10, 200, 30), orientation=None) -> bytes:
    image = Image.new("RGB", size, color)
    buf = io.BytesIO()
    if orientation:
        exif = image.getexif()
        exif[0x0112] = orientation
        image.save(buf, format="JPEG", exif=exif)
    else:
        image.save(buf, format="JPEG")
    return buf.getvalue()


def test_photo_as_background_needs_no_model_and_no_fallback():
    files = {"photo": ("p.jpg", jpeg_bytes(), "image/jpeg")}
    response = client.post("/poster", data={**FORM, "photo_mode": "fond", "format": "story"}, files=files)
    assert response.status_code == 200
    assert response.headers["x-image-source"] == "photo"
    assert open_png(response).size == FORMATS["story"][:2]


def test_photo_as_background_never_calls_the_provider(monkeypatch):
    factory = FakeClientFactory()
    configure_cloud(monkeypatch, factory)
    files = {"photo": ("p.jpg", jpeg_bytes(), "image/jpeg")}
    assert client.post("/poster", data={**FORM, "photo_mode": "fond"}, files=files).status_code == 200
    assert factory.calls == []


def test_photo_background_mode_without_photo_is_rejected():
    response = client.post("/poster", data={**FORM, "photo_mode": "fond"})
    assert response.status_code == 400
    assert "photo" in response.json()["detail"]


def test_framed_photo_mode_still_needs_a_background_source():
    files = {"photo": ("p.jpg", jpeg_bytes(), "image/jpeg")}
    assert client.post("/poster", data={**FORM, "photo_mode": "cadre"}, files=files).status_code == 503


def test_invalid_photo_mode_is_rejected():
    assert client.post("/poster", data={**FORM, "photo_mode": "autre"}).status_code == 422


def test_phone_photo_rotation_is_applied():
    from fastapi import UploadFile

    from backend.main import read_upload_image

    upload = UploadFile(file=io.BytesIO(jpeg_bytes((400, 200), orientation=6)), filename="p.jpg")
    assert read_upload_image(upload, "Photo").size == (200, 400)


def test_large_photo_is_downscaled_on_read():
    from fastapi import UploadFile

    from backend.main import MAX_SIDE, read_upload_image

    buf = io.BytesIO()
    Image.new("RGB", (5200, 3000), (200, 180, 160)).save(buf, format="JPEG", quality=60)
    upload = UploadFile(file=io.BytesIO(buf.getvalue()), filename="big.jpg")
    assert max(read_upload_image(upload, "Photo").size) <= MAX_SIDE
