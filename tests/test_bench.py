import json

from bench.run_bench import main


def test_offline_bench_builds_sheet(tmp_path):
    out = main(["--models", "offline", "--prompt-modes", "enriched", "raw", "--max", "2", "--out", str(tmp_path)])
    page = (out / "index.html").read_text(encoding="utf-8")
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert "Banc d'essai" in page and "exportCsv" in page
    assert len(results) == 2 and all(len(cells) == 2 for cells in results.values())
    assert len(list(out.glob("*.jpg"))) == 2 * 2 * 2  # affiche + fond, par brief et par config


def test_real_model_failure_is_reported_not_hidden(tmp_path, monkeypatch):
    import backend.imaging as imaging

    class Boom(Exception):
        response = type("R", (), {"status_code": 500})()

    def broken_client(**kwargs):
        class C:
            def text_to_image(self, *a, **k):
                raise Boom()

        return C()

    monkeypatch.setenv("HF_TOKEN", "demo")
    monkeypatch.setattr(imaging, "InferenceClient", broken_client)
    out = main(["--models", "org/modele", "--max", "1", "--out", str(tmp_path)])
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    cell = next(iter(next(iter(results.values())).values()))
    assert "error" in cell


def test_license_helpers():
    from bench.find_models import commercial_hint, license_of

    assert license_of(["diffusers", "license:apache-2.0"]) == "apache-2.0"
    assert license_of([]) == "inconnue"
    assert commercial_hint("apache-2.0") == "permissive"
    assert commercial_hint("creativeml-openrail-m") == "a verifier"


def test_bench_stops_on_payment_error(tmp_path, monkeypatch):
    import pytest

    import backend.imaging as imaging

    class Pay(Exception):
        response = type("R", (), {"status_code": 402})()

    calls = []

    def client_factory(**kwargs):
        class C:
            def text_to_image(self, *a, **k):
                calls.append(1)
                raise Pay()

        return C()

    monkeypatch.setenv("HF_TOKEN", "demo")
    monkeypatch.setattr(imaging, "InferenceClient", client_factory)
    with pytest.raises(SystemExit) as exc:
        main(["--models", "org/a", "org/b", "--max", "5", "--out", str(tmp_path)])
    assert "Credits Hugging Face" in str(exc.value)
    assert len(calls) == 1  # arret immediat : pas d'appels inutiles
