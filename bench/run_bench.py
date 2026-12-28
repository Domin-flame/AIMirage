"""Banc d'essai de qualite : memes briefs, plusieurs modeles / modes de prompt.

Genere une planche HTML (lignes = briefs, colonnes = configurations) a montrer
a de vrais commercants, avec une note de 1 a 5 par affiche et un export CSV.

Exemples (depuis la racine du projet) :
  python -m bench.run_bench --models offline --max 3          # test de la planche, sans IA
  python -m bench.run_bench --models org/modele-a org/modele-b --prompt-modes enriched raw
  python -m bench.run_bench --models local --max 4            # modele local (lent sur CPU)

Entrees de --models :
  offline   fond de secours procedural (verifie seulement la mise en page)
  local     pipeline local diffusers (torch requis)
  <id HF>   modele via le fournisseur distant (HF_TOKEN requis, chaque image coute)

Les echecs sont affiches comme des erreurs dans la planche : le mode secours est
desactive pour les vrais modeles afin de ne pas fausser la comparaison.
"""

import argparse
import contextlib
import html
import json
import os
import time
from datetime import datetime
from pathlib import Path

from backend import imaging
from backend.briefs import FORMATS, SECTORS, build_prompt
from backend.compose import PosterSpec, compose_poster

HERE = Path(__file__).parent
ENV_KEYS = ("HF_TOKEN", "HF_MODEL", "HF_PROVIDER", "ALLOW_FALLBACK")


@contextlib.contextmanager
def env_for(model: str):
    """Configure l'environnement pour une entree de --models, puis le restaure."""
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    try:
        if model == "offline":
            os.environ.pop("HF_TOKEN", None)
            os.environ["ALLOW_FALLBACK"] = "true"
        elif model == "local":
            os.environ.pop("HF_TOKEN", None)
            os.environ["ALLOW_FALLBACK"] = "false"
        else:
            if not saved["HF_TOKEN"]:
                raise SystemExit("HF_TOKEN absent : definis-le dans .env pour tester un modele distant.")
            os.environ["HF_MODEL"] = model
            os.environ["ALLOW_FALLBACK"] = "false"
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def raw_prompt(brief: dict) -> tuple[str, str]:
    """Prompt naif (reference) : ce que ferait un utilisateur sans enrichissement."""
    return f"{SECTORS[brief['sector']]['label']}, {brief['headline']}", ""


def run_cell(brief, model, mode, candidates, quality, out_dir: Path, stem: str) -> dict:
    width, height, _ = FORMATS[brief["format"]]
    orientation = "landscape" if width > height * 1.2 else "portrait" if height > width * 1.2 else "square"
    prompt, negative = (
        build_prompt(brief["sector"], brief["style"], brief.get("details", ""), orientation)
        if mode == "enriched"
        else raw_prompt(brief)
    )
    started = time.time()
    try:
        with env_for(model):
            background, source = imaging.generate_background(
                prompt, negative, brief["style"], quality, candidates, (width, height)
            )
    except imaging.GenerationError as exc:
        return {"error": str(exc), "fatal": exc.fatal, "seconds": round(time.time() - started, 1)}

    spec = PosterSpec(
        business_name=brief["business_name"],
        headline=brief["headline"],
        subline=brief.get("subline", ""),
        offer=brief.get("offer", ""),
        contact=brief.get("contact", ""),
        style=brief["style"],
    )
    poster = compose_poster(background, spec, (width, height))
    poster.save(out_dir / f"{stem}.jpg", quality=90)
    background.convert("RGB").save(out_dir / f"{stem}_fond.jpg", quality=90)
    return {"image": f"{stem}.jpg", "background": f"{stem}_fond.jpg", "source": source,
            "seconds": round(time.time() - started, 1), "prompt": prompt}


def render_sheet(briefs, configs, results, out_dir: Path) -> None:
    head = "".join(f"<th>{html.escape(label)}</th>" for label, _, _ in configs)
    rows = []
    for brief in briefs:
        cells = []
        for label, _, _ in configs:
            r = results[brief["id"]][label]
            if "error" in r:
                body = f'<div class="err">Échec : {html.escape(r["error"])}</div>'
            else:
                note = "fond de secours (pas d'IA)" if r["source"] == "fallback" else "IA"
                body = (
                    f'<a href="{r["image"]}"><img loading="lazy" src="{r["image"]}"></a>'
                    f'<div class="meta">{note} · {r["seconds"]} s · <a href="{r["background"]}">fond seul</a></div>'
                    f'<select data-brief="{html.escape(brief["id"])}" data-config="{html.escape(label)}">'
                    '<option value="">Note…</option>' + "".join(f"<option>{n}</option>" for n in range(1, 6)) + "</select>"
                )
            cells.append(f"<td>{body}</td>")
        rows.append(f'<tr><th class="rowh">{html.escape(brief["id"])}<br><small>{html.escape(brief["format"])}</small></th>{"".join(cells)}</tr>')

    page = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>MirageAI : banc d'essai</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e5e7eb;margin:20px}}
table{{border-collapse:collapse}} th,td{{border:1px solid #334155;padding:8px;vertical-align:top;text-align:center}}
th{{background:#111827;position:sticky;top:0}} .rowh{{text-align:left;position:static;min-width:120px}}
img{{max-width:260px;max-height:260px;border-radius:6px;display:block;margin:auto}}
.meta{{font-size:.75rem;color:#94a3b8;margin:4px 0}} .err{{color:#f87171;max-width:260px;font-size:.8rem}}
select{{background:#0b1120;color:#e5e7eb;border:1px solid #334155;border-radius:6px;padding:4px}}
button{{margin:10px 0;padding:10px 16px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-weight:700;cursor:pointer}}
a{{color:#60a5fa}}
</style></head><body>
<h1>Banc d'essai MirageAI</h1>
<p>Notez chaque affiche de 1 (mauvaise) à 5 (je la publierais), idéalement avec de vrais commerçants, puis exportez.</p>
<button onclick="exportCsv()">Exporter les notes (CSV)</button>
<table><tr><th></th>{head}</tr>{''.join(rows)}</table>
<script>
function exportCsv() {{
  const lines = ['brief,config,note'];
  document.querySelectorAll('select[data-brief]').forEach(s => {{
    if (s.value) lines.push([s.dataset.brief, s.dataset.config, s.value].map(v => '"' + v.replace(/"/g, '""') + '"').join(','));
  }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n')], {{type: 'text/csv'}}));
  a.download = 'notes_banc_essai.csv'; a.click();
}}
</script></body></html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["offline"])
    parser.add_argument("--prompt-modes", nargs="+", choices=["enriched", "raw"], default=["enriched"])
    parser.add_argument("--briefs", default=str(HERE / "briefs.json"))
    parser.add_argument("--max", type=int, default=0, help="limite le nombre de briefs (controle des couts)")
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--quality", choices=["fast", "quality"], default="fast")
    parser.add_argument("--delay", type=float, default=0.0, help="pause entre appels (secondes)")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    briefs = json.loads(Path(args.briefs).read_text(encoding="utf-8"))
    if args.max:
        briefs = briefs[: args.max]
    configs = [(f"{m} / {mode}", m, mode) for m in args.models for mode in args.prompt_modes]

    remote = [c for c in configs if c[1] not in ("offline", "local")]
    if remote:
        calls = len(briefs) * len(remote) * args.candidates
        print(f"Attention : environ {calls} appels payants/limites au fournisseur distant.")

    out_dir = Path(args.out) if args.out else HERE / "out" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for brief in briefs:
        results[brief["id"]] = {}
        for i, (label, model, mode) in enumerate(configs):
            stem = f"{brief['id']}__c{i}"
            r = run_cell(brief, model, mode, args.candidates, args.quality, out_dir, stem)
            results[brief["id"]][label] = r
            print(f"[{brief['id']}] {label}: {'ERREUR ' + r['error'] if 'error' in r else str(r['seconds']) + ' s'}")
            if r.get("fatal"):
                (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
                raise SystemExit(f"\nArret : {r['error']}\nInutile de continuer tant que ce probleme n'est pas regle.")
            if args.delay:
                time.sleep(args.delay)

    render_sheet(briefs, configs, results, out_dir)
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nPlanche : {out_dir / 'index.html'}")
    return out_dir


if __name__ == "__main__":
    main()
