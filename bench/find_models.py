"""Liste des modeles text-to-image servis par Inference Providers, avec leur licence.

  python -m bench.find_models                 # les 25 plus telecharges
  python -m bench.find_models --limit 50 --provider fal-ai

Un listing ne remplace pas la lecture de la licence : "a verifier" ne veut pas dire
interdit, et "permissive" ne dispense pas de lire les conditions de la page du modele.
"""

import argparse
import os

PERMISSIVE = {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause"}


def license_of(tags: list[str]) -> str:
    for tag in tags or []:
        if tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return "inconnue"


def commercial_hint(license_id: str) -> str:
    return "permissive" if license_id in PERMISSIVE else "a verifier"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--provider", default="all", help='"all" ou un fournisseur precis (ex. fal-ai)')
    args = parser.parse_args(argv)

    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SystemExit("Installe huggingface_hub : pip install huggingface_hub")

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    try:
        models = list(
            api.list_models(
                pipeline_tag="text-to-image",
                inference_provider=args.provider,
                sort="downloads",
                limit=args.limit,
            )
        )
    except TypeError:
        raise SystemExit("Ta version de huggingface_hub est trop ancienne : pip install -U huggingface_hub")

    print(f"{'modele':55} {'licence':28} {'usage commercial':16} telechargements")
    for m in models:
        lic = license_of(m.tags)
        print(f"{m.id:55} {lic:28} {commercial_hint(lic):16} {m.downloads or 0}")
    print("\nPour tester : mets l'identifiant dans HF_MODEL (.env) ou passe-le a --models du banc d'essai.")


if __name__ == "__main__":
    main()
