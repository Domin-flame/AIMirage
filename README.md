# MirageAI

Générateur d'**affiches publicitaires pour PME locales**. Le modèle d'image ne produit
que le *fond* (décor, produit, ambiance, sans personnages) ; le titre, le logo, la photo
du client, le badge d'offre et les coordonnées sont **composés par code** avec de vraies
polices. Résultat : texte net, pas de défauts anatomiques, rendu moins « fait par une IA ».

## Lancer en local

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # puis renseigner HF_TOKEN et HF_MODEL
uvicorn backend.main:app --reload
```

Ouvrir http://127.0.0.1:8000 (le frontend est servi par le backend).

Sans modèle configuré, l'API répond **503** (plus de faux placeholder silencieux).
Pour tester la mise en page sans IA, mettre `ALLOW_FALLBACK=true` dans `.env` : un fond
de secours est utilisé et l'en-tête `X-Image-Source: fallback` l'indique.

## API

| Route | Rôle |
|---|---|
| `GET /health` | État du service (modèle local / distant, mode secours) |
| `GET /options` | Secteurs, styles et formats disponibles |
| `POST /poster` | Crée une affiche PNG (formulaire multipart) |

Champs de `POST /poster` : `business_name`*, `headline`*, `subline`, `offer`, `contact`,
`sector`, `style` (`promo`/`premium`/`street`), `format` (`carre`/`story`/`paysage`/`affiche`),
`details`, `quality`, `candidates` (1 à 4), `photo_mode` (`cadre` ou `fond`), fichiers `logo` et `photo` (12 Mo max, réduits à 2600 px, rotation EXIF appliquée).

## Configuration (`.env`)

`HF_TOKEN`, `HF_MODEL`, `HF_PROVIDER` (optionnel, defaut `auto`), `ALLOW_FALLBACK`, `MIRAGE_API_KEY`
(si défini, l'en-tête `X-API-Key` devient obligatoire), `CORS_ORIGINS`.
**Ne jamais committer `.env`.**

## Structure

- `backend/briefs.py` : secteurs, styles, formats, construction du prompt
- `backend/imaging.py` : génération du fond (distant → local → secours), choix du meilleur candidat
- `backend/compose.py` : composition de l'affiche (texte, logo, photo, badge, bandeau)
- `backend/main.py` : API FastAPI
- `tests/` : tests de l'API et de la composition (`pytest`)

## Mode « photo en fond » (sans IA, sans coût)

Avec `photo_mode=fond`, la photo du commerçant remplit l'affiche (assombrie en dégradé pour garder le texte lisible)
et **aucun modèle n'est appelé** : ni crédits, ni `HF_TOKEN`, ni `ALLOW_FALLBACK`. L'en-tête `X-Image-Source` vaut `photo`.
C'est le mode à utiliser pour valider le produit auprès de vrais commerçants. Les photos de téléphone sont acceptées
(rotation corrigée, réduction automatique dans le navigateur puis côté serveur).

## Choisir un modèle

```bash
python -m bench.find_models          # modèles d'images servis par Inference Providers + licence
```

Mets ensuite l'identifiant choisi dans `HF_MODEL` (ou compare plusieurs modèles avec le banc d'essai).
Le token doit avoir la permission d'appeler les Inference Providers. Lis toujours la licence sur la page du modèle.

## Banc d'essai qualité

Compare plusieurs modèles (et prompt brut vs enrichi) sur 16 briefs réalistes (`bench/briefs.json`, modifiables)
et produit une planche HTML avec notes de 1 à 5 et export CSV, à montrer à de vrais commerçants.

```bash
python -m bench.run_bench --models offline --max 3                       # test de la planche, sans IA, gratuit
python -m bench.run_bench --models org/modele-a org/modele-b --max 6     # modèles distants (HF_TOKEN requis)
python -m bench.run_bench --models org/modele-a --prompt-modes enriched raw
python -m bench.run_bench --models local --max 4                         # modèle local (lent sur CPU)
```

Résultats dans `bench/out/<date>/index.html`. Les échecs apparaissent comme erreurs (le mode secours est coupé
pour les vrais modèles afin de ne pas fausser la comparaison). Chaque image distante peut coûter : commence avec `--max`.

## Limites actuelles / prochaines étapes

- Pas encore de comptes, crédits, file de jobs ni stockage des résultats.
- Les formats sont adaptés au numérique ; l'impression grand format demandera plus de résolution.
- Vérifier la **licence commerciale** du modèle choisi avant de vendre.
- Les modèles « turbo » ignorent le prompt négatif : comparer plusieurs modèles sur un même jeu de briefs.
- L'ancien prototype avatar / voix / GIF a été retiré du produit (il reste dans l'historique git, commit `88ed14a`).

## Licence

Aucune licence définie pour l'instant. Les polices Poppins (`backend/fonts/`) sont sous SIL OFL 1.1.
