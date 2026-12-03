# Shadow

Shadow est un prototype expérimental de modèle de langage caractère/octet (vocabulaire de 256 valeurs), entraîné avec PyTorch. Il utilise un format de checkpoint textuel hexadécimal nommé EGSA.

> Ce dépôt ne contient pas un modèle généraliste comparable aux LLM modernes. Les benchmarks CPU mesurent des opérations matricielles et ne prouvent pas les performances d'entraînement ni la qualité linguistique.

## Architecture

- `generer_graine.py` : initialise un modèle de manière déterministe et exporte ses tenseurs au format EGSA-HEX.
- `entrainer_texte.py` : entraîne le Transformer, reprend un checkpoint PyTorch local et exporte le dernier état en EGSA-HEX.
- `tools/build_docs_corpus.py` : construit un corpus depuis des archives de documentation Markdown.
- `tools/build_wiki_corpus.py` : nettoie un dump XML.bz2 Wikipedia local.
- `.github/workflows/` : tests, entraînement manuel et benchmarks CPU/MPS.

## Installation locale

Python 3.11 recommandé.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python generer_graine.py --graine 20261130 --sortie graine/graine.hex
```

## Construire un corpus depuis des archives Markdown

```bash
python tools/build_docs_corpus.py --archives docs.tar.gz --max-mb 10 --sortie corpus
```

Le corpus et `corpus.meta.json` sont générés dans le dossier de sortie. Les archives doivent être téléchargées et vérifiées en amont. Déclarer les groupes avec `--archives-cc-by` ou `--archives-mit` ; les sources non classées restent marquées `non_precisee`. Les métadonnées conservent la licence déclarée pour chaque archive. Vérifier la licence réelle de chaque dépôt avant de le classer et conserver ses attributions.

## Entraîner

Le corpus doit être un fichier UTF-8 non vide. La validation utilise les derniers 2 % des octets. Chaque partition doit contenir au moins `ctx + 2` octets.

```bash
python entrainer_texte.py --corpus corpus/corpus.txt --graine graine/graine.hex --sortie run --minutes 5 --ctx 256
```

Sorties : `dernier.pt` (reprise PyTorch), `checkpoint.hex` (export EGSA) et `evaluation.json` (perte moyenne et bits par octet sur la partition de validation).

## GitHub Actions

- **tests** : compilation Python et tests automatisés sur push, pull request et déclenchement manuel.
- **entrainement-shadow** : téléchargement des sources, construction du corpus, entraînement et publication des artefacts.
- **bench-cpu** et **test-macos-mps** : mesures exploratoires, non équivalentes à un benchmark reproductible de qualité de modèle.

L'entraînement long est volontairement manuel. Vérifier les licences, la taille du corpus, les métadonnées et les résultats avant de considérer un checkpoint comme validé.

## Format EGSA-HEX

Le fichier contient l'en-tête `EGSA-HEX v1`, puis des blocs nommés décrivant la forme et les octets float32 little-endian encodés en hexadécimal. Il s'agit d'un format de sérialisation des poids, pas d'un langage machine ni d'un format d'exécution autonome.

## Licence

Code sous licence MIT. Les corpus générés restent soumis aux licences de leurs sources (notamment CC BY 4.0 pour MicrosoftDocs et dotnet/docs, MIT pour les dépôts Microsoft classés MIT, et CC BY-SA 4.0 pour Wikipedia). Vérifier les licences de chaque archive avant publication.
