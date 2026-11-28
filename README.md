# Recommender Pipeline : filtrage collaboratif ALS avec PySpark

> **EN** : End-to-end recommender system. A PySpark pipeline performs a per-user chronological split, trains an implicit-feedback ALS (matrix factorization) with hyper-parameter tuning on a validation set, evaluates top-N ranking metrics against popularity and random baselines, and serves recommendations and similar items through a FastAPI service (Docker). Works on MovieLens-format data; the bundled generator is synthetic.

Système de recommandation de films de bout en bout : **découpage temporel**, **ALS (factorisation de matrice)** avec **PySpark MLlib**, réglage des hyperparamètres, **évaluation en classement** face à des références, puis **API FastAPI** (recommandations et films similaires) déployable avec **Docker**.

## Architecture

```mermaid
flowchart LR
    A[Notes<br/>format MovieLens] --> B[Découpage temporel PySpark<br/>70 % train / 10 % val / 20 % test<br/>par utilisateur]
    B --> C[ALS feedback implicite<br/>Spark MLlib]
    C --> D[Réglage sur la validation<br/>18 configurations]
    D --> E[Évaluation sur le test<br/>vs popularité et aléatoire]
    D --> F[Modèle final<br/>toutes les données]
    F --> G[Top-10 par utilisateur<br/>+ facteurs des films]
    G --> H[API FastAPI<br/>Docker]
```

Deux moteurs suivent exactement les mêmes étapes :
- **Spark** (`--engine spark`) : fonctions de fenêtre pour le découpage, `pyspark.ml.recommendation.ALS`, anti-jointure pour exclure les films déjà vus. C'est le moteur pour de gros volumes (MovieLens 25M, par exemple).
- **NumPy** (`--engine numpy`) : une **implémentation de référence de l'ALS écrite de zéro** (équations de Hu, Koren & Volinsky). Elle sert de base de tests, de moteur sans Java et à vérifier qu'on comprend l'algorithme plutôt que d'appeler une boîte noire.

## Méthode

- **Feedback implicite** : un film noté **≥ 4** compte comme « aimé » ; l'ALS apprend, pour chaque utilisateur et chaque film, un vecteur de facteurs latents dont le produit scalaire prédit l'affinité.
- **Découpage chronologique par utilisateur** : l'entraînement utilise le passé, la validation et le test le futur de chacun. Pas de fuite d'information (vérifié par un test).
- **Réglage sur la validation uniquement** (rang ∈ {8, 16, 32}, régularisation ∈ {0,5 ; 2}, alpha ∈ {5, 10, 20}), puis réentraînement sur train + validation pour l'évaluation finale sur le test.
- **Les films déjà vus ne sont jamais recommandés** (ni dans l'évaluation, ni dans l'API).
- **Démarrage à froid** : un utilisateur inconnu reçoit les films les plus populaires, et l'API l'indique (`personalized: false`).

## Les données

Le générateur produit des notes **synthétiques au format MovieLens** : 3 000 utilisateurs, 1 500 films, 195 877 notes, avec des goûts latents, une popularité en longue traîne, un biais de sélection (on note surtout ce qu'on a des chances d'aimer) et une chronologie par utilisateur. C'est reproductible et sans souci de licence. Contrepartie : les résultats montrent que la méthode fonctionne sur ces données simulées, pas qu'elle donnerait les mêmes scores sur un vrai catalogue.

**Pour de vraies données**, le même code lit le format MovieLens :

```bash
# Téléchargez un jeu MovieLens depuis https://grouplens.org/datasets/movielens/
# (lisez ses conditions d'utilisation ; ne le redistribuez pas), par exemple ml-latest-small :
unzip ml-latest-small.zip
cp ml-latest-small/ratings.csv ml-latest-small/movies.csv data/
python -m recsys.run --engine spark
```

## Résultats

Résultats du moteur NumPy sur le jeu synthétique par défaut, évalués sur la **période de test** (2 885 utilisateurs évalués, k = 10) :

| Méthode | NDCG@10 | Recall@10 | Hit rate@10 | Couverture du catalogue |
|---|---|---|---|---|
| Aléatoire | 0,007 | 0,008 | 0,049 | 100 % |
| Popularité | 0,116 | 0,112 | 0,463 | 3,1 % |
| **ALS** (rang 16, λ 2, α 10) | **0,133** | **0,128** | **0,515** | **44,5 %** |

![Résultats](docs/results.png)

À retenir, honnêtement :
- Le gain de l'ALS sur la popularité est **réel mais modeste** : +15 % de NDCG@10 en moyenne sur 5 jeux de données générés avec des graines différentes (0,131 contre 0,114 ; l'ALS gagne dans 5 cas sur 5). La popularité est une référence très difficile à battre, c'est un résultat classique.
- **Qui en profite ?** Les utilisateurs très actifs (+25 % : 0,183 contre 0,146). Pour les utilisateurs peu actifs, l'ALS ne fait pas mieux que la popularité (0,096 contre 0,096) : avec peu d'historique, il n'a pas de quoi personnaliser.
- **Diversité** : l'ALS recommande 44,5 % du catalogue, la popularité 3,1 %. Elle propose donc bien plus de films différents, ce qui compte pour la découverte.
- Le réglage compte peu : les 3 meilleures configurations sont séparées de moins de 0,001 de NDCG sur la validation, et la régularisation retenue (2,0) est au bord de la grille, donc élargir la grille serait la première piste.
- Le moteur Spark n'est pas inclus dans ce tableau : lancez `python -m recsys.run --engine spark` pour obtenir vos chiffres (ils peuvent légèrement différer : initialisation et optimisation ne sont pas identiques).

## Installation

Prérequis : Python 3.10+ et **Java 17** (pour Spark).

```bash
python -m venv .venv && source .venv/bin/activate    # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m recsys.generate                  # données synthétiques dans data/
python -m recsys.run --engine numpy        # réglage + évaluation + recommandations (~20 s)
python -m recsys.run --engine spark        # même chose avec Spark
python -m recsys.run --engine spark --no-tune --rank 16 --reg 2 --alpha 10   # sans recherche d'hyperparamètres
python scripts/make_figures.py             # regénère docs/results.png
```

Sorties dans `results/` : `metrics.json` (configuration, réglage, métriques, segments), `recommendations.csv` (top-10 de chaque utilisateur), `popular_items.csv`, `item_factors.npz`.

## API

```bash
uvicorn api.main:app --reload       # documentation interactive : http://127.0.0.1:8000/docs
```

| Route | Rôle |
|---|---|
| `GET /recommendations/{user_id}?k=10` | top-k personnalisé (films populaires si l'utilisateur est inconnu) |
| `GET /similar/{movie_id}?k=10` | films les plus proches (similarité cosinus des facteurs latents) |
| `GET /popular?k=10` | films les plus aimés |
| `GET /health` | état du service |

## Docker

```bash
docker compose up --build                                  # API sur http://localhost:8000
docker compose --profile spark run --rm spark-pipeline     # relance le pipeline avec Spark
```

## Tests

```bash
pytest -q                     # ou : python tests/run_all.py (sans pytest)
```

Les tests vérifient : les métriques contre des valeurs calculées à la main, l'absence de fuite dans le découpage temporel, la **récupération d'une structure connue par l'ALS** (des groupes d'utilisateurs et de films) et l'exclusion des films déjà vus, la reproductibilité, le pipeline de bout en bout, le service, l'API et le moteur Spark (ces deux derniers sont ignorés automatiquement si FastAPI ou PySpark ne sont pas installés). Une CI GitHub Actions lance l'ensemble.

## Structure

```
recsys/
├── generator.py     notes synthétiques au format MovieLens
├── data.py          chargement, découpage temporel, matrices
├── als.py           ALS implicite (NumPy, implémentation de référence)
├── baselines.py     popularité, aléatoire
├── metrics.py       precision / recall / NDCG / MAP / hit rate / couverture
├── numpy_runner.py  moteur NumPy
├── spark_als.py     moteur PySpark (MLlib)
├── common.py        grille, sorties, analyse par segment
└── service.py       logique de l'API
api/main.py          API FastAPI
scripts/make_figures.py
tests/  Dockerfile  docker-compose.yml  Makefile  .github/workflows/ci.yml
```

## Limites

- Données synthétiques, une seule configuration de génération : à valider sur MovieLens.
- Évaluation hors ligne : elle ne mesure pas l'effet réel sur des utilisateurs (clics, achats).
- Pas de contenu des films (genres, descriptions) : l'ALS ne peut rien faire pour un film ou un utilisateur sans historique.
- Avec Spark, les films déjà vus sont écartés parmi les `k + 500` meilleurs candidats : un utilisateur qui a plus de 500 films vus peut recevoir moins de 10 recommandations.
- Les métriques sont calculées sur le driver à partir des seuls top-10 : prévoyez de la mémoire pour MovieLens 25M.

## Pistes d'amélioration

Modèle hybride avec les genres (pour le démarrage à froid), comparaison avec d'autres approches (BPR, voisinage item-item), test A/B simulé, stockage des recommandations dans une base (Redis, PostgreSQL), orchestration avec Airflow.
