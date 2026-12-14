# MLOps Recommender

Système de recommandation de films construit sur le jeu de données **MovieLens 1M**, avec une organisation de projet pensée pour le MLOps : code séparé de la configuration, données jamais modifiées à la source, suivi des expériences avec MLflow, et architecture prête pour le versionnage des données (DVC), le déploiement d'une API et la supervision du modèle.

## Aperçu

Le projet charge environ 1 million de notes (ratings) données par 6 040 utilisateurs à 3 706 films, nettoie les données, puis entraîne un modèle de référence (baseline) qui prédit la note d'un film par sa moyenne. Chaque entraînement est enregistré dans MLflow avec ses paramètres et sa performance (RMSE), ce qui permet de comparer les modèles futurs à cette référence.

| Élément | Détail |
|---|---|
| Jeu de données | MovieLens 1M (1 000 209 notes, 6 040 utilisateurs, 3 706 films) |
| Modèle actuel | Baseline : moyenne des notes par film |
| Métrique | RMSE sur les notes normalisées entre 0 et 1 |
| Suivi des expériences | MLflow |
| Résultat de la baseline | RMSE ≈ 0,197 |

## Structure du projet

```
mlops-recommender/
├── configs/
│   └── config.yaml          # Paramètres (chemins, modèle, serving)
├── data/
│   ├── raw/                 # Données brutes d'origine, jamais modifiées
│   ├── processed/           # Données nettoyées (sans doublons)
│   └── features/            # Jeux de données finaux consommés par les modèles
├── models/                  # Modèles entraînés et métriques
├── notebooks/               # Exploration et prototypage (Jupyter)
├── src/
│   ├── data/                # Ingestion et nettoyage (load_data.py)
│   ├── features/            # Préparation et transformation des données
│   ├── models/              # Entraînement et évaluation (train.py)
│   ├── serving/             # API de prédiction
│   └── monitoring/          # Suivi du modèle en production
├── tests/
│   ├── unit/                # Tests unitaires
│   └── integration/         # Tests d'intégration
├── .github/workflows/       # Automatisation CI/CD (GitHub Actions)
├── requirements.txt         # Dépendances Python
└── setup.py
```

Les dossiers `data/` suivent le principe du *data lineage* : les données brutes de `raw/` ne sont jamais altérées, chaque étape produit un nouveau jeu de données dans le dossier suivant.

## Prérequis

- Python 3.9 ou supérieur
- Git

## Installation

Cloner le dépôt :

```bash
git clone https://github.com/OumaimaLAHKIAR11/mlops-recommender.git
cd mlops-recommender
```

Créer et activer un environnement virtuel :

```bash
# Windows (cmd)
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## Données

Les données ne sont pas versionnées dans Git : il faut les télécharger dans `data/raw/`.

```bash
# Windows (cmd)
curl -L -o ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
tar -xf ml-1m.zip -C data\raw\
del ml-1m.zip

# Linux / macOS
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip -d data/raw/
rm ml-1m.zip
```

Si le téléchargement échoue à cause d'une erreur de certificat, ajouter l'option `-k` à `curl` (ou `--no-check-certificate` à `wget`).

Le fichier attendu est `data/raw/ml-1m/ratings.dat`.

## Utilisation

Toutes les commandes se lancent depuis la racine du projet.

**1. Prétraitement des données**

```bash
python src/data/load_data.py
```

Charge `ratings.dat`, supprime les doublons (même utilisateur et même film), normalise les notes entre 0 et 1 (`rating_normalized`) et écrit `data/processed/ratings_clean.csv`.

**2. Entraînement du modèle**

```bash
python src/models/train.py
```

Sépare les données en jeu d'entraînement et de test, entraîne le modèle de référence, calcule le RMSE, puis produit :

- `models/recommender.pkl` : le modèle (moyenne par film)
- `models/metrics.json` : les métriques de l'entraînement
- un run MLflow dans l'expérience `recommender-baseline`

Sous Windows, remplacer `/` par `\` dans les chemins si nécessaire.

**3. Consulter les expériences MLflow**

```bash
mlflow ui
```

Puis ouvrir http://127.0.0.1:5000 pour comparer les runs, leurs paramètres et leurs métriques.

## Configuration

Tous les paramètres sont dans `configs/config.yaml`, ce qui permet de les modifier sans toucher au code.

| Section | Paramètre | Rôle |
|---|---|---|
| `data` | `raw_path` | Chemin des données brutes |
| `data` | `processed_path` | Chemin des données nettoyées |
| `data` | `test_size` | Part des données réservée au test (0,2 = 20 %) |
| `data` | `random_seed` | Graine aléatoire pour la reproductibilité |
| `model` | `name`, `seed` | Nom et graine du modèle |
| `model` | `n_factors`, `n_epochs`, `lr_all`, `reg_all` | Hyperparamètres du futur modèle SVD |
| `serving` | `host`, `port`, `threshold` | Réglages de la future API |

## Technologies

- **Python** : langage du projet
- **Pandas et NumPy** : manipulation des données
- **Scikit-learn** : découpage des données et métriques
- **MLflow** : suivi des expériences
- **DVC** : versionnage des données (prévu)
- **PyYAML** : lecture de la configuration
- **Pytest** : tests

## Feuille de route

- [x] Structure de projet et configuration
- [x] Ingestion et nettoyage des données
- [x] Modèle de référence et suivi MLflow
- [ ] Modèle de recommandation SVD
- [ ] Versionnage des données et du pipeline avec DVC
- [ ] Tests unitaires et d'intégration
- [ ] API de prédiction (`src/serving`)
- [ ] Supervision du modèle (`src/monitoring`)
- [ ] Intégration continue avec GitHub Actions

## Données et licence

Le jeu de données MovieLens 1M est fourni par GroupLens Research (https://grouplens.org/datasets/movielens/1m/). Consulter les conditions d'utilisation sur leur site avant toute réutilisation.