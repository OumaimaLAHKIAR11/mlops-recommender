
# MLOps Recommender

Système de recommandation de films basé sur MovieLens 1M (TP1 MLOps).

## Installation

Créer l'environnement virtuel :

```cmd
python -m venv venv
```

Activer l'environnement :

```cmd
venv\Scripts\activate
```

Installer les dépendances :

```cmd
pip install -r requirements.txt
```

## Données

Télécharger MovieLens 1M :

```cmd
curl -k -L -o ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
```

Décompresser le dataset :

```cmd
tar -xf ml-1m.zip -C data\raw\
```

Supprimer l'archive :

```cmd
del ml-1m.zip
```

## Exécution

Prétraitement des données :

```cmd
python src\data\load_data.py
```

Entraînement du modèle :

```cmd
python src\models\train.py
```

## Technologies utilisées

- Python
- Pandas et NumPy
- Scikit-learn
- MLflow
- DVC
- PyYAML
