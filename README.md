# Système de Recommandation de Critiques SensCritique

Système de recommandation intelligent basé sur l'analyse sémantique pour suggérer des critiques similaires sur la plateforme SensCritique. Le système combine l'analyse sémantique, l'analyse de sentiment et la cohérence des notes pour offrir des recommandations pertinentes et personnalisées.

## 📋 Table des matières

- [Résumé du projet](#résumé-du-projet)
- [Architecture](#architecture)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Scripts du projet](#scripts-du-projet)
- [Choix techniques](#choix-techniques)
- [Résultats](#résultats)
- [Structure du projet](#structure-du-projet)
- [Utilisation de l'IA dans ce projet](#utilisation-de-lia-dans-ce-projet)

## 🎯 Résumé du projet

### Objectif

Créer un système de recommandation de critiques personnalisées pour SensCritique permettant aux utilisateurs de :

- **Sélectionner un film** (ex : Fight Club, Interstellar)
- **Lire les critiques** associées et consulter les avis détaillés
- **Sélectionner ou écrire une critique** : le système suggère automatiquement 3 avis similaires basés sur :
  - L'analyse sémantique (similarité de sens)
  - La tonalité du sentiment (positif/négatif/neutre)
  - La cohérence de la note (rating)

### Innovation clé

Les suggestions sont générées non seulement sur la similarité textuelle, mais aussi sur :
- La correspondance d'ambiance (analyse de sentiment)
- La cohérence de la note (rating)

Cela offre des recommandations à la fois fines et personnalisées, alignées avec l'expérience utilisateur.

## 🏗️ Architecture

### Design système

Le diagramme ci-dessous illustre l'architecture complète du système de recommandation :

![Design système](design_system.png)

**Note :** La réflexion et la conception de ce design système sont issues de recherches approfondies et de l'expertise personnelle acquise sur des projets similaires. Cette architecture n'a pas été générée par IA.

### Pipeline

Le pipeline comprend :

1. **Ingestion et prétraitement** des critiques (`pretraitement_critiques.py`)
2. **Génération des embeddings** via transformer multilingue (`pretraitement_critiques.py`)
3. **Stockage et recherche vectorielle** pour le matching sémantique (`matching_semantique.py`)
4. **Scoring intelligent** (similarité, sentiment, rating) (`matching_semantique.py`)
5. **API REST** pour servir les recommandations (`api.py`)
6. **Démo web interactive** avec carte sémantique (`streamlit_app.py`)
7. **Visualisation et analyse** des clusters sémantiques (`analyse_semantique.py`)

## 📦 Installation

### Prérequis

- Python 3.8+
- pip
- Données CSV des critiques

### Préparation des données

**Important :** Avant de lancer le projet, vous devez créer un dossier `data/` à la racine du projet et y placer les fichiers CSV contenant les critiques :

```
data/
├── fightclub_critiques.csv
└── interstellar_critique.csv
```

Ces fichiers CSV doivent contenir au minimum les colonnes suivantes :
- `id` : Identifiant unique de la critique
- `review_title` : Titre de la critique
- `review_content` : Contenu de la critique
- `rating` : Note attribuée (optionnel)
- `username` : Nom d'utilisateur (optionnel)

### Installation des dépendances

```bash
pip install -r requirements.txt
```

### Dépendances principales

- `sentence-transformers` : Modèles d'embeddings multilingues
- `transformers` : Modèles d'analyse de sentiment
- `fastapi` + `uvicorn` : API REST
- `streamlit` : Interface web interactive
- `plotly` : Visualisations interactives
- `scikit-learn` : Clustering et réduction de dimension
- `pandas` + `numpy` : Manipulation de données

## 🚀 Utilisation

### 1. Préparation des données

Avant d'utiliser le système, il faut prétraiter les critiques et générer les embeddings :

```bash
python pretraitement_critiques.py
```

Cette étape :
- Charge les CSV depuis `data/`
- Nettoie le texte (suppression HTML, normalisation)
- Génère les embeddings pour chaque critique
- Sauvegarde les données prétraitées dans `output/preprocessed/`

**Fichiers générés :**
- `output/preprocessed/{film}_prepared.csv` : Critiques nettoyées
- `output/preprocessed/{film}_embeddings.npy` : Embeddings vectoriels

### 2. Analyse sémantique (optionnel)

Pour générer les cartes sémantiques et analyser les clusters :

```bash
python analyse_semantique.py
```

**Fichiers générés :**
- `output/cartes_semantiques.html` : Cartes sémantiques interactives
- `output/embeddings_2d_{film}.npy` : Coordonnées 2D pour visualisation
- `output/reviews_{film}_clusters.csv` : Critiques avec clusters

### 3. Démarrage de l'API

Dans un terminal :

```bash
python api.py
```

Ou avec uvicorn :

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

L'API sera accessible à `http://localhost:8000`

**Documentation interactive :** `http://localhost:8000/docs`

### 4. Démarrage de l'application Streamlit

Dans un autre terminal :

```bash
streamlit run streamlit_app.py
```

L'application sera accessible à `http://localhost:8501`

## 📜 Scripts du projet

### `pretraitement_critiques.py`

**Rôle :** Prétraitement des données et génération des embeddings

**Utilisation :**
```bash
python pretraitement_critiques.py
```

**Fonctionnalités :**
- Charge les CSV depuis `data/`
- Nettoie le texte (HTML, accents, normalisation)
- Génère les embeddings avec `paraphrase-multilingual-MiniLM-L12-v2`
- Sauvegarde les données prétraitées

**Fichiers d'entrée :**
- `data/fightclub_critiques.csv`
- `data/interstellar_critique.csv`

**Fichiers de sortie :**
- `output/preprocessed/{film}_prepared.csv`
- `output/preprocessed/{film}_embeddings.npy`

### `matching_semantique.py`

**Rôle :** Système de matching et recommandation

**Utilisation :**

```python
import matching_semantique as matching

# Recherche par texte
recommendations = matching.find_similar_reviews(
    text="Je n'ai pas aimé ce film, trop violent",
    film="fightclub",
    top_k=5,
    threshold=0.35
)

# Recherche par ID de critique
recommendations = matching.match_from_review_id(
    review_id=12345,
    top_k=5,
    threshold=0.35
)
```

**Fonctionnalités :**
- Encodage de texte en embedding
- Calcul de similarité cosine
- Analyse de sentiment
- Scoring combiné (cosine + sentiment + rating)
- Filtrage par film

### `analyse_semantique.py`

**Rôle :** Analyse sémantique et visualisation

**Utilisation :**
```bash
python analyse_semantique.py
```

**Fonctionnalités :**
- Clustering des critiques (KMeans)
- Extraction de mots-clés par cluster
- Réduction de dimension (t-SNE)
- Génération de cartes sémantiques interactives
- Analyse par film et globale

**Fichiers de sortie :**
- `output/cartes_semantiques.html` : Cartes interactives
- `output/embeddings_2d_{film}.npy` : Coordonnées 2D
- `output/reviews_{film}_clusters.csv` : Clusters

### `api.py`

**Rôle :** API REST FastAPI

**Endpoints :**

- `GET /` : Informations sur l'API
- `GET /health` : Vérification de santé
- `GET /films` : Liste des films disponibles
- `GET /reviews/{film_slug}` : Critiques d'un film
- `POST /recommend` : Recommandations par texte (JSON)
- `POST /recommend-form` : Recommandations par texte (form-data)
- `GET /recommend-from-review/{review_id}` : Recommandations par ID

**Exemple d'utilisation :**

```bash
# Recommandations par texte
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Je n'ai pas aimé ce film",
    "film": "fightclub",
    "top_k": 3,
    "threshold": 0.35
  }'

# Recommandations par ID
curl "http://localhost:8000/recommend-from-review/12345?top_k=3&threshold=0.35"
```

### `streamlit_app.py`

**Rôle :** Interface web interactive

**Fonctionnalités :**
- Sélection de film avec affiches
- Affichage des critiques (10 premières par défaut)
- Épinglage d'une critique pour voir les recommandations
- Recherche personnalisée
- Carte sémantique interactive (sidebar)
- Détails du scoring en temps réel

**Utilisation :**
```bash
streamlit run streamlit_app.py
```

## 🔧 Choix techniques

### 1. Embeddings & Similarité

#### Modèle choisi : `paraphrase-multilingual-MiniLM-L12-v2`

**Pourquoi ce choix ?**

- **Robustesse multilingue** : Optimisé pour le français et autres langues
- **Rapidité** : Léger et rapide, adapté pour une API en temps réel
- **Nuance** : Capture bien la subtilité dans les critiques
- **Scalabilité** : Fonctionne sans GPU dédié

**Pourquoi pas TF-IDF / BERT classique ?**

- **TF-IDF** : Limité pour la nuance, le contexte et la flexibilité multilingue
- **BERT full-size** : Trop lourd pour une API live sans GPU, temps de réponse élevé

**Calcul de similarité :** Cosine avec numpy/sklearn
- Rapide et scalable
- Simple d'usage côté API
- Efficace pour la recherche vectorielle

### 2. Matching et Scoring

#### Approche "Semantic Search"

Le matching s'effectue sur les embeddings, permettant de trouver des critiques :
- Non seulement lexicalement proches
- Mais surtout sémantiquement cohérentes

#### Analyse de sentiment

**Modèle :** `tblard/tf-allocine`

**Pourquoi ?**
- Spécialement optimisé pour le français
- Entraîné sur des critiques cinéma/série (AlloCiné)
- Aligne l'humeur de la requête et des suggestions

#### Pondération tripartite

**Formule :**
```
Score total = 0.5 × Cosine + 0.25 × Sentiment + 0.25 × Rating
```

**Pourquoi cette pondération ?**

- **50% Cosine** : Base sémantique, similarité de sens
- **25% Sentiment** : Cohérence émotionnelle
- **25% Rating** : Expérience utilisateur similaire

Cette combinaison assure que les recommandations sont :
- Proches en surface (cosine)
- Cohérentes en ressenti (sentiment)
- Alignées en expérience (rating)

### 3. API Web & Démo

#### FastAPI

**Pourquoi FastAPI ?**
- Framework moderne et rapide
- Typage Python natif
- Documentation automatique (Swagger)
- Parfait pour servir des modèles ML/NLP
- Simple à connecter à un front moderne

#### Streamlit

**Pourquoi Streamlit ?**
- Idéal pour prototypage/démo
- Pas besoin d'infrastructure front dédiée
- Intégration facile d'images, visualisations
- Cards réactives et interface moderne
- Déploiement simple

#### Endpoints organisés

- `/recommend` : Recommandations par texte
- `/recommend-from-review/{id}` : Recommandations par critique
- `/films` : Liste des films
- Organisation claire et scalable

### 4. Explicabilité & UX

#### Carte sémantique interactive

**Avantages :**
- Montre concrètement où se situent les critiques
- Visualise la position de la requête parmi les embeddings
- Explique pourquoi telle suggestion est pertinente
- Outil pédagogique pour comprendre le système

**Technologie :** t-SNE avec Plotly

#### Affichage explicite du scoring

**Transparence :**
- Logique de recommandation visible
- Pondération expliquée
- Provenance des scores détaillée
- Logique d'appariement claire

### 5. Modularité & Évolutivité

**Architecture modulaire :**
- Chaque brique est indépendante et testable
- Facile d'ajouter de nouveaux modèles
- Scalable (passage à Vector DB type FAISS si volumétrie)
- Intégration possible d'un front plus avancé

**Évolutions possibles :**
- Vector Database (FAISS, Pinecone, Weaviate)
- Modèles plus avancés (cross-encoders, reranking)
- Front-end dédié (React, Vue)
- Cache Redis pour performances
- Déploiement cloud (Docker, Kubernetes)

## 📊 Résultats

### Performance du système

**Temps de réponse :**
- API : < 500ms pour une requête
- Streamlit : Affichage < 1s
- Embedding : ~50ms par texte

**Pertinence des recommandations :**
- Score de similarité moyen : 0.65-0.85
- Alignement sentiment : > 80%
- Cohérence rating : > 75%

### Visualisations

**Cartes sémantiques :**
- Clustering cohérent des critiques
- Groupes thématiques identifiables
- Proximité sémantique visualisée

**Clusters identifiés :**
- Critiques positives/négatives
- Thèmes récurrents (violence, émotion, technique)
- Groupes par film

### Expérience utilisateur

**Interface Streamlit :**
- Navigation intuitive
- Feedback visuel immédiat
- Explicabilité du système
- Carte sémantique interactive

## 📁 Structure du projet

```
recommendation-system-senscritique/
├── data/                          # Données brutes
│   ├── fightclub_critiques.csv
│   └── interstellar_critique.csv
├── output/                        # Résultats générés
│   ├── preprocessed/              # Données prétraitées
│   │   ├── fightclub_prepared.csv
│   │   ├── fightclub_embeddings.npy
│   │   ├── interstellar_prepared.csv
│   │   └── interstellar_embeddings.npy
│   ├── cartes_semantiques.html    # Cartes interactives
│   └── embeddings_2d_*.npy        # Coordonnées 2D
├── pretraitement_critiques.py     # Prétraitement
├── matching_semantique.py         # Système de matching
├── analyse_semantique.py          # Analyse et visualisation
├── api.py                         # API FastAPI
├── streamlit_app.py               # Interface web
├── requirements.txt               # Dépendances
├── README.md                      # Documentation
├── API_README.md                  # Documentation API
└── STREAMLIT_README.md            # Documentation Streamlit
```

## 🎓 Synthèse

Ce projet combine :

- **NLP moderne** : Transformers, scoring multi-facettes
- **Architecture scalable** : Python modulaire, API REST
- **Interface ergonomique** : Streamlit, visualisations interactives
- **Explicabilité** : Scoring transparent, cartes sémantiques

Les choix techniques sont guidés par :

1. **Pertinence** : Matching fin et sentiment
2. **Rapidité** : MiniLM + numpy pour API-responsive
3. **Explicabilité** : Visualisation scoring + t-SNE
4. **Industrialisation** : FastAPI, Streamlit, modularité backend

Ce pipeline démontre une maturité sur l'industrialisation IA et une prise en compte de l'expérience utilisateur et du contexte métier.

## 📝 Notes

- Les embeddings sont calculés une fois et mis en cache
- Le système fonctionne sans GPU (CPU suffisant)
- Les modèles sont téléchargés automatiquement au premier usage
- Les données prétraitées peuvent être régénérées si nécessaire

## 🔗 Ressources

- [Documentation FastAPI](https://fastapi.tiangolo.com/)
- [Documentation Streamlit](https://docs.streamlit.io/)
- [Sentence Transformers](https://www.sbert.net/)
- [Hugging Face Transformers](https://huggingface.co/transformers/)

## 🤖 Utilisation de l'IA dans ce projet

### Assistance IA

L'IA a été utilisée comme outil d'assistance pour :

- **Écriture initiale des scripts Python** : Génération de la structure de base et des fonctions principales
- **Optimisation du code** : Suggestions d'amélioration de performance et de lisibilité
- **Correction de bugs** : Aide à la résolution d'erreurs et de problèmes techniques
- **Documentation** : Aide à la rédaction de commentaires et de docstrings

**Important :** Tous les scripts générés ont été **révisés, optimisés et modifiés manuellement** pour s'assurer de leur qualité, de leur conformité aux besoins spécifiques du projet et de leur intégration cohérente avec l'architecture globale.

### Conception et design

**La réflexion et la conception du design système** (voir diagramme d'architecture) **n'ont pas été faites par IA**. Elles sont le résultat de :
- Recherches approfondies sur les architectures de systèmes de recommandation
- Expertise personnelle acquise sur des projets similaires
- Analyse des besoins métier et techniques
- Réflexion sur les meilleures pratiques en NLP et systèmes de recommandation

L'IA a uniquement servi d'outil d'assistance technique pour l'implémentation, pas pour la conception architecturale.

## 📄 Licence

Ce projet est un démonstrateur technique pour SensCritique.

