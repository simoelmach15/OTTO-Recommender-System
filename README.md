# OTTO – Multi-Objective Recommender System

Système de recommandation basé sur la session pour la compétition Kaggle
[**OTTO – Multi-Objective Recommender System**](https://www.kaggle.com/competitions/otto-recommender-system) :
à partir des premiers événements d'une session d'achat en ligne, prédire les **clics**, **ajouts au panier**
et **commandes** qui suivent.

| Score Kaggle (late submission) | Public | Private |
|---|---|---|
| **Version finale** (`notebooks/otto-recommender.ipynb`) | **0,56410** | **0,56327** |
| Itération précédente (historique pondéré + une matrice de co-visitation) | 0,55210 | 0,55105 |
| Première version (co-visitation + historique simple) | 0,53255 | 0,53193 |

> La compétition est terminée : les soumissions ont été faites en *late submission*, sans apparaître au classement officiel.

---

## Le problème

- **Entrée** : le début (tronqué) d'une session, sous forme d'événements `(aid, ts, type)`.
- **Sortie** : pour chaque session, **20 articles** pour chacun des 3 types d'action :
  `clicks` (le prochain article cliqué), `carts` (articles ajoutés au panier ensuite), `orders` (articles commandés ensuite).
- **Métrique** : Recall@20 par type, puis moyenne pondérée :

  `score = 0,10 × R_clicks + 0,30 × R_carts + 0,60 × R_orders`

  Les commandes pèsent 60 % du score alors qu'elles ne représentent que 2,35 % des événements.

## Les données

Données d'OTTO (plus grand e-commerce allemand), anonymisées. **Elles ne sont pas incluses dans ce dépôt** :
il faut les télécharger depuis Kaggle après avoir accepté les règles de la compétition.

| | Train | Test |
|---|---|---|
| Sessions | 12 899 779 | 1 671 803 |
| Événements | 216 716 096 | 6 928 123 |
| Articles distincts | 1 855 603 | 783 486 |
| Période | 31 juil. → 28 août 2022 | 28 août → 4 sept. 2022 |
| Longueur médiane d'une session | 6 | 2 |

Le train contient 89,9 % de clics, 7,8 % de paniers et 2,35 % de commandes. Les sessions du test sont **tronquées**
(on n'en voit que le début), et aucun article du test n'est absent du train (pas de *cold start*).

## La méthode

Aucun modèle d'apprentissage n'est nécessaire pour la méthode de base : tout repose sur des **statistiques de co-visitation**
et un **historique de session pondéré**.

**1. Historique de session.** Les utilisateurs reviennent souvent sur des articles déjà vus. Chaque article de la session reçoit un poids
`poids_du_type / (1 + decay × ancienneté)`. Les poids par type (clic / panier / commande) et la vitesse d'oubli sont **réglés séparément
pour chaque cible**.

**2. Trois matrices de co-visitation**, construites en une seule passe sur les données :

| Matrice | Paires | Poids d'une paire |
|---|---|---|
| `time` | tous événements, à moins de 24 h | plus fort si le voisin est récent |
| `type` | tous événements, à moins de 24 h | plus fort si le voisin a été ajouté au panier ou commandé |
| `b2b` | achat → achat, à moins de 14 jours | 1 |

Les paires sont construites par **décalages vectorisés** (chaque événement est apparié à celui qui le suit de `k` positions)
au lieu d'une jointure `session × session`, et les sessions sont traitées par morceaux pour tenir en mémoire.
Pour chaque article, on garde ses `K` meilleurs voisins avec un poids normalisé et **lissé** `p = w / (Σw + λ)`.

**3. Score d'un candidat** :

`score(a) = H × historique(a) + Σ_m coef_m × Σ_x historique(x) × p_m(x → a)`

On garde les 20 meilleurs, complétés si besoin par les articles populaires. Les paramètres (`K`, `λ`, poids par type, `decay`, `H`,
`coef_type`, `coef_b2b`) sont réglés en validation locale, en trois étapes, **séparément pour `clicks`, `carts` et `orders`**.

**4. (Optionnel) Re-classement LightGBM.** Une partie du notebook, désactivée par défaut (`RUN_RANKER = False`), entraîne un
modèle LightGBM par cible pour reclasser 40 candidats par session. Il n'est utilisé que s'il bat le réglage manuel sur des sessions
mises de côté.

## Validation locale

Le score Kaggle n'est connu qu'après soumission, donc la validation imite la compétition :

1. **Découpage temporel** : les sessions qui commencent dans la dernière semaine du train forment un « faux test ». Les matrices
   n'utilisent que les événements *avant* cette semaine : **aucune fuite**.
2. **Troncature aléatoire** de chaque session de validation (graine fixe).
3. **Recall@20** calculé comme dans la compétition.

Cette troncature est une approximation de celle de Kaggle : le score local est **plus élevé** que le score réel. Il sert
uniquement à **comparer des méthodes entre elles**. Les tableaux de résultats locaux (baselines, méthode réglée, paramètres retenus)
sont dans le notebook exécuté.

## Résultats

Progression des scores Kaggle (public / private) :

| Étape | Ce qui change | Public | Private |
|---|---|---|---|
| 1 | Co-visitation + historique simple | 0,53255 | 0,53193 |
| 2 | Historique pondéré par type et récence, réglage de `H` | 0,55210 | 0,55105 |
| 3 | Trois matrices, lissage `λ`, réglage séparé par cible | **0,56410** | **0,56327** |

Le journal des expériences, y compris celles qui n'ont **pas** marché, est dans [`docs/experiments.md`](docs/experiments.md).

Pour situer le niveau : une solution publique de base de la compétition fait environ 0,575, et les meilleures solutions
rapportées approchent 0,60. Ce projet reste donc en dessous, avec une méthode volontairement simple et entièrement expliquée.

## Structure du dépôt

```
otto-recommender-system/
├── README.md
├── OTTO Graphical Abstract.png
├── LICENSE
├── requirements.txt
├── notebooks/
│   └── otto-recommender.ipynb   # notebook complet : données, validation, méthode, soumission
└── docs/
    └── experiments.md           # journal des expériences
```

Le notebook est organisé en 10 parties : configuration, conversion `jsonl → parquet`, exploration, validation locale, baselines,
matrices de co-visitation, scoring et réglage, soumission, re-classement optionnel, résumé.

## Utilisation

### Sur Kaggle (recommandé)

1. Crée un notebook, puis *File → Import Notebook* et choisis `notebooks/otto-recommender.ipynb`.
2. *Add Input* : ajoute les données de la compétition OTTO (après avoir accepté les règles).
3. Exécute les cellules dans l'ordre. Les chemins sont détectés automatiquement, et les fichiers temporaires sont écrits dans
   `/kaggle/temp` pour ne pas polluer l'onglet *Output*.
4. Soumets `submission.csv` (le fichier produit par la méthode de co-visitation).

Le pipeline demande **beaucoup de mémoire vive** (le train fait plus de 200 millions de lignes). Si le noyau est tué, baisse
`ROWS_PER_CHUNK` et `MAX_ACC_ROWS` dans la cellule de configuration.

### En local

```bash
git clone https://github.com/<ton-utilisateur>/otto-recommender-system.git
cd otto-recommender-system
pip install -r requirements.txt
jupyter notebook notebooks/otto-recommender.ipynb
```

Télécharge `train.jsonl`, `test.jsonl` et `sample_submission.csv` depuis Kaggle, puis indique leur dossier avant de lancer :

```bash
export OTTO_SRC=/chemin/vers/les/donnees
export OTTO_WORK=./work
```

## Limites et pistes d'amélioration

- **`COVIS_LAST_N = 10`** : seuls les 10 derniers événements de chaque session alimentent les matrices. L'augmenter donne plus de voisins,
  au prix de plus de temps et de mémoire.
- **Pas de modèle de ranking dans la version de base** : le score d'un candidat reste une somme pondérée réglée par recherche de grille.
- **Embeddings** (Word2Vec sur les sessions) pour trouver des voisins que la co-visitation ne voit pas.
- **Validation** : une troncature plus fidèle à celle de Kaggle rapprocherait le score local du score réel.

## Références

- [Page de la compétition OTTO sur Kaggle](https://www.kaggle.com/competitions/otto-recommender-system)
- [OTTO Recommender Systems Dataset](https://github.com/otto-de/recsys-dataset) (description des données et de la métrique)
- Wilm, Normann, Stepprath, *Pareto Front Approximation for Multi-Objective Session-Based Recommender Systems* (OTTO, 2024), [arXiv:2407.16828](https://arxiv.org/abs/2407.16828)

## Licence

Code sous licence MIT (voir [`LICENSE`](LICENSE)). Les données appartiennent à OTTO et sont soumises aux règles de la compétition.
