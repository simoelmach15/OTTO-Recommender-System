# Journal des expériences

Les expériences ont été menées avec une validation locale qui imite la compétition (dernière semaine du train, sessions tronquées
aléatoirement). Les scores locaux ne se comparent pas au classement Kaggle, seulement entre eux.

## Itération 1 : première version

### Baselines (300 000 sessions de validation)

| Méthode | Clicks | Carts | Orders | Score |
|---|---|---|---|---|
| Articles les plus populaires | 0,0081 | 0,0104 | 0,0063 | 0,0077 |
| 20 derniers articles de la session | 0,3281 | 0,4334 | 0,6488 | 0,5521 |

Recommander la même chose à tout le monde ne sert à rien. En revanche, l'historique de la session est un signal très fort,
surtout pour les commandes : les utilisateurs reviennent sur des articles déjà vus.

### Co-visitation + historique simple (bonus `H`)

| H | Clicks | Carts | Orders | Score |
|---|---|---|---|---|
| 0,05 | 0,4786 | 0,4909 | 0,5493 | 0,5247 |
| 0,2 | 0,5080 | 0,5179 | 0,6522 | 0,5975 |
| 1 | 0,5098 | 0,5235 | 0,6882 | **0,6210** |
| 5 | 0,5098 | 0,5235 | 0,6882 | 0,6210 |

À partir de `H = 1`, les articles déjà vus passent systématiquement devant. La co-visitation améliore surtout les clics (0,33 → 0,51).

**Kaggle : 0,53255 public, 0,53193 private.**

## Itération 2 : historique pondéré par type et récence

Changements : poids 1 / 6 / 3 (clic / panier / commande) dans l'historique, matrice dont les paires récentes comptent davantage.
Une matrice « achats » (paniers et commandes uniquement, 14 jours) a aussi été testée.

| Configuration | Clicks | Carts | Orders |
|---|---|---|---|
| Référence (itération 1) | 0,5098 | 0,5235 | 0,6882 |
| H = 1, sans matrice achats | 0,5085 | **0,5391** | **0,7066** |
| H = 1, matrice achats x1 | – | 0,5318 | 0,7008 |
| H = 1, matrice achats x3 | – | 0,5203 | 0,6746 |
| H = 3, matrice achats x3 | – | 0,5279 | 0,7004 |

**Résultat négatif :** cette matrice « achats », ajoutée avec un poids fixe, **dégrade** le score, et d'autant plus que son poids augmente.
Pour les clics, la pondération par la date est neutre.

Réglage fin de `H` pour carts et orders :

| H | Carts | Orders | 0,3·carts + 0,6·orders |
|---|---|---|---|
| 0,5 | 0,5367 | 0,7015 | 0,5819 |
| 1 | 0,5391 | 0,7066 | 0,5857 |
| **2** | **0,5398** | **0,7084** | **0,5870** |

**Kaggle : 0,55210 public, 0,55105 private** (+0,0196 public par rapport à l'itération 1). Le gain local (+0,016) a bien suivi
le gain Kaggle.

## Itération 3 : trois matrices et réglage par cible (version finale)

Changements :

- trois matrices de co-visitation (`time`, `type`, `b2b`) construites par décalages vectorisés ;
- lissage `λ` et nombre de voisins `K` réglés par grille ;
- poids par type d'événement, vitesse d'oubli, `H` et coefficients des matrices **réglés séparément** pour `clicks`, `carts` et `orders` ;
- la matrice `b2b` n'est plus ajoutée avec un poids imposé : son coefficient est **cherché** (et peut valoir 0).

**Kaggle : 0,56410 public, 0,56327 private** (+0,0120 public et +0,0122 private par rapport à l'itération 2).

## Pistes non testées

Embeddings Word2Vec, augmentation de `COVIS_LAST_N`, et validation plus fidèle à la troncature de Kaggle.
La partie de re-classement LightGBM est fournie dans le notebook (désactivée par défaut).
