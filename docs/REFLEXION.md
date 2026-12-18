# Réflexion sur les essais

Projet : prédiction de l'annulation des réservations d'hôtel
Binôme : Dorra Mani et Rania Dabbek

## 1. Le problème

Un hôtel perd de l'argent quand une réservation est annulée au dernier moment : la chambre reste vide.
Notre modèle prédit, au moment de la réservation, si elle risque d'être annulée (`is_canceled` = 1) ou non (0).
L'hôtel peut alors relancer le client, demander un acompte ou pratiquer la surréservation.

## 2. Les données

- Source : Hotel Booking Demand (Kaggle), réservations de deux hôtels au Portugal entre 2015 et 2017.
- Nettoyage :
  - suppression des lignes en double ;
  - valeurs manquantes de `children` remplacées par 0 ;
  - suppression des prix négatifs ou aberrants (`adr`) et des réservations sans adulte.
- Colonnes retirées volontairement : `reservation_status` et `reservation_status_date`.
  Elles indiquent déjà si la réservation a été annulée : les garder reviendrait à donner la réponse au modèle (fuite de données).
- Variables utilisées : 8 numériques (délai avant l'arrivée, nombre de nuits, adultes, enfants, annulations passées, prix moyen, demandes spéciales) et 4 catégorielles (hôtel, segment de marché, type d'acompte, type de client).
- Découpage : 80 % entraînement, 20 % test, stratifié sur la cible.

## 3. Le choix des métriques

Les classes sont déséquilibrées : la majorité des réservations ne sont pas annulées.
Un modèle qui répond souvent « pas annulée » obtient donc une bonne accuracy sans être utile.

Nous avons retenu :
- **Recall** : la part des annulations que le modèle détecte. C'est la priorité, car rater une annulation coûte une chambre vide.
- **F1** : l'équilibre entre recall et précision, pour ne pas multiplier les fausses alertes.
- **ROC-AUC** : la capacité du modèle à classer les réservations du plus risqué au moins risqué.

## 4. Les essais (suivis avec MLflow)

| Modèle | F1 | Recall | ROC-AUC | Accuracy |
|---|---|---|---|---|
| Régression logistique | 0,557 | 0,711 | 0,762 | 0,689 |
| **Random Forest** | **0,603** | **0,719** | **0,816** | À compléter depuis MLflow |
| Gradient Boosting | 0,549 | 0,458 | 0,802 | 0,794 |

## 5. Le modèle retenu : Random Forest

- Il obtient le meilleur F1, le meilleur recall et la meilleure ROC-AUC.
- Le Gradient Boosting a la meilleure accuracy, mais il ne détecte que 46 % des annulations : c'est l'exemple qui montre pourquoi l'accuracy seule est trompeuse ici.
- La régression logistique a un bon recall, mais un F1 et une AUC plus faibles : elle donne plus de fausses alertes.

Le Random Forest est enregistré dans le Model Registry de MLflow avec l'alias `champion`, puis exporté pour l'API.

## 6. Limites et améliorations possibles

- Ajouter d'autres variables (pays, mois d'arrivée, changements de réservation).
- Régler les hyperparamètres du Random Forest (nombre d'arbres, profondeur).
- Ajuster le seuil de décision (0,5 par défaut) selon le coût d'une fausse alerte pour l'hôtel.