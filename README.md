# Prédire le défaut de paiement sur données réelles (UCI)

Peut-on repérer à l'avance les clients qui ne paieront pas leur prochaine échéance de carte de crédit, à partir de leur historique de remboursement ? J'ai testé deux modèles sur un vrai jeu de données de 30 000 clients.

## Données

Jeu *Default of Credit Card Clients* (UCI Machine Learning Repository) : 30 000 clients d'une banque taïwanaise, 23 variables (plafond de crédit, statuts de paiement, montants facturés et remboursés d'avril à septembre 2005) et une cible qui indique un défaut le mois suivant.

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licence CC BY 4.0.

Les données ne sont pas copiées ici : le script les télécharge depuis UCI, ou lit le fichier `default of credit card clients.xls` s'il est placé dans `data/raw/`.

## Résultats

Sur l'échantillon test (7 500 clients jamais vus par le modèle) :

| Modèle | ROC-AUC | Average precision | Brier | PD moyenne | Rappel au seuil 22 % | Précision au seuil 22 % |
|---|---|---|---|---|---|---|
| Forêt aléatoire | 0,77 | 0,55 | 0,136 | 22,6 % | 65 % | 44 % |
| Régression logistique | 0,76 | 0,53 | 0,138 | 22,2 % | 61 % | 45 % |

Le taux de défaut réel est de 22,1 %. Les deux modèles sont bien calibrés : la probabilité moyenne qu'ils prédisent colle au taux observé, et la courbe de calibration suit presque la diagonale.

Au seuil de 50 %, les modèles ne repèrent que 36 % des défauts. En abaissant le seuil au taux de défaut (22 %), ils en repèrent environ 2 sur 3, au prix de plus de fausses alertes. C'est là que se joue le vrai arbitrage pour une banque.

La forêt aléatoire fait à peine mieux que la régression logistique, qui reste plus simple à expliquer. Sur l'audit par sexe, la probabilité prédite suit le taux de défaut observé dans les deux groupes (23,2 % contre 23,5 %, et 22,1 % contre 21,2 %).

![Évaluation des modèles](reports/evaluation_modeles.png)

## Démarche

1. Contrôle de la qualité des données et premières statistiques.
2. Création de variables à partir de l'historique : nombre de mois en retard, retard maximum et moyen, part des factures réellement remboursée.
3. Séparation entraînement / test (75 / 25), avec toute la préparation des données faite dans un pipeline pour éviter les fuites d'information.
4. Comparaison d'une régression logistique et d'une forêt aléatoire.
5. Évaluation sur l'échantillon test : ROC-AUC, average precision, score de Brier, calibration et matrice de confusion.

## Choix que j'ai faits

- Je n'utilise pas le sexe, l'âge, le niveau d'études ni la situation familiale pour prédire. Je les garde seulement pour vérifier, après coup, si le modèle se comporte différemment selon les groupes.
- Je ne pondère pas les classes. La pondération aide à repérer plus de défauts, mais elle fausse les probabilités. Or une probabilité de défaut doit rester fiable, puisqu'elle sert ensuite à estimer des pertes.
- Je montre les résultats à deux seuils : 50 %, et un seuil égal au taux de défaut observé. Le choix du seuil dépend du coût d'une erreur pour la banque, ce n'est pas une règle technique.

## Lancer l'analyse

Python 3.10 ou plus récent.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/analyse_risque_credit.py
```

Les résultats (métriques, graphiques, synthèse) sont enregistrés dans `reports/`.

## Fichiers

- `src/analyse_risque_credit.py` : toute l'analyse, de bout en bout
- `analyse_risque_credit.ipynb` : notebook pour explorer les données pas à pas
- `sql/analyses.sql` : requêtes sur les prédictions exportées (taux de défaut par tranche de probabilité)
- `reports/` : résultats produits par le script

## Limites

Les données datent de 2005 et viennent d'un seul pays et d'une seule banque. Elles ne contiennent ni perte en cas de défaut ni exposition prévisionnelle, donc pas de quoi calculer une perte attendue réglementaire. C'est une étude académique, pas un outil pour accorder ou refuser un crédit.

Alicia Sellam, Master 1 Programme Grande École, Excelia (Paris)
