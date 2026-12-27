-- À exécuter après le script Python, dans une base SQLite.
-- Importer reports/../data/processed/predictions_test.csv dans une table predictions_test.

-- 1) Taux de défaut dans l'échantillon de test
SELECT AVG(y_true * 1.0) AS taux_defaut_test
FROM predictions_test;

-- 2) Déciles de probabilité estimée (exemple avec la régression logistique)
-- La catégorisation peut être effectuée dans Python ou adaptée au SGBD utilisé.
SELECT
  CASE
    WHEN pd_regression_logistique < 0.10 THEN '<10%'
    WHEN pd_regression_logistique < 0.20 THEN '10-20%'
    WHEN pd_regression_logistique < 0.30 THEN '20-30%'
    ELSE '30%+'
  END AS tranche_pd,
  COUNT(*) AS nombre_observations,
  AVG(y_true * 1.0) AS taux_defaut_observe,
  AVG(pd_regression_logistique) AS pd_moyenne
FROM predictions_test
GROUP BY tranche_pd
ORDER BY MIN(pd_regression_logistique);

-- 3) Comparaison des défauts observés et classes prédites au seuil 0,50
SELECT
  classe_050_regression_logistique,
  COUNT(*) AS nombre_observations,
  AVG(y_true * 1.0) AS taux_defaut_observe
FROM predictions_test
GROUP BY classe_050_regression_logistique;
