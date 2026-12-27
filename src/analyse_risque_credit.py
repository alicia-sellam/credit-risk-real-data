"""
Étude reproductible du risque de défaut sur le jeu UCI Default of Credit Card Clients.
Aucun résultat n'est présumé : les métriques sont calculées à l'exécution.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from ucimlrepo import fetch_ucirepo
except ImportError:  # pas nécessaire si le fichier est déjà dans data/raw/
    fetch_ucirepo = None
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    classification_report, confusion_matrix, RocCurveDisplay,
    PrecisionRecallDisplay
)
from sklearn.calibration import CalibrationDisplay

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
PROC = ROOT / "data" / "processed"
OUT.mkdir(exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

# ucimlrepo renvoie les variables sous les noms X1 ... X23 : on leur redonne leur vrai nom.
NOMS_UCI = (["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
             "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
            + [f"BILL_AMT{i}" for i in range(1, 7)]
            + [f"PAY_AMT{i}" for i in range(1, 7)])
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

FICHIER_LOCAL = ROOT / "data" / "raw" / "default of credit card clients.xls"

def load_data():
    """Charge le fichier UCI s'il est présent dans data/raw/, sinon le télécharge avec ucimlrepo."""
    if FICHIER_LOCAL.exists():
        brut = pd.read_excel(FICHIER_LOCAL, header=1)
        brut = brut.drop(columns=[c for c in brut.columns if str(c).upper() == "ID"])
        y = brut.iloc[:, -1]
        X = brut.iloc[:, :-1]
        X.columns = [f"X{i}" for i in range(1, 24)]
    else:
        ds = fetch_ucirepo(id=350)
        X = ds.data.features.copy()
        y = ds.data.targets.copy()
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    y = pd.to_numeric(y, errors="coerce").astype(int)
    X.columns = [str(c).strip().upper() for c in X.columns]
    if list(X.columns) == [f"X{i}" for i in range(1, 24)]:
        X.columns = NOMS_UCI
    manquantes = set(NOMS_UCI) - set(X.columns)
    if manquantes:
        raise ValueError(f"Colonnes attendues absentes : {sorted(manquantes)}")
    return X, y

def add_features(X):
    """Variables agrégées construites uniquement à partir de données historiques."""
    X = X.copy()
    pay_cols = [c for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] if c in X.columns]
    bill_cols = [c for c in ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"] if c in X.columns]
    paid_cols = [c for c in ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"] if c in X.columns]
    if pay_cols:
        X["NB_MOIS_RETARD"] = (X[pay_cols] > 0).sum(axis=1)
        X["RETARD_MAX"] = X[pay_cols].clip(lower=0).max(axis=1)
        X["RETARD_MOYEN"] = X[pay_cols].clip(lower=0).mean(axis=1)
    if bill_cols and paid_cols:
        X["FACTURES_TOTALES"] = X[bill_cols].sum(axis=1)
        X["PAIEMENTS_TOTAUX"] = X[paid_cols].sum(axis=1)
        X["RATIO_PAIEMENT_FACTURE"] = (
            X["PAIEMENTS_TOTAUX"] / X["FACTURES_TOTALES"].replace(0, np.nan)
        )
    return X.replace([np.inf, -np.inf], np.nan)

def main():
    X_raw, y = load_data()
    print(f"Dimensions : {X_raw.shape[0]} lignes, {X_raw.shape[1]} variables explicatives")
    print(f"Taux de défaut observé : {y.mean():.2%}")
    print(f"Valeurs manquantes dans X : {int(X_raw.isna().sum().sum())}")

    # Variables démographiques exclues du modèle de référence ; utilisées uniquement pour audit descriptif.
    audit_cols = [c for c in ["SEX", "AGE", "EDUCATION", "MARRIAGE"] if c in X_raw.columns]
    X = add_features(X_raw)
    excluded = set(audit_cols + ["ID"])
    model_cols = [c for c in X.columns if c not in excluded]
    X_model = X[model_cols].copy()

    # Les codes PAY sont des catégories ordinales; le reste est traité comme numérique.
    # Attention : seuls les statuts de paiement PAY_0..PAY_6 sont catégoriels ;
    # les montants PAY_AMT1..6 sont numériques.
    categorical = [c for c in model_cols if c in PAY_STATUS]
    numeric = [c for c in model_cols if c not in categorical]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_model, y, X_raw.index, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    # Pas de pondération des classes : elle améliore le rappel mais déforme les probabilités.
    # On garde des PD calibrées et on choisit le seuil de décision à part.
    models = {
        "regression_logistique": LogisticRegression(
            max_iter=2000, solver="lbfgs"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    seuil_bas = float(y_train.mean())
    metrics = []
    predictions = pd.DataFrame({"y_true": y_test.to_numpy()})
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preparation", prep), ("modele", estimator)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.50).astype(int)
        metrics.append({
            "modele": name,
            "roc_auc": roc_auc_score(y_test, proba),
            "average_precision": average_precision_score(y_test, proba),
            "brier_score": brier_score_loss(y_test, proba),
            "precision_seuil_050": classification_report(y_test, pred, output_dict=True, zero_division=0)["1"]["precision"],
            "rappel_seuil_050": classification_report(y_test, pred, output_dict=True, zero_division=0)["1"]["recall"],
            # Second seuil, égal au taux de défaut d'entraînement : plus pertinent quand les défauts sont minoritaires.
            "seuil_taux_defaut": seuil_bas,
            "precision_seuil_bas": classification_report(y_test, (proba >= seuil_bas).astype(int), output_dict=True, zero_division=0)["1"]["precision"],
            "rappel_seuil_bas": classification_report(y_test, (proba >= seuil_bas).astype(int), output_dict=True, zero_division=0)["1"]["recall"],
            "pd_moyenne_test": proba.mean(),
            "taux_defaut_test": y_test.mean(),
        })
        predictions[f"pd_{name}"] = proba
        predictions[f"classe_050_{name}"] = pred
        fitted[name] = pipe
        print(f"\n{name}\n", classification_report(y_test, pred, zero_division=0))

    metrics_df = pd.DataFrame(metrics).sort_values("roc_auc", ascending=False)
    metrics_df.to_csv(OUT / "metriques_modeles.csv", index=False)
    predictions.to_csv(PROC / "predictions_test.csv", index=False)

    # Courbes comparatives.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, pipe in fitted.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, proba, name=name, ax=axes[1])
        CalibrationDisplay.from_predictions(y_test, proba, name=name, n_bins=10, ax=axes[2])
    axes[0].set_title("Courbes ROC")
    axes[1].set_title("Précision-rappel")
    axes[2].set_title("Calibration")
    plt.tight_layout()
    plt.savefig(OUT / "evaluation_modeles.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Matrice de confusion pour le modèle ayant la meilleure ROC-AUC.
    best_name = metrics_df.iloc[0]["modele"]
    best_pipe = fitted[best_name]
    best_proba = best_pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, (best_proba >= 0.50).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Non défaut", "Défaut"], yticklabels=["Non défaut", "Défaut"])
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe observée")
    ax.set_title(f"Matrice de confusion – {best_name} (seuil 0,50)")
    plt.tight_layout()
    plt.savefig(OUT / "matrice_confusion.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Audit descriptif séparé : les variables démographiques ne participent pas au modèle.
    if audit_cols:
        audit = X_raw.loc[idx_test, audit_cols].copy()
        audit["defaut_observe"] = y_test.to_numpy()
        audit["pd_modele"] = best_proba
        audit.to_csv(PROC / "audit_groupes_test.csv", index=False)
        if "SEX" in audit.columns:
            audit.groupby("SEX").agg(
                effectif=("defaut_observe", "size"),
                taux_defaut_observe=("defaut_observe", "mean"),
                pd_moyenne_modele=("pd_modele", "mean")
            ).reset_index().to_csv(OUT / "audit_descriptif_sexe.csv", index=False)

    summary = {
        "n_observations": int(len(X_raw)),
        "n_variables_brutes": int(X_raw.shape[1]),
        "taux_defaut": float(y.mean()),
        "modele_meilleure_auc": str(best_name),
        "note": "Étude historique et pédagogique; le seuil 0,50 n'est pas une règle de décision."
    }
    (OUT / "synthese.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nMétriques comparées :\n", metrics_df.to_string(index=False))
    print(f"\nRésultats enregistrés dans : {OUT}")

if __name__ == "__main__":
    main()
