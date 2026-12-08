<h1 align="center">Cleveland Heart Risk · MLOps explicable</h1>

<p align="center"><strong>Estimer la présence d'une maladie cardiaque, expliquer chaque prédiction et surveiller ce qui la fait changer.</strong></p>

<p align="center">
  <a href="https://docs.python.org/3.13/"><img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&amp;logoColor=white" alt="Python 3.13"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&amp;logoColor=white" alt="API FastAPI"></a>
  <a href="https://doi.org/10.24432/C52P4X"><img src="https://img.shields.io/badge/Données-UCI%20Cleveland-4051B5" alt="Jeu de données UCI Cleveland"></a>
</p>

<p align="center">
  <a href="#démarrage-rapide">Démarrage rapide</a> ·
  <a href="#essayer-lapi">Essayer l’API</a> ·
  <a href="#démonstration-de-dérive">Démo de dérive</a> ·
  <a href="#vérification-de-bout-en-bout">Vérification</a> ·
  <a href="Rapport/rapport.pdf">Rapport PDF</a>
</p>

## Le projet

**Peut-on repérer un changement dans les explications du modèle avant de disposer des diagnostics de suivi ?**

Ce mini-projet utilise les 303 observations historiques du jeu Cleveland pour suivre cette question de l’entraînement jusqu’au monitoring. XGBoost estime la probabilité de la classe « maladie présente ». Pour chaque prédiction, TreeSHAP indique quelles caractéristiques poussent le score vers le haut ou vers le bas. MLflow relie le modèle, l’explainer et la référence de dérive au même run.

> **Résultat de la démo.** Sur 26 observations de suivi, une alerte a été déclenchée sur les contributions de `cp` (type de douleur thoracique), alors qu’aucun diagnostic de cette fenêtre n’avait encore été fourni au monitoring.

## Démarrage rapide

Avec [uv](https://docs.astral.sh/uv/getting-started/installation/) et Python 3.13, exécuter ces trois commandes depuis la racine du dépôt.

**Windows · PowerShell**

```powershell
uv sync --locked
$env:MLFLOW_ALLOW_MODEL_CODE_EXECUTION = "true"; uv run --locked python train.py
uv run --locked uvicorn app:app
```

<details>
<summary>macOS et Linux · Bash</summary>

```bash
uv sync --locked
export MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true && uv run --locked python train.py
uv run --locked uvicorn app:app
```

</details>

La variable autorise MLflow à charger l’explainer sérialisé. L’activer dans les terminaux qui servent l’API ou exécutent le monitoring, avec les artefacts d’un stockage de confiance.

## Essayer l’API

Ouvrir [Swagger UI](http://127.0.0.1:8000/docs), choisir `POST /predict` et coller cet exemple fictif.

```json
{
  "age": 56, "sex": 1, "cp": 4, "trestbps": 138, "chol": 238,
  "fbs": 0, "restecg": 0, "thalach": 151, "exang": 1,
  "oldpeak": 1.4, "slope": 2, "ca": null, "thal": 7
}
```

`ca` et `thal` acceptent `null`. Les 13 champs font partie de la requête. Avec l’entraînement par défaut, la réponse abrégée ci-dessous est arrondie à quatre décimales.

```json
{
  "probability": 0.9506,
  "prediction": 1,
  "decision_threshold": 0.5,
  "shap_output": "log_odds",
  "top_factors": [
    {"feature": "cp", "shap_value": 1.1986},
    {"feature": "ca", "shap_value": 0.8714},
    {"feature": "thal", "shap_value": 0.7019}
  ]
}
```

Les facteurs sont classés par valeur absolue de leur contribution. Le signe donne le sens de l’effet sur le score du modèle, exprimé en log-odds. Pour reconstruire la probabilité, appliquer la sigmoïde à `base_value` plus la somme des **13** contributions. La réponse complète inclut aussi `run_id`, `model_id` et `explainer_id`. [`GET /health`](http://127.0.0.1:8000/health) affiche ces trois identifiants.

## Architecture

```mermaid
flowchart LR
    Data["UCI Cleveland"] --> Train["Entraînement XGBoost<br/>et calcul TreeSHAP"]
    Train --> Run["Run MLflow<br/>Modèle, explainer et référence"]
    Run --> API["FastAPI<br/>Probabilité et 3 facteurs SHAP"]
    Run --> Monitor["Monitoring par fenêtre"]
    Window["Observations de suivi"] --> Monitor
    Monitor --> Drift["PSI et KS<br/>Dérive des contributions"]
    Monitor --> Performance["Evidently<br/>Performance avec diagnostics"]
```

| Étape | Rôle | Code |
| --- | --- | --- |
| Entraîner | Découpage stratifié à graine fixe. Environ 60 % pour l’entraînement, 20 % pour la référence et 20 % pour la démo. Les diagnostics Cleveland 1 à 4 deviennent la classe positive. | [`train.py`](train.py) |
| Versionner | Le manifeste MLflow associe le classifieur et l’explainer ajusté à la référence SHAP. Le run contient aussi l’empreinte du dataset, les métriques et un graphique d’importance globale. | [`tracking.py`](src/heart_risk/tracking.py) |
| Servir | FastAPI charge le dernier run terminé et marqué prêt. Le même couple modèle–explainer traite chaque requête. | [`app.py`](app.py) |
| Surveiller | Le monitoring compare les contributions de chaque variable à la référence du run. Evidently produit un rapport de classification quand les deux classes sont représentées dans les labels disponibles. | [`drift_report.py`](monitoring/drift_report.py) |

<details>
<summary>Parcourir ou reproduire un run MLflow</summary>

Le backend local utilise `.mlops/tracking.db` et les artefacts se trouvent dans `mlruns/`. La commande suivante ouvre l’interface MLflow.

```bash
uv run --locked mlflow ui --backend-store-uri sqlite:///.mlops/tracking.db
```

Définir `HEART_RISK_RUN_ID` sur l’identifiant affiché par `train.py` pour épingler une version. `MLFLOW_TRACKING_URI` permet de sélectionner un autre backend de confiance. L’explainer ajusté est enregistré avec MLflow `pyfunc`, car le sérialiseur natif de SHAP échoue au rechargement pour ce type de modèle. [Suivi de la sérialisation TreeExplainer](https://github.com/shap/shap/issues/2122).

</details>

## Démonstration de dérive

La démo sélectionne les observations `cp=4` dans la partition dédiée. Elle conserve les valeurs et les diagnostics d’origine. Lancer les deux commandes sur le même run pour comparer le suivi avant et après révélation des labels.

```bash
uv run --locked python -m monitoring.drift_report --demo --output-dir reports/early
uv run --locked python -m monitoring.drift_report --demo --with-demo-labels --output-dir reports/labeled
```

| Observation | Résultat pour le jeu fourni, graine 42 |
| --- | --- |
| Fenêtres comparées | 61 observations de référence et 26 observations de suivi |
| Avant les labels | Alerte sur `cp` · PSI **1,279** · KS **0,595** · p ajustée **0,0000173** |
| Après les labels | AUC ROC de **0,895** sur la fenêtre de suivi et de **0,933** sur la référence |

`shap_drift.json` contient les statistiques et les versions MLflow. Le deuxième rapport ajoute `performance.html`, le tableau de bord généré par Evidently. Pour analyser un autre lot, utiliser `--current chemin.csv --run-id <id>`. Le CSV contient les 13 colonnes de l’API et peut inclure `target` codé en 0 ou 1. Les cellules `target` vides sont exclues du calcul de performance.

Le PSI (indice de stabilité de population) et le test de Kolmogorov–Smirnov (KS) mesurent les changements de distribution des contributions SHAP. La démo déclenche une alerte à partir de 20 observations par fenêtre, avec un PSI ≥ 0,25 et une p-valeur KS corrigée par Holm < 0,05. Ces résultats sur un petit échantillon montrent qu’un signal de dérive est disponible avant les labels. Mesurer son pouvoir d’anticipation en pratique demanderait des cohortes indépendantes suivies dans le temps.

## Vérification de bout en bout

```bash
uv run --locked python -m pytest -q
```

Les sept tests entraînent un modèle dans un backend MLflow isolé et vérifient le rechargement de l’explainer, l’additivité et les classements SHAP, les réponses HTTP ainsi que les rapports de dérive et de performance. Un essai local séparé a aussi lancé Uvicorn et testé `/health` et `/predict` sur une vraie connexion HTTP. [Exécutions GitHub Actions](https://github.com/4ymaneBH/MLOps-pr-diction-du-risque-cardiaque/actions/workflows/ci.yml).

## Données, confidentialité et limites

- **Données.** La cible correspond au diagnostic observé au moment de la collecte des données historiques. [Provenance et licence CC BY 4.0 du jeu Cleveland](data/README.md).
- **Usage.** Projet pédagogique. Un usage clinique exigerait une validation externe, une évaluation de la calibration et des sous-groupes, ainsi qu’une supervision humaine.
- **Confidentialité.** Les corps des requêtes restent en mémoire pendant leur traitement. Sur des données de santé réelles, définir la finalité et la rétention, restreindre l’accès, chiffrer les données et tenir les artefacts sensibles hors de Git. Vérifier les formalités applicables avec l’organisme responsable et la CNDP. [Loi marocaine 09-08](https://bdj.mmsp.gov.ma/Fr/Document/8974-Dahir.aspx).
- **Audit.** En exploitation, conserver dans un journal protégé la date, un identifiant de requête pseudonyme, les versions MLflow, le seuil et la décision. Documenter l’examen des alertes et les décisions de maintien ou de remplacement du modèle.
