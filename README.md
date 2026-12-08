# Pipeline MLOps explicable pour le risque cardiaque

Ce projet pédagogique entraîne un classifieur XGBoost sur les données Cleveland. Chaque prédiction expose la probabilité estimée de maladie présente et ses trois contributions TreeSHAP principales. Le modèle, l'explainer et la référence de dérive sont liés à un même run MLflow.

## Démarrage en trois commandes

Depuis la racine du dépôt, avec Python 3.13 et [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --locked
$env:MLFLOW_ALLOW_MODEL_CODE_EXECUTION = "true"; uv run --locked python train.py
uv run --locked uvicorn app:app
```

Sous Bash, la deuxième commande est `export MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true && uv run --locked python train.py`. L'option autorise le chargement de l'explainer SHAP sérialisé. Réservez-la à un stockage MLflow contrôlé contenant des artefacts de confiance.

Ouvrir [Swagger UI](http://127.0.0.1:8000/docs) et essayer `POST /predict` avec ce corps fictif.

```json
{
  "age": 56, "sex": 1, "cp": 4, "trestbps": 138, "chol": 238,
  "fbs": 0, "restecg": 0, "thalach": 151, "exang": 1,
  "oldpeak": 1.4, "slope": 2, "ca": null, "thal": 7
}
```

`ca` et `thal` acceptent `null`. Les autres champs sont requis. L'API renvoie `probability`, une classe calculée au seuil de `0,5`, `base_value`, `top_factors` et les identifiants du run, du modèle et de l'explainer. Les contributions signées sont exprimées en log-odds. Une contribution positive augmente le score et une contribution négative le diminue. La probabilité se retrouve en appliquant la sigmoïde à la somme de la valeur de base et des **13** contributions. `GET /health` affiche les versions réellement chargées.

## Entraînement, versionnement et CI

1. `train.py` charge les [303 observations Cleveland](data/README.md). Les diagnostics d'origine `1–4` deviennent `1` et `0` reste `0`. La cible décrit la présence d'une maladie dans les données, sans horizon de prédiction. XGBoost gère les valeurs manquantes nativement. Le découpage stratifié et reproductible réserve environ 60 % à l'entraînement, 20 % à la référence hors entraînement et 20 % à la démonstration.
2. MLflow enregistre le classifieur et TreeSHAP comme deux modèles journalisés, le manifeste de leurs identifiants, l'empreinte SHA-256 du fichier, les paramètres, les métriques hors entraînement et le graphique global de la moyenne de `|SHAP|`. Le manifeste référence exactement les deux versions d'un même run. Le format MLflow `pyfunc` conserve l'objet `TreeExplainer` ajusté, car le rechargement via le sérialiseur natif SHAP échoue avec ce `TreeEnsemble`. [Suivi du problème de sérialisation dans SHAP](https://github.com/shap/shap/issues/2122).
3. L'API charge le dernier run terminé au démarrage. Fixer `HEART_RISK_RUN_ID` à un identifiant affiché par `train.py` permet de reproduire une version précise. `MLFLOW_TRACKING_URI` permet de choisir un autre backend de confiance. En local, le suivi utilise `.mlops/tracking.db` et les artefacts sont stockés dans `mlruns/`.
4. GitHub Actions entraîne sur le fichier versionné, recharge les artefacts, puis vérifie les valeurs SHAP, l'additivité, le classement local et global, la réponse HTTP et le rapport de dérive. Exécuter les mêmes tests localement avec `uv run --locked python -m pytest -q`.

Pour parcourir les artefacts du dernier run, lancer `uv run --locked mlflow ui --backend-store-uri sqlite:///.mlops/tracking.db` depuis la racine.

## Détecter la dérive avant les labels

Garder la variable `MLFLOW_ALLOW_MODEL_CODE_EXECUTION` du démarrage pour les commandes de monitoring. Exécuter ces deux rapports sur la même cohorte de démonstration.

```powershell
uv run --locked python -m monitoring.drift_report --demo --output-dir reports/early
uv run --locked python -m monitoring.drift_report --demo --with-demo-labels --output-dir reports/labeled
```

La cohorte de démonstration sélectionne les observations `cp=4` dans la partition réservée, sans modifier les observations ni leurs diagnostics. Le premier rapport calcule les signaux SHAP avant l'arrivée des labels. Le second révèle les diagnostics, calcule les métriques de classification et génère `performance.html` avec Evidently si les deux classes sont présentes. `shap_drift.json` contient les identifiants MLflow, les effectifs, le PSI, la statistique KS et les p-valeurs brutes et corrigées de Holm pour chaque variable.

Avec le jeu fourni et la graine 42, la fenêtre de 26 observations a déclenché une alerte sur `cp` face aux 61 observations de référence. Le PSI vaut `1,279`, la statistique KS `0,595` et la p-valeur ajustée `0,0000173`. Après révélation des labels, l'AUC de la fenêtre était de `0,895` et celle de la référence de `0,933`. Ces estimations sur deux petits échantillons décrivent cette démonstration.

Pour analyser une autre fenêtre, passer `--current chemin.csv --run-id <id>`. Le CSV contient les 13 colonnes de l'API et, si disponibles, les labels binaires dans `target`. Les cellules `target` vides sont ignorées dans le calcul de performance. La référence d'explication est celle enregistrée lors de l'entraînement et la fenêtre est évaluée avec le même couple modèle–explainer.

Le PSI utilise les quantiles de la référence, des bornes pour les valeurs hors plage et un lissage des classes vides. Une alerte demande au moins 20 observations dans chaque fenêtre, un PSI d'au moins `0,25` et une p-valeur KS ajustée inférieure à `0,05`. Ces seuils servent à la démonstration. Le faible effectif et les attributions répétées limitent la précision des tests. La démo montre la disponibilité du signal avant les labels. Il faudrait des fenêtres temporelles indépendantes et des résultats observés pour mesurer sa capacité à anticiper une dégradation clinique.

## Confidentialité, audit et limites cliniques

- Usage pédagogique sur des données publiques historiques. Le score n'a pas été validé cliniquement. Une utilisation clinique exigerait une validation externe, une étude de calibration, une évaluation par sous-groupes et une supervision humaine.
- L'API ne conserve pas les corps des requêtes. Pour des données de santé réelles, définir la finalité et la durée de conservation, limiter l'accès, chiffrer les flux et le stockage, et pseudonymiser les données utilisées pour la surveillance. Tenir les données et rapports sensibles hors de Git.
- Au Maroc, vérifier avec la CNDP et l'organisme responsable le régime applicable avant tout traitement de données de santé, notamment les formalités et les conditions de transfert. [Loi marocaine 09-08](https://bdj.mmsp.gov.ma/Fr/Document/8974-Dahir.aspx).
- Pour un audit en exploitation, conserver dans un journal protégé la date, l'identifiant de requête pseudonyme, les identifiants du modèle et de l'explainer, le seuil et la décision. Les rapports agrégés permettent de relier une investigation à une fenêtre et à une version. Documenter l'analyse humaine des alertes et la décision de maintenir ou de remplacer le modèle.
