import platform
import warnings
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import CANDIDATES, CLASSES, FEATURES, INNER, MODEL, OUTER, RESULTS, SEED, STEEL, TOLERANCE
from .data import digest, folds, frames, read, save, stamp

TREE = "Árvore"
FOREST = "Floresta"
TUNED = " ajustada"
SPACES = {
    TREE: dict(max_depth=[None, 6, 10, 16], min_samples_split=[2, 5, 10],
               min_samples_leaf=[1, 2, 4], criterion=["gini", "entropy"],
               class_weight=[None, "balanced"]),
    FOREST: dict(n_estimators=[80, 120, 160], max_depth=[None, 10, 18],
                 min_samples_leaf=[1, 2, 4], max_features=["sqrt", 0.5],
                 class_weight=[None, "balanced"]),
}
RANK = ["Logística", TREE, TREE + TUNED, "SVM RBF", FOREST, FOREST + TUNED]


def pipelines():
    estimators = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logística": LogisticRegression(max_iter=3000, random_state=SEED),
        TREE: DecisionTreeClassifier(random_state=SEED),
        FOREST: RandomForestClassifier(n_estimators=120, n_jobs=1, random_state=SEED),
        "SVM RBF": SVC(kernel="rbf"),
    }
    return {
        name: Pipeline([
            ("preparo", ColumnTransformer([
                ("continuas", StandardScaler(), [c for c in FEATURES if c not in STEEL]),
                ("aco", "passthrough", STEEL),
            ]) if name in {"Logística", "SVM RBF"} else ColumnTransformer([
                ("entradas", "passthrough", FEATURES),
            ])),
            ("modelo", estimator),
        ]) for name, estimator in estimators.items()
    }


def scores(y, pred):
    return dict(f1_macro=f1_score(y, pred, average="macro", zero_division=0),
                acuracia=accuracy_score(y, pred),
                acuracia_balanceada=balanced_accuracy_score(y, pred),
                precisao_macro=precision_score(y, pred, average="macro", zero_division=0),
                recall_macro=recall_score(y, pred, average="macro", zero_division=0),
                f1_ponderado=f1_score(y, pred, average="weighted", zero_division=0))


def fit(name, X, y):
    base = name.removesuffix(TUNED)
    estimator = pipelines()[base]
    details = {}
    start = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        if name.endswith(TUNED):
            search = RandomizedSearchCV(
                estimator, {f"modelo__{k}": v for k, v in SPACES[base].items()},
                n_iter=CANDIDATES, scoring="f1_macro", cv=folds(y, INNER),
                random_state=SEED, n_jobs=1, error_score="raise")
            search.fit(X, y)
            estimator = search.best_estimator_
            details = dict(parametros=search.best_params_, candidatos=[
                dict(parametros=p, media=float(m), desvio=float(s),
                     folds=[float(search.cv_results_[f"split{j}_test_score"][i])
                            for j in range(INNER)])
                for i, (p, m, s) in enumerate(zip(search.cv_results_["params"],
                                                 search.cv_results_["mean_test_score"],
                                                 search.cv_results_["std_test_score"], strict=True))])
        else:
            estimator.fit(X, y)
    return estimator, dict(details, segundos=perf_counter() - start,
                           avisos=sorted({str(w.message) for w in captured}))


def identity():
    split = RESULTS / "split_manifest.json"
    return dict(dados=read("data_manifest.json")["sha256"],
                divisao=digest(split.read_bytes()))


def develop():
    if (RESULTS / "final_predictions.json").exists():
        raise ValueError("A avaliação final está congelada. Use os resultados existentes.")
    X, y, split = frames()
    X, y = X.loc[split["desenvolvimento"]], y.loc[split["desenvolvimento"]]
    outer = folds(y, OUTER)
    records = []
    searches = {}
    save("experiments/protocolo.json", dict(**identity(), espacos=SPACES, externos=OUTER,
         internos=INNER, candidatos=CANDIDATES, semente=SEED, tolerancia=TOLERANCE,
         ordem_desempate=RANK, folds=[dict(treino=X.index[a].tolist(), validacao=X.index[b].tolist())
                                     for a, b in outer], iniciado_em=stamp()))
    for name in ["Dummy", *RANK]:
        print("Desenvolvimento:", name, flush=True)
        searches[name] = []
        for i, (train, valid) in enumerate(outer, 1):
            model, details = fit(name, X.iloc[train], y.iloc[train])
            metrics = scores(y.iloc[valid], model.predict(X.iloc[valid]))
            records.append(dict(modelo=name, fold=i, **metrics, segundos=details["segundos"]))
            searches[name].append(dict(fold=i, **details))
    table = pd.DataFrame(records)
    summary = []
    for name, group in table.groupby("modelo", sort=False):
        values = {f"{metric}_{stat}": float(getattr(group[metric], stat)(**(
            {"ddof": 1} if stat == "std" else {}))) for metric in table.columns[2:]
                  for stat in ("mean", "std")}
        summary.append(dict(modelo=name, **values))
    save("experiments/folds.json", records)
    save("experiments/buscas.json", searches)
    save("experiments/resumo.json", summary)


def freeze():
    if (RESULTS / "final_predictions.json").exists():
        raise ValueError("Seleção congelada pela existência das predições finais.")
    protocol = read("experiments/protocolo.json")
    if any(protocol[k] != v for k, v in identity().items()):
        raise ValueError("Experimentos incompatíveis com a divisão.")
    summary = read("experiments/resumo.json")
    eligible = {row["modelo"]: row["f1_macro_mean"] for row in summary if row["modelo"] in RANK}
    peak = max(eligible.values())
    chosen = next(name for name in RANK if peak - eligible[name] <= TOLERANCE)
    X, y, split = frames()
    dev = split["desenvolvimento"]
    model, details = fit(chosen, X.loc[dev], y.loc[dev])
    if list(model.feature_names_in_) != FEATURES or set(model.classes_) != set(CLASSES):
        raise ValueError("Esquema ou classes do modelo incompatíveis.")
    check = y.loc[dev].groupby(y.loc[dev]).head(3).index
    scores(y.loc[check], model.predict(X.loc[check]))
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL)
    save("selected_model.json", dict(**identity(), modelo=chosen, treino=details,
         sha256_modelo=digest(MODEL.read_bytes()), colunas=FEATURES, classes=CLASSES,
         selecionado_em=stamp(), metricas=eligible, tolerancia=TOLERANCE, ordem=RANK,
         externos=OUTER, internos=INNER, semente=SEED,
         sha256_protocolo=digest((RESULTS / "experiments/protocolo.json").read_bytes()),
         sha256_resumo=digest((RESULTS / "experiments/resumo.json").read_bytes()),
         pipeline=repr(model), parametros=model["modelo"].get_params(),
         versoes=dict(python=platform.python_version(), **{
             package: version(package) for package in
             ["pandas", "numpy", "scikit-learn", "scipy", "matplotlib", "seaborn", "kagglehub",
              "joblib", "nbformat", "nbclient", "ipykernel", "pytest"]})))


def cached_predictions(expected):
    if not (RESULTS / "final_predictions.json").exists():
        return None
    artifact = read("final_predictions.json")
    if artifact["identidade"] != expected:
        raise ValueError("Predições finais incompatíveis com modelo, dados ou divisão.")
    return artifact


def evaluate():
    selected = read("selected_model.json")
    expected = dict(**identity(), modelo=selected["sha256_modelo"])
    if any(selected[k] != expected[k] for k in identity()):
        raise ValueError("Seleção incompatível com os dados ou a divisão.")
    if MODEL.exists() and digest(MODEL.read_bytes()) != expected["modelo"]:
        raise ValueError("O arquivo do modelo diverge da seleção congelada.")
    artifact = cached_predictions(expected)
    if artifact is None:
        X, y, split = frames()
        indices = split["teste"]
        model = joblib.load(MODEL)
        lock = RESULTS / ".avaliacao-em-curso"
        try:
            with lock.open("x", encoding="utf-8") as marker:
                marker.write(stamp())
        except FileExistsError as error:
            raise ValueError("Avaliação em andamento ou interrompida. Verifique o marcador e os artefatos antes de prosseguir.") from error
        artifact = cached_predictions(expected)
        if artifact is None:
            pred = model.predict(X.loc[indices])
            artifact = dict(identidade=expected, avaliado_em=stamp(), indices=indices,
                            verdade=y.loc[indices].tolist(), predito=pred.tolist())
            save("final_predictions.json", artifact)
        lock.unlink()
    indices = read("split_manifest.json")["teste"]
    if artifact["indices"] != indices or any(
        len(artifact[key]) != len(indices) or not set(artifact[key]).issubset(CLASSES)
        for key in ["verdade", "predito"]
    ):
        raise ValueError("Conteúdo inválido no arquivo de predições congeladas.")
    y, pred = artifact["verdade"], artifact["predito"]
    save("metrics/final.json", dict(globais=scores(y, pred),
         classes=classification_report(y, pred, labels=CLASSES, output_dict=True, zero_division=0),
         absoluta=confusion_matrix(y, pred, labels=CLASSES).tolist(),
         normalizada=confusion_matrix(y, pred, labels=CLASSES, normalize="true").tolist()))
