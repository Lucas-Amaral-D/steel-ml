import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import CLASSES, DATASET, FEATURES, KAGGLE, KAGGLE_SHA256, KAGGLE_VERSION, RESULTS, ROOT, SEED, STEEL, TEST_SIZE, UCI


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stamp():
    from datetime import timedelta, timezone
    return datetime.now(timezone(timedelta(hours=-3))).isoformat(timespec="seconds")


def save(name, value):
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            newline="\n", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(serialized)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def parse(raw):
    columns = FEATURES + CLASSES
    for separator in [",", ";", r"\s+"]:
        frame = pd.read_csv(io.BytesIO(raw), sep=separator, header=None, encoding="utf-8-sig")
        if frame.shape[1] != len(columns):
            continue
        first = frame.iloc[0].astype(str).str.strip().tolist()
        if set(first) == set(columns):
            frame = pd.read_csv(io.BytesIO(raw), sep=separator, encoding="utf-8-sig")
            frame.columns = first
            frame = frame[columns]
        else:
            frame.columns = columns
        return frame.apply(pd.to_numeric, errors="raise")
    raise ValueError("Formato não reconhecido: eram esperadas 34 colunas.")


def target(frame):
    indicators = frame[CLASSES]
    if not indicators.isin([0, 1]).all().all():
        raise ValueError("As sete colunas de resposta devem ser binárias.")
    if not indicators.sum(axis=1).eq(1).all():
        raise ValueError("Cada linha deve ter exatamente uma classe ativa.")
    return frame[FEATURES], indicators.idxmax(axis=1).rename("classe")


def acquire(local=None):
    destination = ROOT / "data/raw/original"
    manifest_path = RESULTS / "data_manifest.json"
    if local is None and destination.exists() and manifest_path.exists():
        return destination.read_bytes(), read("data_manifest.json")
    version = KAGGLE_VERSION
    if local is None:
        import kagglehub
        cache = Path(kagglehub.dataset_download(f"{DATASET}/versions/{version}", output_dir=str(ROOT / "data/raw/kaggle")))
        files = sorted(p for p in cache.rglob("*") if p.is_file())
        print("Arquivos encontrados:", [p.relative_to(cache).as_posix() for p in files])
        candidates = []
        for file in files:
            try:
                if parse(file.read_bytes()).shape == (1941, 34):
                    candidates.append(file)
            except (ValueError, OSError):
                continue
        if len(candidates) != 1:
            raise ValueError(f"Esperado um arquivo compatível. Encontrados: {candidates}")
        source = candidates[0]
    else:
        source = Path(local)
    raw = source.read_bytes()
    if digest(raw) != KAGGLE_SHA256:
        raise ValueError("SHA-256 diferente da publicação Kaggle v1 verificada.")
    if manifest_path.exists():
        manifest = read("data_manifest.json")
        if manifest["sha256"] != digest(raw):
            raise ValueError("O arquivo adquirido diverge do SHA-256 registrado.")
    else:
        manifest = dict(dataset=DATASET, url=KAGGLE, origem=UCI, arquivo=source.name,
                        versao=version, adquirido_em=stamp(), sha256=digest(raw),
                        metodo="cópia local explícita" if local else "kagglehub",
                        licenca_origem="CC BY 4.0", fonte_licenca=UCI,
                        campo_licenca_kaggle="Other (specified in description)",
                        metadados_kaggle=f"https://www.kaggle.com/api/v1/datasets/view/{DATASET}",
                        verificacao_uci="Conferência decimal: 1.941 linhas e 34 colunas idênticas na ordem original.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)
    return raw, manifest


def prepare(local=None):
    raw, manifest = acquire(local)
    if digest(raw) != manifest["sha256"]:
        raise ValueError("A cópia local diverge do SHA-256 registrado.")
    frame = parse(raw)
    if frame.shape != (1941, 34):
        raise ValueError(f"Dimensões inesperadas: {frame.shape}")
    X, y = target(frame)
    missing = frame.isna().sum()
    infinite = np.isinf(frame).sum()
    if missing.any() or infinite.any():
        raise ValueError("A base contém ausentes ou infinitos. Revise a origem.")
    if not X[STEEL].isin([0, 1]).all().all() or not X[STEEL].sum(axis=1).eq(1).all():
        raise ValueError("Indicadores do aço inconsistentes.")
    conflicts = frame.assign(classe=y).groupby(FEATURES)["classe"].nunique().gt(1).sum()
    if conflicts:
        raise ValueError(f"Entradas iguais com respostas conflitantes: {conflicts}")
    constants = X.columns[X.nunique().eq(1)].tolist()
    identifiers = X.columns[X.nunique().eq(len(X))].tolist()
    copies = [c for c in X if any(X[c].eq(frame[label]).all() or
                                 X[c].eq(1 - frame[label]).all() for label in CLASSES)]
    if copies:
        raise ValueError(f"Indicadores do alvo reproduzidos em entradas: {copies}")
    manifest.update(dimensoes=list(frame.shape), tipos=frame.dtypes.astype(str).to_dict(),
                    ausentes=int(missing.sum()), infinitos=int(infinite.sum()),
                    constantes=constants, candidatos_identificadores=identifiers,
                    copias_do_alvo=copies, duplicatas=int(frame.duplicated().sum()),
                    entradas_repetidas=int(X.duplicated().sum()), conflitos=int(conflicts))
    retained = X.index[~X.duplicated()].to_numpy()
    dev, test = train_test_split(retained, test_size=TEST_SIZE, random_state=SEED,
                                 stratify=y.loc[retained])
    split = dict(dados=manifest["sha256"], desenvolvimento=sorted(dev.tolist()),
                 teste=sorted(test.tolist()), semente=SEED, proporcao=TEST_SIZE)
    if (RESULTS / "split_manifest.json").exists() and read("split_manifest.json") != split:
        raise ValueError("A divisão existente diverge da divisão calculada.")
    save("data_manifest.json", manifest)
    save("split_manifest.json", split)


def frames():
    raw = (ROOT / "data/raw/original").read_bytes()
    manifest = read("data_manifest.json")
    split = read("split_manifest.json")
    if digest(raw) != manifest["sha256"] or split["dados"] != manifest["sha256"]:
        raise ValueError("Dados, manifesto e divisão incompatíveis.")
    return (*target(parse(raw)), split)


def folds(y, count):
    return list(StratifiedKFold(count, shuffle=True, random_state=SEED).split(
        np.zeros(len(y)), y))
