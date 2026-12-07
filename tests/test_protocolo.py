import numpy as np
import pandas as pd
import pytest

from src import experiment
from src.config import CLASSES, FEATURES
from src.data import parse, save, target


@pytest.fixture
def frame():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((70, len(FEATURES))), columns=FEATURES)
    return X.join(pd.DataFrame(np.tile(np.eye(7, dtype=int), (10, 1)), columns=CLASSES))


def test_leitura_e_alvo(frame):
    for header, sep in [(True, ","), (False, "\t")]:
        loaded = parse(frame.to_csv(index=False, sep=sep, header=header).encode())
        X, y = target(loaded)
        assert list(X) == FEATURES
        assert len(X) == 70
        assert y.iloc[:7].tolist() == CLASSES


@pytest.mark.parametrize("values", [[0] * 7, [1] * 7, [2, 0, 0, 0, 0, 0, 0]])
def test_alvo_invalido(frame, values):
    frame.loc[0, CLASSES] = values
    with pytest.raises(ValueError):
        target(frame)


def test_pipelines(frame):
    X, y = target(frame)
    for pipeline in experiment.pipelines().values():
        pipeline.fit(X, y)
        assert list(pipeline.feature_names_in_) == FEATURES
        assert set(pipeline.predict(X.iloc[:7])).issubset(CLASSES)


def test_cache_incompativel(tmp_path, monkeypatch):
    from src import data
    monkeypatch.setattr(data, "RESULTS", tmp_path)
    monkeypatch.setattr(experiment, "RESULTS", tmp_path)
    assert experiment.cached_predictions({"modelo": "A"}) is None
    save("final_predictions.json", {"identidade": {"modelo": "A"}})
    assert experiment.cached_predictions({"modelo": "A"})
    with pytest.raises(ValueError, match="incompatíveis"):
        experiment.cached_predictions({"modelo": "B"})


def test_divisoes_reais():
    from src.config import RESULTS, ROOT
    from src.data import folds, frames, read
    if not (ROOT / "data/raw/original").exists():
        pytest.skip("Execute a aquisição para verificar a divisão real.")
    X, y, split = frames()
    dev, test = split["desenvolvimento"], split["teste"]
    assert not set(dev) & set(test)
    assert len(dev) + len(test) == len(X.drop_duplicates())
    assert not pd.concat([X.loc[dev], X.loc[test]]).duplicated().any()
    for a, b in folds(y.loc[dev], 5):
        assert not set(a) & set(b)
        assert set(y.loc[dev].iloc[b]) == set(CLASSES)
    if (RESULTS / "experiments/protocolo.json").exists():
        protocol = read("experiments/protocolo.json")
        expected = [dict(treino=y.loc[dev].index[a].tolist(),
                         validacao=y.loc[dev].index[b].tolist())
                    for a, b in folds(y.loc[dev], 5)]
        assert protocol["folds"] == expected
    if (RESULTS / "experiments/buscas.json").exists():
        results = read("experiments/buscas.json")
        assert set(results) == {"Dummy", *experiment.RANK}
        for name in ["Árvore ajustada", "Floresta ajustada"]:
            assert [len(x["candidatos"]) for x in results[name]] == [12] * 5
