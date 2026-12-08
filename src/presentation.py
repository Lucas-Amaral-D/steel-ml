import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CLASSES, FEATURES, RESULTS, ROOT, STEEL
from .data import frames, read, save

REP = {"Pixels_Areas": "Área em pixels", "Sum_of_Luminosity": "Soma da luminosidade",
       "LogOfAreas": "Log da área", "Steel_Plate_Thickness": "Espessura da chapa"}
FIGURES = RESULTS / "figures"


def figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def explore():
    X, y, split = frames()
    dev = split["desenvolvimento"]
    X, y = X.loc[dev], y.loc[dev]
    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    X.describe().T.to_csv(tables / "descritivas.csv")
    counts = y.value_counts().reindex(CLASSES)
    pd.DataFrame({"n": counts, "proporção": counts / len(y)}).to_csv(tables / "classes.csv")
    IQR = X.quantile(.75) - X.quantile(.25)
    extreme = ((X.lt(X.quantile(.25) - 1.5 * IQR)) |
               (X.gt(X.quantile(.75) + 1.5 * IQR))).sum()
    pd.DataFrame({"limite_inferior": X.quantile(.25) - 1.5 * IQR,
                  "limite_superior": X.quantile(.75) + 1.5 * IQR,
                  "extremos": extreme}).to_csv(tables / "extremos.csv")
    corr = X.corr(method="spearman")
    corr.to_csv(tables / "spearman.csv")
    upper = corr.abs().where(np.triu(np.ones(corr.shape, dtype=bool), 1))
    strongest = upper.stack().sort_values(ascending=False).head(8)
    steel = pd.crosstab(y, X[STEEL[0]].map({1: "A300", 0: "A400"})).reindex(CLASSES)
    steel.to_csv(tables / "aco.csv")
    medians = X[list(REP)].groupby(y).median().reindex(CLASSES)
    medians.to_csv(tables / "medianas_por_classe.csv")
    save("exploracao.json", dict(classes={c: int(counts[c]) for c in CLASSES},
         extremos={c: int(extreme[c]) for c in REP},
         escalas={c: [float(X[c].min()), float(X[c].max())] for c in REP},
         correlacoes=[dict(a=a, b=b, rho=float(corr.loc[a, b])) for a, b in strongest.index],
         aco={k: int(v) for k, v in steel.sum().items()},
         medianas={c: {k: float(v) for k, v in medians[c].items()} for c in REP}))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.sort_values().plot.barh(ax=ax, color="#146c76")
    ax.set(title="Distribuição das classes no desenvolvimento", xlabel="Registros")
    figure(fig, "classes")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for (col, title), ax in zip(REP.items(), axes.flat, strict=True):
        ax.hist(X[col], bins=30, color="#146c76")
        ax.set(xlabel=title, ylabel="Registros")
    fig.suptitle("Distribuição de medidas selecionadas")
    figure(fig, "histogramas")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=X.assign(Classe=y), x="LogOfAreas", y="Classe",
                order=CLASSES, ax=ax, color="#69aeb0")
    ax.set(title="Log da área por classe", xlabel="Log da área")
    figure(fig, "area_classes")
    columns = ["Pixels_Areas", "LogOfAreas", "Sum_of_Luminosity", "Y_Perimeter",
               "Steel_Plate_Thickness", *STEEL]
    labels = ["Área", "Log da área", "Soma da luz", "Perímetro Y", "Espessura", "A300", "A400"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr.loc[columns, columns], vmin=-1, vmax=1, cmap="vlag", annot=True,
                fmt=".2f", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Correlação de Spearman no desenvolvimento")
    figure(fig, "correlacoes")
    fig, ax = plt.subplots(figsize=(9, 5))
    steel.div(steel.sum(axis=1), axis=0).plot.barh(stacked=True, ax=ax,
                                                color=["#146c76", "#d98952"])
    ax.set(title="Tipo de aço por classe", xlabel="Proporção", ylabel="Classe")
    figure(fig, "aco")


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def comparison(rows):
    return table(["Modelo", "F1 macro (média ± DP)", "Acurácia", "Acurácia balanceada",
                  "Precisão macro", "Recall macro", "F1 ponderado", "Tempo/fold (s)"],
                 [[r["modelo"], f'{r["f1_macro_mean"]:.4f} ± {r["f1_macro_std"]:.4f}',
                   *[f'{r[k+"_mean"]:.4f}' for k in ["acuracia", "acuracia_balanceada",
                     "precisao_macro", "recall_macro", "f1_ponderado", "segundos"]]]
                  for r in rows])


def eda_text():
    e = read("exploracao.json")
    c = e["classes"]
    major, minor = max(c, key=c.get), min(c, key=c.get)
    rho = next(row for row in e["correlacoes"] if row["a"] not in STEEL)
    steel = pd.read_csv(RESULTS / "tables/aco.csv", index_col=0)
    exclusive = [f"{c} ({t})" for c in CLASSES for t in steel.columns
                 if steel.loc[c, t] == steel.loc[c].sum()]
    med = e["medianas"]["LogOfAreas"]
    low, high = min(med, key=med.get), max(med, key=med.get)
    return f"""- **Classes.** {major} tem {c[major]} registros e {minor} tem {c[minor]} (razão {c[major]/c[minor]:.1f}:1). Essa diferença sustenta F1 macro e a comparação de pesos balanceados. A frequência da amostra pode diferir da frequência na produção.
- **Histogramas.** A área vai de {e['escalas']['Pixels_Areas'][0]:g} a {e['escalas']['Pixels_Areas'][1]:g} pixels e o log da área vai de {e['escalas']['LogOfAreas'][0]:g} a {e['escalas']['LogOfAreas'][1]:g}. A área bruta tem {e['extremos']['Pixels_Areas']} registros além de 1,5 IQR, contra {e['extremos']['LogOfAreas']} para seu log. A diferença de amplitude motiva padronizar os modelos sensíveis à escala. A cauda pode conter defeitos legítimos.
- **Boxplot.** As medianas do log da área variam entre {med[low]:.3f} ({low}) e {med[high]:.3f} ({high}). Há {e['extremos']['LogOfAreas']} observações além dos limites de 1,5 IQR na distribuição global do log da área. Mantivemos esses registros e usamos a relação como hipótese preditiva, pois há sobreposição entre classes.
- **Correlações.** Entre as medidas contínuas, o maior valor absoluto foi entre {rho['a']} e {rho['b']} (ρ ≈ {rho['rho']:.3f}). Os indicadores A300 e A400 têm ρ = −1. Medidas relacionadas podem repetir informação. Mantivemos as entradas originais para comparar as famílias sob o mesmo esquema. Correlação monotônica não demonstra equivalência física.
- **Aço.** Há {e['aco']['A300']} registros A300 e {e['aco']['A400']} A400. Os indicadores são binários e complementares. Mantivemos ambos como registrados, sem escala, para preservar o esquema. As classes com um único tipo de aço observado no desenvolvimento foram {', '.join(exclusive)}. O padrão pode refletir seleção amostral e merece cautela em aplicações com outra composição de materiais."""


def report():
    data = read("data_manifest.json")
    split = read("split_manifest.json")
    summary = read("experiments/resumo.json")
    chosen = read("selected_model.json")
    final = read("metrics/final.json")
    preds = read("final_predictions.json")
    selected = chosen["modelo"]
    by_name = {row["modelo"]: row for row in summary}
    f = final["globais"]
    m = np.array(final["absoluta"])
    errors = sorted(((int(m[i, j]), a, b) for i, a in enumerate(CLASSES)
                     for j, b in enumerate(CLASSES) if i != j and m[i, j]), reverse=True)
    errors_text = ", ".join(f"{a} → {b} ({n})" for n, a, b in errors[:4])
    per = final["classes"]
    best = max(CLASSES, key=lambda c: per[c]["f1-score"])
    worst = min(CLASSES, key=lambda c: per[c]["f1-score"])
    classes = table(["Classe", "Precisão", "Recall", "F1", "Suporte"],
                    [[c, *[f"{per[c][k]:.4f}" for k in ["precision", "recall", "f1-score"]],
                      int(per[c]["support"])] for c in CLASSES])
    metrics = table(["Métrica", "Teste"], [[k.replace("_", " "), f"{v:.4f}"] for k, v in f.items()])
    for key, title, fmt in [("absoluta", "Contagens", "d"), ("normalizada", "Proporções por classe real", ".2f")]:
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(np.array(final[key]), annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
        ax.set(title=f"Matriz de confusão — {title}", xlabel="Classe predita", ylabel="Classe real")
        figure(fig, f"confusao_{key}")
    delta = {name: by_name[name+" ajustada"]["f1_macro_mean"] - by_name[name]["f1_macro_mean"]
             for name in ["Árvore", "Floresta"]}
    searches = read("experiments/buscas.json")
    search_times = {name: sum(fold["segundos"] for fold in folds)
                    for name, folds in searches.items() if name.endswith("ajustada")}
    balanced = {name: sum(fold["parametros"]["modelo__class_weight"] == "balanced"
                          for fold in searches[name]) for name in search_times}
    warnings = sorted({w for records in searches.values()
                       for fold in records for w in fold["avisos"]} | set(chosen["treino"]["avisos"]))
    intro = "# Classificação de defeitos em chapas de aço"
    question = "É possível classificar o tipo de defeito de uma chapa de aço a partir de suas características geométricas, de luminosidade e do material?"
    sources = """- [Faulty Steel Plates — Kaggle](https://www.kaggle.com/datasets/uciml/faulty-steel-plates)
- Buscema, M., Terzi, S. e Tastle, W. (2010). [Steel Plates Faults — UCI, DOI 10.24432/C5J88N](https://doi.org/10.24432/C5J88N). A [ficha UCI](https://archive.ics.uci.edu/dataset/198/steel+plates+faults) declara licença CC BY 4.0 para a fonte original."""
    docs = f"""{intro}

## 1. Introdução

Quando uma chapa já foi registrada como defeituosa, ainda falta identificar qual defeito apareceu. Neste trabalho, usamos as medidas registradas para tentar reconhecer sete tipos de defeito e comparamos os modelos sob as mesmas condições.

## 2. Objetivo

{question}

## 3. Origem e dicionário

O arquivo `{data['arquivo']}` da versão {data['versao']} tem {data['dimensoes'][0]} linhas e {data['dimensoes'][1]} colunas, sendo 27 entradas e sete indicadores de resposta. A ficha original descreve nomes e tipos, mas deixa unidades e fórmulas sem detalhamento para vários campos. As descrições abaixo seguem os nomes publicados. A comparação com o arquivo original da UCI confirmou igualdade numérica, linha por linha. No Kaggle o campo de licença remete à descrição, que atribui a base à Semeion/UCI. A ficha da UCI identifica a licença CC BY 4.0.

{table(["Colunas", "Descrição"], [
    [", ".join(FEATURES[:4]), "Extremos das coordenadas X e Y"],
    [", ".join(FEATURES[4:7]), "Área em pixels e perímetros direcionais"],
    [", ".join(FEATURES[7:10]), "Soma, mínimo e máximo de luminosidade"],
    [FEATURES[10], "Comprimento do transportador"],
    [", ".join(STEEL), "Indicadores de tipo de aço"],
    [FEATURES[13], "Espessura da chapa"],
    [", ".join(FEATURES[14:21]), "Índices geométricos de bordas, vazio, forma e extensão"],
    [", ".join(FEATURES[21:24]), "Transformações logarítmicas de área e índices direcionais"],
    [", ".join(FEATURES[24:]), "Índices de orientação, luminosidade e sigmoide da área"],
    [", ".join(CLASSES), "Indicadores binários das classes de defeito"]])}

## 4. Auditoria e alvo

Foram observados {data['ausentes']} ausentes, {data['infinitos']} infinitos, {data['duplicatas']} duplicatas integrais e {data['conflitos']} grupos com resposta conflitante. Constantes: {data['constantes']}. Colunas com valores totalmente únicos: {data['candidatos_identificadores']}. O esquema publicado contém medidas e indicadores de aço, sem campos identificados como ID. A auditoria validou indicadores binários e exatamente uma classe ativa por registro, excluiu os sete indicadores de X e verificou cópias binárias diretas ou complementares. Uma equivalência derivada desconhecida não pode ser descartada sem o processo de coleta.

## 5. Separação e avaliação

Mantivemos a primeira ocorrência de entradas idênticas com classe igual. Entradas idênticas com respostas conflitantes interrompem a execução. A divisão estratificada com semente 42 deixou {len(split['desenvolvimento'])} registros para desenvolvimento e {len(split['teste'])} para teste. A base não fornece identificadores de lote ou fábrica. A validação externa usa cinco folds estratificados fixos e compartilhados. A busca usa três folds internos dentro de cada treino externo.

## 6. Exploração no desenvolvimento

{eda_text()}

""" + "\n".join(f"![{title}](results/figures/{key}.png)\n" for key, title in [
        ("classes", "Classes"), ("histogramas", "Histogramas"), ("area_classes", "Log da área"),
        ("correlacoes", "Correlação"), ("aco", "Tipos de aço")]) + f"""
## 7. Preparação

A auditoria dispensou imputação. O ColumnTransformer padroniza as 25 medidas contínuas dentro de cada treino para logística e SVM e repassa os dois indicadores binários. As árvores usam limiares ordenados, portanto a mudança linear de escala seria dispensável. Preservamos extremos e não usamos PCA, seleção de atributos ou reamostragem.

## 8. Modelos

- Dummy prediz sempre a classe majoritária do treino do fold.
- A regressão logística multiclasse estima fronteiras lineares, com baixo custo e limitação frente a interações não lineares.
- Uma árvore de decisão pode capturar interações com regras legíveis, mas é sensível à amostra.
- A floresta combina árvores aleatorizadas para reduzir variância e aumenta o custo de ajuste e interpretação.
- A SVM RBF captura fronteiras não lineares e depende da escala. O pipeline não calcula probabilidades.

## 9. Busca de hiperparâmetros

RandomizedSearchCV avaliou 12 combinações por família e fold externo. São 180 ajustes internos por família, além dos cinco reajustes externos. A busca inclui peso padrão e balanceado. Os espaços, candidatos, escores internos por fold e tempos estão em [protocolo](results/experiments/protocolo.json) e [buscas](results/experiments/buscas.json). Escores internos orientam a seleção dos parâmetros naquele treino. As diferenças externas entre configuração ajustada e inicial foram {delta['Árvore']:+.4f} para a árvore e {delta['Floresta']:+.4f} para a floresta. Os cinco folds externos consumiram {search_times['Árvore ajustada']:.1f} s de ajuste para árvore e {search_times['Floresta ajustada']:.1f} s para floresta. O peso balanceado apareceu nos melhores parâmetros internos em {balanced['Árvore ajustada']} de cinco folds da árvore e {balanced['Floresta ajustada']} de cinco da floresta. Como o peso variou junto com outros parâmetros, essa contagem não isola seu efeito. Avisos capturados: {warnings or 'nenhum'}.

## 10. Comparação e seleção

{comparison(summary)}

F1 macro dá o mesmo peso às sete classes, enquanto F1 ponderado usa o suporte. Acurácia isolada pode esconder erros nas classes pequenas. Acurácia balanceada é a média do recall por classe e coincide com recall macro neste problema. O desvio-padrão descreve a dispersão entre folds e não equivale a um intervalo de confiança.

A regra congelada selecionou **{selected}** com F1 macro externo de {by_name[selected]['f1_macro_mean']:.4f}. Entre candidatos a até 0,005 do maior valor, a ordem pré-definida prioriza logística, árvores simples, SVM e florestas conforme custo e complexidade. Tempos e dispersões contextualizam diferenças pequenas. A seleção foi registrada em {chosen['selecionado_em']} antes do teste. O manifesto contém pipeline, parâmetros, versões e hashes.

## 11. Avaliação final

Depois de escolher a floresta, usamos os {len(split['teste'])} registros que tinham ficado reservados. Ela acertou **{int(m.trace())} casos** e errou **{int(m.sum() - m.trace())}**. As [predições salvas](results/final_predictions.json) foram registradas em {preds['avaliado_em']}. As métricas e os gráficos abaixo foram calculados a partir delas.

Na tabela por classe, **suporte** é o total de casos reais daquela classe, **recall** é a parcela desses casos que o modelo reconheceu, e **precisão** é a parcela das previsões daquela classe que estava correta. O **F1** combina precisão e recall.

{metrics}

{classes}

![Matriz de confusão absoluta](results/figures/confusao_absoluta.png)

![Matriz de confusão normalizada](results/figures/confusao_normalizada.png)

## 12. Interpretação dos erros

Na matriz, cada linha mostra o defeito real, cada coluna mostra o que o modelo respondeu e a diagonal reúne os acertos. A primeira matriz usa contagens. Na segunda, cada linha é dividida pelo total da classe real.

Em `Pastry`, o modelo acertou {int(m[0, 0])} de {int(m[0].sum())} casos e marcou {int(m[0, CLASSES.index('Other_Faults')])} como `Other_Faults`. Essa linha ajuda a entender como uma acurácia geral próxima de 79% pode conviver com dificuldade em um tipo específico.

Melhor F1 por classe: **{best}** ({per[best]['f1-score']:.4f}). Menor F1: **{worst}** ({per[worst]['f1-score']:.4f}). Maiores confusões na direção classe real → predita: {errors_text}. Com suporte pequeno, poucos erros alteram sensivelmente recall e F1. A diferença teste menos validação externa em F1 macro foi {f['f1_macro']-by_name[selected]['f1_macro_mean']:+.4f}. O teste é uma única amostra reservada e a diferença também reflete variabilidade da divisão.

## 13. Limitações

A amostra sustenta comparação em registros semelhantes. Sem identificação de lote, fábrica ou equipamento, o protocolo não mede transferência entre esses grupos. Associações preditivas não demonstram causalidade. A ausência de classe sem defeito limita o uso à tipificação de defeitos já registrados. Uso industrial exigiria validação externa e conhecimento do processo de coleta.

## 14. Conclusão

Os resultados mostram capacidade de discriminar tipos de defeito nas condições avaliadas. {selected} obteve F1 macro {f['f1_macro']:.4f} e acurácia {f['acuracia']:.4f} no teste reservado. As diferenças por classe e as confusões delimitam o desempenho observado.

## 15. Referências

{sources}

## 16. Matriz de atendimento

{table(["Requisito", "Evidência"], [
    ["Base, auditoria e divisão", "[Aquisição](results/data_manifest.json), [índices](results/split_manifest.json) e notebook 01"],
    ["EDA e preparação", "Notebooks 02 e 03, tabelas e gráficos"],
    ["Quatro modelos, referência e validação", "[Métricas por fold](results/experiments/folds.json) e notebook 03"],
    ["Duas buscas aninhadas e seleção", "[Buscas](results/experiments/buscas.json), [seleção](results/selected_model.json) e notebook 04"],
    ["Teste único e verificações", "[Predições](results/final_predictions.json), notebook 05 e testes em `tests/`"],
    ["Diário", "[Registro de sessão](DIARIO.md)"],
    ["Uso em aula, exclusividade, aviso até 26/10 e integrantes", "Confirmação humana pendente"]])}
"""
    (ROOT / "RELATORIO.md").write_text(docs, encoding="utf-8")
    (ROOT / "README.md").write_text(f"""{intro}

{question}

Neste trabalho, usamos medidas como área, luminosidade, espessura e tipo de aço para tentar identificar **qual defeito** aparece em uma chapa já registrada como defeituosa. Usamos o arquivo `{data['arquivo']}`, versão {data['versao']} do Kaggle, e conferimos os valores com a base original da UCI. A base tem **1.941 registros, 27 atributos e sete tipos de defeito**.

No teste reservado, a floresta de 120 árvores acertou **{int(m.trace())} de {len(split['teste'])} casos**. O [notebook final](notebooks/05_avaliacao_final.ipynb) mostra onde ela acertou e quais defeitos mais confundiu.

## Como rodar

Use o terminal na raiz do projeto. O ambiente foi testado com Python {chosen['versoes']['python']}.

```text
python -m pip install -r requirements.txt
```

### Conferir a entrega

```text
python run.py dados
python -m pytest -q
python run.py avaliar
```

O primeiro comando baixa ou reutiliza o CSV e confere seu SHA-256. O segundo deve mostrar `7 passed`. O terceiro lê as predições já salvas e atualiza as métricas em [final.json](results/metrics/final.json). Você pode ler o [relatório](RELATORIO.md) e abrir os notebooks com as saídas que já vêm no repositório. Se quiser regenerá-los, execute `python run.py relatar` e `python run.py notebooks`.

### Reproduzir o experimento completo

Em uma **cópia separada do repositório**, preserve os manifestos de dados e divisão e remova apenas o arquivo `results/final_predictions.json` dessa cópia. As etapas de desenvolvimento e seleção são bloqueadas enquanto houver predições finais salvas. Na cópia separada, rode:

```text
python run.py dados
python run.py explorar
python -m pytest -q
python run.py desenvolver
python run.py congelar
python run.py avaliar
python run.py relatar
python run.py notebooks
```

Se o download falhar, `python run.py dados --local CAMINHO` aceita uma cópia com o SHA-256 da publicação conferida. O CSV bruto e o modelo binário são gerados localmente.

## Resultados

{comparison(summary)}

O modelo escolhido foi **{selected}**, com F1 macro {f['f1_macro']:.4f} e acurácia {f['acuracia']:.4f} no teste.

## Ordem dos notebooks

1. [Dados e auditoria](notebooks/01_dados_e_auditoria.ipynb)
2. [Análise exploratória](notebooks/02_analise_exploratoria.ipynb)
3. [Preparação e modelos](notebooks/03_preparacao_e_modelos.ipynb)
4. [Busca e seleção](notebooks/04_busca_e_selecao.ipynb)
5. [Avaliação final](notebooks/05_avaliacao_final.ipynb)

O código está em `src/`, os resultados em `results/` e os testes em `tests/`.

## Identificação do grupo

Os nomes dos três integrantes ainda precisam ser preenchidos. Também falta registrar a confirmação de que a base não foi usada em aula, que nenhum outro grupo escolheu a mesma e que a escolha foi comunicada até 26/10.

[Relatório completo](RELATORIO.md) · [Diário](DIARIO.md) · [Dados](data/README.md)

{sources}
""", encoding="utf-8")


def notebooks():
    import nbformat
    from nbclient import NotebookClient

    final = read("metrics/final.json")
    selection = read("selected_model.json")

    specs = [
        ("dados_e_auditoria", "Dados e auditoria",
         "Classificação de sete defeitos. Artefatos gerados por `python run.py dados`. O alvo só é construído após verificar as sete colunas binárias e uma classe ativa por linha.",
         "display(read('data_manifest.json'))\ns=read('split_manifest.json')\nprint('Desenvolvimento:', len(s['desenvolvimento']), 'Teste:', len(s['teste']))"),
        ("analise_exploratoria", "Análise exploratória", eda_text(),
         "display(pd.read_csv(RESULTS/'tables/descritivas.csv').round(2))\nfor name in ['classes','histogramas','area_classes','correlacoes','aco']:\n    display(Image(filename=str(RESULTS/'figures'/f'{name}.png')))"),
        ("preparacao_e_modelos", "Preparação e modelos",
         "O comando `python run.py desenvolver` ajustou os modelos nos folds externos. Logística e SVM padronizam medidas contínuas dentro do pipeline. O aço permanece binário, as árvores usam as escalas originais e a auditoria dispensou imputação. Dummy usa a classe majoritária.",
         "t = pd.DataFrame(read('experiments/folds.json'))\ndisplay(t[~t.modelo.str.endswith('ajustada')].round(4))"),
        ("busca_e_selecao", "Busca e seleção",
         "A árvore e a floresta foram ajustadas em três folds internos por fold externo, com 12 candidatos. O comando `python run.py congelar` aplicou a regra definida pelo F1 macro externo, reajustou o vencedor e registrou os parâmetros antes do teste.",
         "display(Markdown(comparison(read('experiments/resumo.json'))))\nbuscas = read('experiments/buscas.json')\nfor nome, folds in buscas.items():\n    if nome.endswith('ajustada'):\n        print(nome)\n        display(pd.DataFrame([{'fold': f['fold'], 'segundos': round(f['segundos'], 2), **f['parametros']} for f in folds]))\ndisplay(read('selected_model.json'))"),
        ("avaliacao_final", "Avaliação final",
         "O comando `python run.py avaliar` gerou as predições reservadas uma vez. Este notebook lê as métricas derivadas. Os resultados estimam desempenho para registros semelhantes, com limites de transferência entre fábricas. "
         f"**{selection['modelo']}** obteve F1 macro de **{final['globais']['f1_macro']:.4f}**.",
         "m=read('metrics/final.json')\ndisplay(pd.Series(m['globais'], name='Teste').round(4))\ndisplay(pd.DataFrame({c:m['classes'][c] for c in CLASSES}).T.round(4))\nerros = [(m['absoluta'][i][j], a, b) for i, a in enumerate(CLASSES) for j, b in enumerate(CLASSES) if i != j and m['absoluta'][i][j]]\ndisplay(pd.DataFrame(sorted(erros, reverse=True)[:4], columns=['Registros', 'Classe real', 'Classe predita']))\nfor key in ['absoluta','normalizada']:\n    display(Image(filename=str(RESULTS/'figures'/f'confusao_{key}.png')))"),
    ]
    prelude = """import sys
from pathlib import Path
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'run.py').exists())
sys.path.insert(0, str(root))
import pandas as pd
from IPython.display import display, Image, Markdown
from src.config import RESULTS, CLASSES
from src.data import read
from src.presentation import comparison
"""
    folder = ROOT / "notebooks"
    folder.mkdir(exist_ok=True)
    for index, (slug, title, narrative, code) in enumerate(specs, 1):
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f"# {title}\n\n{narrative}"),
            nbformat.v4.new_code_cell(prelude), nbformat.v4.new_code_cell(code)],
            metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        client = NotebookClient(nb, timeout=90, resources={"metadata": {"path": str(ROOT)}})
        client.create_kernel_manager().kernel_spec.argv[0] = sys.executable
        client.execute()
        nbformat.write(nb, folder / f"{index:02d}_{slug}.ipynb")
