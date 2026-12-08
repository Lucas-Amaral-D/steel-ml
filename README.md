# Classificação de defeitos em chapas de aço

É possível classificar o tipo de defeito de uma chapa de aço a partir de suas características geométricas, de luminosidade e do material?

Neste trabalho, usamos medidas como área, luminosidade, espessura e tipo de aço para tentar identificar **qual defeito** aparece em uma chapa já registrada como defeituosa. Usamos o arquivo `faults.csv`, versão 1 do Kaggle, e conferimos os valores com a base original da UCI. A base tem **1.941 registros, 27 atributos e sete tipos de defeito**.

No teste reservado, a floresta de 120 árvores acertou **307 de 389 casos**. O [notebook final](notebooks/05_avaliacao_final.ipynb) mostra onde ela acertou e quais defeitos mais confundiu.

## Como rodar

Use o terminal na raiz do projeto. O ambiente foi testado com Python 3.14.7.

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

| Modelo | F1 macro (média ± DP) | Acurácia | Acurácia balanceada | Precisão macro | Recall macro | F1 ponderado | Tempo/fold (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy | 0.0735 ± 0.0002 | 0.3466 | 0.1429 | 0.0495 | 0.1429 | 0.1785 | 0.0062 |
| Logística | 0.7124 ± 0.0230 | 0.7139 | 0.7103 | 0.7255 | 0.7103 | 0.7112 | 0.1291 |
| Árvore | 0.7207 ± 0.0177 | 0.7062 | 0.7268 | 0.7198 | 0.7268 | 0.7049 | 0.0420 |
| Árvore ajustada | 0.7448 ± 0.0246 | 0.7191 | 0.7354 | 0.7606 | 0.7354 | 0.7198 | 1.6703 |
| SVM RBF | 0.7432 ± 0.0485 | 0.7443 | 0.7230 | 0.8004 | 0.7230 | 0.7411 | 0.1014 |
| Floresta | 0.7895 ± 0.0162 | 0.7655 | 0.7723 | 0.8191 | 0.7723 | 0.7653 | 0.7905 |
| Floresta ajustada | 0.7855 ± 0.0254 | 0.7577 | 0.7797 | 0.8076 | 0.7797 | 0.7555 | 41.3143 |

O modelo escolhido foi **Floresta**, com F1 macro 0.7913 e acurácia 0.7892 no teste.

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

- [Faulty Steel Plates — Kaggle](https://www.kaggle.com/datasets/uciml/faulty-steel-plates)
- Buscema, M., Terzi, S. e Tastle, W. (2010). [Steel Plates Faults — UCI, DOI 10.24432/C5J88N](https://doi.org/10.24432/C5J88N). A [ficha UCI](https://archive.ics.uci.edu/dataset/198/steel+plates+faults) declara licença CC BY 4.0 para a fonte original.
