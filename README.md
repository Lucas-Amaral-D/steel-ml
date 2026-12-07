# Classificação de defeitos em chapas de aço

É possível classificar o tipo de defeito de uma chapa de aço a partir de suas características geométricas, de luminosidade e do material?

Projeto acadêmico de classificação multiclasse. A cópia auditada tem 1941 registros, 27 entradas e sete classes. A base contém chapas com defeito. O artigo de origem e a licença constam abaixo. Integrantes ainda não informados. A atividade informou entrega em 07/12 e apresentação em 12/12. A confirmação de uso nas aulas e de exclusividade entre grupos permanece pendente.

## Reprodução

Ambiente verificado com Python 3.14.7. Instale as dependências com `python -m pip install -r requirements.txt`.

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

Execute da raiz. A etapa `dados` usa KaggleHub ou aceita uma cópia da mesma publicação com `--local CAMINHO`. O hash é fixado pelo manifesto. Para consultar ou regenerar as métricas do experimento entregue, rode `avaliar`, `relatar` e `notebooks` com os artefatos existentes. A avaliação reutiliza as predições congeladas. Para reprodução integral, use uma cópia de trabalho isolada, preserve os manifestos de dados e divisão e remova da cópia `results/final_predictions.json` antes de iniciar uma nova execução. O modelo binário e os dados brutos são artefatos locais, excluídos do Git.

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

## Organização

- `src/` contém configuração, aquisição, experimento e geração de relatórios.
- `notebooks/` segue a ordem 01 auditoria, 02 exploração, 03 modelos iniciais, 04 buscas, 05 avaliação final.
- `results/` contém as evidências e os resultados congelados.
- `tests/` verifica alvo, esquema, partições, pipelines e proteção do cache.

[Relatório completo](RELATORIO.md) · [Diário](DIARIO.md) · [Dados](data/README.md)

- [Faulty Steel Plates — Kaggle](https://www.kaggle.com/datasets/uciml/faulty-steel-plates)
- Buscema, M., Terzi, S. e Tastle, W. (2010). [Steel Plates Faults — UCI, DOI 10.24432/C5J88N](https://doi.org/10.24432/C5J88N). A [ficha UCI](https://archive.ics.uci.edu/dataset/198/steel+plates+faults) declara licença CC BY 4.0 para a fonte original.
