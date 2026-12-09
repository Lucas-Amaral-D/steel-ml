# Classificação de defeitos em chapas de aço

Samuel Matsukami e Lucas Amaral.

## 1. Introdução

Quando uma chapa já foi registrada como defeituosa, ainda falta identificar qual defeito apareceu. Neste trabalho, usamos as medidas registradas para tentar reconhecer sete tipos de defeito e comparamos os modelos sob as mesmas condições.

## 2. Objetivo

É possível classificar o tipo de defeito de uma chapa de aço a partir de suas características geométricas, de luminosidade e do material?

## 3. Origem e dicionário

O arquivo `faults.csv` da versão 1 tem 1941 linhas e 34 colunas, sendo 27 entradas e sete indicadores de resposta. A ficha original descreve nomes e tipos, mas deixa unidades e fórmulas sem detalhamento para vários campos. As descrições abaixo seguem os nomes publicados. A comparação com o arquivo original da UCI confirmou igualdade numérica, linha por linha. No Kaggle o campo de licença remete à descrição, que atribui a base à Semeion/UCI. A ficha da UCI identifica a licença CC BY 4.0.

| Colunas | Descrição |
| --- | --- |
| X_Minimum, X_Maximum, Y_Minimum, Y_Maximum | Extremos das coordenadas X e Y |
| Pixels_Areas, X_Perimeter, Y_Perimeter | Área em pixels e perímetros direcionais |
| Sum_of_Luminosity, Minimum_of_Luminosity, Maximum_of_Luminosity | Soma, mínimo e máximo de luminosidade |
| Length_of_Conveyer | Comprimento do transportador |
| TypeOfSteel_A300, TypeOfSteel_A400 | Indicadores de tipo de aço |
| Steel_Plate_Thickness | Espessura da chapa |
| Edges_Index, Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index | Índices geométricos de bordas, vazio, forma e extensão |
| LogOfAreas, Log_X_Index, Log_Y_Index | Transformações logarítmicas de área e índices direcionais |
| Orientation_Index, Luminosity_Index, SigmoidOfAreas | Índices de orientação, luminosidade e sigmoide da área |
| Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults | Indicadores binários das classes de defeito |

## 4. Auditoria e alvo

Foram observados 0 ausentes, 0 infinitos, 0 duplicatas integrais e 0 grupos com resposta conflitante. Constantes: []. Colunas com valores totalmente únicos: []. O esquema publicado contém medidas e indicadores de aço, sem campos identificados como ID. A auditoria validou indicadores binários e exatamente uma classe ativa por registro, excluiu os sete indicadores de X e verificou cópias binárias diretas ou complementares. Uma equivalência derivada desconhecida não pode ser descartada sem o processo de coleta.

## 5. Separação e avaliação

Mantivemos a primeira ocorrência de entradas idênticas com classe igual. Entradas idênticas com respostas conflitantes interrompem a execução. A divisão estratificada com semente 42 deixou 1552 registros para desenvolvimento e 389 para teste. A base não fornece identificadores de lote ou fábrica. A validação externa usa cinco folds estratificados fixos e compartilhados. A busca usa três folds internos dentro de cada treino externo.

## 6. Exploração no desenvolvimento

- **Classes.** Other_Faults tem 538 registros e Dirtiness tem 44 (razão 12.2:1). Essa diferença sustenta F1 macro e a comparação de pesos balanceados. A frequência da amostra pode diferir da frequência na produção.
- **Histogramas.** A área vai de 2 a 37334 pixels e o log da área vai de 0.301 a 4.5721. A área bruta tem 317 registros além de 1,5 IQR, contra 5 para seu log. A diferença de amplitude motiva padronizar os modelos sensíveis à escala. A cauda pode conter defeitos legítimos.
- **Boxplot.** As medianas do log da área variam entre 1.204 (Stains) e 3.799 (K_Scatch). Há 5 observações além dos limites de 1,5 IQR na distribuição global do log da área. Mantivemos esses registros e usamos a relação como hipótese preditiva, pois há sobreposição entre classes.
- **Correlações.** Entre as medidas contínuas, o maior valor absoluto foi entre Pixels_Areas e LogOfAreas (ρ ≈ 1.000). Os indicadores A300 e A400 têm ρ = −1. Medidas relacionadas podem repetir informação. Mantivemos as entradas originais para comparar as famílias sob o mesmo esquema. Correlação monotônica não demonstra equivalência física.
- **Aço.** Há 621 registros A300 e 931 A400. Os indicadores são binários e complementares. Mantivemos ambos como registrados, sem escala, para preservar o esquema. As classes com um único tipo de aço observado no desenvolvimento foram K_Scatch (A400), Stains (A400). O padrão pode refletir seleção amostral e merece cautela em aplicações com outra composição de materiais.

![Classes](results/figures/classes.png)

![Histogramas](results/figures/histogramas.png)

![Log da área](results/figures/area_classes.png)

![Correlação](results/figures/correlacoes.png)

![Tipos de aço](results/figures/aco.png)

## 7. Preparação

A auditoria dispensou imputação. O ColumnTransformer padroniza as 25 medidas contínuas dentro de cada treino para logística e SVM e repassa os dois indicadores binários. As árvores usam limiares ordenados, portanto a mudança linear de escala seria dispensável. Preservamos extremos e não usamos PCA, seleção de atributos ou reamostragem.

## 8. Modelos

- Dummy prediz sempre a classe majoritária do treino do fold.
- A regressão logística multiclasse estima fronteiras lineares, com baixo custo e limitação frente a interações não lineares.
- Uma árvore de decisão pode capturar interações com regras legíveis, mas é sensível à amostra.
- A floresta combina árvores aleatorizadas para reduzir variância e aumenta o custo de ajuste e interpretação.
- A SVM RBF captura fronteiras não lineares e depende da escala. O pipeline não calcula probabilidades.

## 9. Busca de hiperparâmetros

RandomizedSearchCV avaliou 12 combinações por família e fold externo. São 180 ajustes internos por família, além dos cinco reajustes externos. A busca inclui peso padrão e balanceado. Os espaços, candidatos, escores internos por fold e tempos estão em [protocolo](results/experiments/protocolo.json) e [buscas](results/experiments/buscas.json). Escores internos orientam a seleção dos parâmetros naquele treino. As diferenças externas entre configuração ajustada e inicial foram +0.0240 para a árvore e -0.0040 para a floresta. Os cinco folds externos consumiram 8.4 s de ajuste para árvore e 206.6 s para floresta. O peso balanceado apareceu nos melhores parâmetros internos em 0 de cinco folds da árvore e 1 de cinco da floresta. Como o peso variou junto com outros parâmetros, essa contagem não isola seu efeito. Avisos capturados: nenhum.

## 10. Comparação e seleção

| Modelo | F1 macro (média ± DP) | Acurácia | Acurácia balanceada | Precisão macro | Recall macro | F1 ponderado | Tempo/fold (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy | 0.0735 ± 0.0002 | 0.3466 | 0.1429 | 0.0495 | 0.1429 | 0.1785 | 0.0062 |
| Logística | 0.7124 ± 0.0230 | 0.7139 | 0.7103 | 0.7255 | 0.7103 | 0.7112 | 0.1291 |
| Árvore | 0.7207 ± 0.0177 | 0.7062 | 0.7268 | 0.7198 | 0.7268 | 0.7049 | 0.0420 |
| Árvore ajustada | 0.7448 ± 0.0246 | 0.7191 | 0.7354 | 0.7606 | 0.7354 | 0.7198 | 1.6703 |
| SVM RBF | 0.7432 ± 0.0485 | 0.7443 | 0.7230 | 0.8004 | 0.7230 | 0.7411 | 0.1014 |
| Floresta | 0.7895 ± 0.0162 | 0.7655 | 0.7723 | 0.8191 | 0.7723 | 0.7653 | 0.7905 |
| Floresta ajustada | 0.7855 ± 0.0254 | 0.7577 | 0.7797 | 0.8076 | 0.7797 | 0.7555 | 41.3143 |

F1 macro dá o mesmo peso às sete classes, enquanto F1 ponderado usa o suporte. Acurácia isolada pode esconder erros nas classes pequenas. Acurácia balanceada é a média do recall por classe e coincide com recall macro neste problema. O desvio-padrão descreve a dispersão entre folds e não equivale a um intervalo de confiança.

A regra congelada selecionou **Floresta** com F1 macro externo de 0.7895. Entre candidatos a até 0,005 do maior valor, a ordem pré-definida prioriza logística, árvores simples, SVM e florestas conforme custo e complexidade. Tempos e dispersões contextualizam diferenças pequenas. A seleção foi registrada em 2026-12-07T20:24:28-03:00 antes do teste. O manifesto contém pipeline, parâmetros, versões e hashes.

## 11. Avaliação final

Depois de escolher a floresta, usamos os 389 registros que tinham ficado reservados. Ela acertou **307 casos** e errou **82**. As [predições salvas](results/final_predictions.json) foram registradas em 2026-12-07T20:24:53-03:00. As métricas e os gráficos abaixo foram calculados a partir delas.

Na tabela por classe, **suporte** é o total de casos reais daquela classe, **recall** é a parcela desses casos que o modelo reconheceu, e **precisão** é a parcela das previsões daquela classe que estava correta. O **F1** combina precisão e recall.

| Métrica | Teste |
| --- | --- |
| f1 macro | 0.7913 |
| acuracia | 0.7892 |
| acuracia balanceada | 0.7724 |
| precisao macro | 0.8221 |
| recall macro | 0.7724 |
| f1 ponderado | 0.7865 |

| Classe | Precisão | Recall | F1 | Suporte |
| --- | --- | --- | --- | --- |
| Pastry | 0.6316 | 0.3750 | 0.4706 | 32 |
| Z_Scratch | 0.9722 | 0.9211 | 0.9459 | 38 |
| K_Scatch | 0.9722 | 0.8974 | 0.9333 | 78 |
| Stains | 0.9231 | 0.8571 | 0.8889 | 14 |
| Dirtiness | 0.8182 | 0.8182 | 0.8182 | 11 |
| Bumps | 0.7436 | 0.7160 | 0.7296 | 81 |
| Other_Faults | 0.6937 | 0.8222 | 0.7525 | 135 |

![Matriz de confusão absoluta](results/figures/confusao_absoluta.png)

![Matriz de confusão normalizada](results/figures/confusao_normalizada.png)

## 12. Interpretação dos erros

Na matriz, cada linha mostra o defeito real, cada coluna mostra o que o modelo respondeu e a diagonal reúne os acertos. A primeira matriz usa contagens. Na segunda, cada linha é dividida pelo total da classe real.

Em `Pastry`, o modelo acertou 12 de 32 casos e marcou 18 como `Other_Faults`. Essa linha ajuda a entender como uma acurácia geral próxima de 79% pode conviver com dificuldade em um tipo específico.

Melhor F1 por classe: **Z_Scratch** (0.9459). Menor F1: **Pastry** (0.4706). Maiores confusões na direção classe real → predita: Bumps → Other_Faults (19), Pastry → Other_Faults (18), Other_Faults → Bumps (16), K_Scatch → Other_Faults (7). Com suporte pequeno, poucos erros alteram sensivelmente recall e F1. A diferença teste menos validação externa em F1 macro foi +0.0018. O teste é uma única amostra reservada e a diferença também reflete variabilidade da divisão.

## 13. Limitações

A amostra sustenta comparação em registros semelhantes. Sem identificação de lote, fábrica ou equipamento, o protocolo não mede transferência entre esses grupos. Associações preditivas não demonstram causalidade. A ausência de classe sem defeito limita o uso à tipificação de defeitos já registrados. Uso industrial exigiria validação externa e conhecimento do processo de coleta.

## 14. Conclusão

Os resultados mostram capacidade de discriminar tipos de defeito nas condições avaliadas. Floresta obteve F1 macro 0.7913 e acurácia 0.7892 no teste reservado. As diferenças por classe e as confusões delimitam o desempenho observado.

## 15. Referências

- [Faulty Steel Plates — Kaggle](https://www.kaggle.com/datasets/uciml/faulty-steel-plates)
- Buscema, M., Terzi, S. e Tastle, W. (2010). [Steel Plates Faults — UCI, DOI 10.24432/C5J88N](https://doi.org/10.24432/C5J88N). A [ficha UCI](https://archive.ics.uci.edu/dataset/198/steel+plates+faults) declara licença CC BY 4.0 para a fonte original.

## 16. Matriz de atendimento

| Requisito | Evidência |
| --- | --- |
| Base, auditoria e divisão | [Aquisição](results/data_manifest.json), [índices](results/split_manifest.json) e notebook 01 |
| EDA e preparação | Notebooks 02 e 03, tabelas e gráficos |
| Quatro modelos, referência e validação | [Métricas por fold](results/experiments/folds.json) e notebook 03 |
| Duas buscas aninhadas e seleção | [Buscas](results/experiments/buscas.json), [seleção](results/selected_model.json) e notebook 04 |
| Teste único e verificações | [Predições](results/final_predictions.json), notebook 05 e testes em `tests/` |
| Diário | [Registro de sessão](DIARIO.md) |
| Uso em aula, exclusividade e aviso até 26/10 | Confirmação humana pendente |
