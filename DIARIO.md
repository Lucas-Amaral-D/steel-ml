# Diário do projeto

## 07/12/2026 — Comecei pelos dados e terminei com o teste reservado

**No começo da sessão**

Eu queria entender se as medidas de uma chapa já identificada como defeituosa davam pistas suficientes para dizer qual era o defeito. Antes de pensar nos modelos, precisava abrir a base, conferir o que vinha nela e garantir que ia conseguir repetir o trabalho depois.

O primeiro tropeço veio antes de abrir o arquivo. O pip falhou com `WinError 10013` quando tentou baixar as bibliotecas do PyPI. Repeti a instalação com acesso de rede autorizado e ela terminou. Achei que a parte do ambiente estava resolvida, mas o `pytest` ainda recebia `PermissionError` ao tentar ler os pacotes na execução restrita. Rodei a suíte no contexto autorizado e registrei em `requirements.txt` as versões que funcionaram. Também tentei consultar o hardware pelo CIM e recebi um bloqueio. Como já havia indicação de oito processadores lógicos, segui com o treino sem paralelismo entre os ajustes.

**Quando consegui abrir a base**

Baixei o CSV público do Kaggle e depois repeti a aquisição com o KaggleHub, que trouxe a versão 1 usada no projeto. Comparei esse CSV com o arquivo original da UCI. Bateram os valores das 34 colunas, linha por linha. Guardei o SHA-256 no [manifesto dos dados](results/data_manifest.json) para identificar exatamente qual arquivo entrou no experimento.

Uma coisa importante apareceu no cabeçalho. As sete últimas colunas diziam qual defeito estava presente. Conferi que cada linha marcava exatamente uma delas, reuni as sete em uma coluna de resposta e tirei os indicadores das entradas do modelo. Sobraram 27 atributos. Também conferi que não havia valores ausentes, infinitos ou linhas duplicadas. Separei 1.552 registros para desenvolver os modelos e deixei 389 reservados para o final, com a proporção das classes preservada na divisão.

Nos gráficos do conjunto de desenvolvimento, a diferença entre as classes chamou atenção. Havia 538 exemplos de `Other_Faults` e 44 de `Dirtiness`. Olhar só para a acurácia poderia esconder o desempenho nas classes menores, então escolhi o F1 macro, que dá o mesmo peso a cada uma. Vi também que a área e o log da área eram muito correlacionados. Mantive as duas medidas e os valores extremos nos experimentos, já que a exploração não indicava que esses registros fossem erros de medição.

**O erro no código apareceu na primeira rodada de testes**

Quando a suíte finalmente rodou, seis testes passaram e um falhou. Era justamente o teste que conferia as colunas que chegavam ao modelo. Eu tinha usado `passthrough` nos modelos que recebem as medidas na escala original. Isso repassava os dados, mas deixava o teste sem acesso ao atributo `feature_names_in_`, usado para conferir os nomes das colunas.

Troquei essa etapa por um `ColumnTransformer` que repassa as mesmas 27 colunas e guarda seus nomes. Rodei a suíte de novo e os sete testes passaram. Essa correção veio antes do treinamento oficial.

**Na hora de comparar os modelos**

Usei as mesmas cinco divisões externas para comparar a referência Dummy, a regressão logística, a árvore, a floresta e a SVM. Nas buscas da árvore e da floresta, testei 12 configurações em três folds internos por rodada externa. Antes de olhar para o teste reservado, deixei combinado no protocolo que a decisão seria pelo F1 macro externo, com preferência pela opção mais simples ou barata quando a diferença fosse de até 0,005.

Com a árvore, valeu a pena mexer nos parâmetros. O F1 macro saiu de 0,7207 para 0,7448. Com a floresta, o resultado foi outro. A configuração inicial fez 0,7895, e a ajustada ficou em 0,7855. O tempo médio por fold ainda passou de 0,79 s para 41,31 s. A busca demorou bem mais e, no fim, fiquei com a primeira floresta. Eu já tinha combinado que a escolha seria pelos resultados da validação, então fechei essa decisão antes de rodar o teste. Os valores ficaram nos [resultados por fold](results/experiments/folds.json) e no [registro das buscas](results/experiments/buscas.json).

**Às 20h24min28s — escolha congelada**

Ajustei a floresta inicial de 120 árvores com todos os registros de desenvolvimento e conferi novamente as colunas de entrada. Só depois rodei `python run.py avaliar` com o teste reservado. Foram 389 predições, com **F1 macro de 0,7913** e **acurácia de 0,7892**. O que mais me chamou atenção quando li a matriz foi `Pastry`. Dos seus 32 registros, 18 foram classificados como `Other_Faults`.

Chamei o comando uma segunda vez para checar se o bloqueio contra reavaliação funcionava. O arquivo de predições ficou com o mesmo SHA-256. O comando reaproveitou as predições já salvas e calculou as métricas a partir delas.

**Antes de encerrar**

Rodei os cinco notebooks em kernels limpos. O Jupyter emitiu avisos sobre o transporte local e a integração com o Windows, mas nenhuma célula terminou com erro. Conferi os links, refiz as contas a partir das predições salvas e rodei os testes de novo. Os sete passaram. O Git também deu trabalho na hora de gravar o índice. Consegui concluir em contexto autorizado e configurei finais de linha LF para manter os hashes dos manifestos estáveis em checkouts no Windows.

Ficaram pendentes os nomes dos integrantes, a confirmação sobre o uso da base em aula e a escolha dos outros grupos, e o registro de quando a escolha foi comunicada. Naquela sessão, o projeto ainda estava só no Git local.

*Horários no fuso UTC−03. Implementação, execução e documentação com assistência do Codex.*

O projeto foi publicado posteriormente no [repositório steel-ml](https://github.com/Lucas-Amaral-D/steel-ml).
