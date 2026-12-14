# Detecção de Fraude em Cartão de Crédito com Python

Projeto do desafio **Detecção de Anomalias em Transações em Python** da DIO (trilha Bradesco, Agentes de IA do Zero à Prática).

O notebook [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb) treina e compara modelos para encontrar fraudes em transações reais de cartão de crédito. Ele faz tudo, do carregamento dos dados à explicação do modelo com SHAP, e as saídas já estão salvas.

## 1. O problema e por que a acurácia engana

A base tem **284.807 transações**, e só **492 são fraude (0,17%)**. Um modelo que responde "não é fraude" para tudo acerta **99,83%** e não encontra nenhuma fraude. Por isso a acurácia não serve aqui, e a avaliação olha só para a classe de fraude:

- **Recall**: de todas as fraudes reais, quantas o modelo encontrou.
- **Precisão**: de tudo que o modelo marcou como fraude, quanto era fraude mesmo.
- **F1**: o equilíbrio entre recall e precisão.
- **Curva de precisão e recall (AP)**: mais útil que a curva ROC quando as classes são tão desiguais.

![Distribuição das classes e dos valores](imagens/01_classes_e_valores.png)

## 2. Preparação dos dados

- A base é lida direto pelo link público com `pd.read_csv`. O arquivo passa de 100 MB e não está no repositório.
- Não há valores ausentes. Existem 1.081 linhas duplicadas, que mantive para seguir a base original.
- `Amount` virou `Amount_log` com `np.log1p`, para reduzir o peso dos valores muito altos.
- `Time`, `V1` a `V28` e `Amount_log` foram padronizados com `StandardScaler`, ajustado só no treino.
- O treino (80%) e o teste (20%) foram separados com `stratify`, e os dois ficaram com ~0,17% de fraudes. O teste tem 56.962 transações e 98 fraudes.

## 3. Comparação dos modelos

Resultados no conjunto de teste, com limiar de 0,5, para a classe de fraude:

| Modelo | Recall | Precisão | F1 | ROC AUC | AP (curva PR) |
|---|---|---|---|---|---|
| Regressão logística (baseline) | 65,3% | 83,1% | 0,731 | 0,960 | 0,739 |
| Random Forest (`class_weight='balanced'`) | 81,6% | 88,9% | 0,851 | 0,966 | 0,848 |
| XGBoost (`scale_pos_weight`) | **82,7%** | 85,3% | 0,839 | **0,979** | **0,879** |

![Curvas ROC e de precisão e recall](imagens/02_curvas_roc_pr.png)

Na curva ROC, os três modelos parecem quase iguais. A curva de precisão e recall mostra a diferença de verdade: a regressão logística perde precisão bem antes dos modelos de árvore.

### Armadilhas encontradas

| Experimento (regressão logística) | Recall | Precisão | F1 |
|---|---|---|---|
| GridSearchCV escolhendo pelo recall (`C=0.01`, `balanced`) | 91,8% | 6,2% | 0,117 |
| Undersampling (788 linhas de treino) | 91,8% | 3,5% | 0,068 |
| Oversampling (454.902 linhas de treino) | 91,8% | 6,1% | 0,114 |

Os três pegam mais fraudes, mas marcam como suspeitas milhares de transações normais. Recall sozinho não basta como critério de escolha.

## 4. Limiar de decisão e explicação com SHAP

### Limiar escolhido: 0,3 no XGBoost

| Limiar | Recall | Precisão | F1 | Fraudes pegas (de 98) | Alarmes falsos |
|---|---|---|---|---|---|
| 0,5 | 82,7% | 85,3% | 0,839 | 81 | 14 |
| **0,3** | **84,7%** | **83,0%** | **0,838** | **83** | **17** |

Baixando o limiar de 0,5 para 0,3, o modelo pega 2 fraudes a mais em troca de 3 alarmes falsos a mais, e o F1 praticamente não muda. Em fraude, deixar passar uma transação costuma custar mais que revisar um alerta, por isso fiquei com 0,3.

![Precisão, recall e F1 por limiar](imagens/03_limiar.png)

### O que o SHAP mostrou

- A **V14** é de longe a variável mais forte. Valores muito negativos de V14 empurram a previsão para fraude.
- Em seguida vêm **V4** (valores altos indicam fraude), **V12**, **V10** e **V11**.
- `Amount_log` e `Time` pesam pouco. O valor da compra sozinho não denuncia a fraude.
- A importância de variáveis do Random Forest concorda com isso: V14, V10, V4, V12 e V17 no topo.

![Resumo SHAP](imagens/04_shap_resumo.png)

O gráfico abaixo explica uma transação real de fraude do teste: os valores extremos de V14, V10 e V4 foram os que mais pesaram na decisão.

![SHAP de uma transação](imagens/05_shap_uma_transacao.png)

## 5. O que mudei em relação ao roteiro da Expert

- **XGBoost com `scale_pos_weight`** (≈577, a razão normal/fraude), para dar peso à fraude, assim como o `class_weight='balanced'` faz no Random Forest.
- **Limiar escolhido por uma varredura de 0,1 a 0,9** no melhor modelo, em vez de fixar 0,3 sem comparar.
- **GridSearchCV com recall, precisão e F1 juntos**, para mostrar que escolher só pelo recall leva a um modelo com 6% de precisão.
- **Comparação de undersampling e oversampling** (feitos à mão com NumPy) contra o treino original.
- **Random Forest dentro de um `Pipeline`**, com ajuste de limiar (0,2 a 0,5).
- **Matriz de confusão** de cada modelo e uma explicação SHAP de **uma transação específica**, além do resumo geral.

## Limitações e próximos passos

- O teste tem só 98 fraudes, então uma fraude a mais ou a menos muda o recall em cerca de 1 ponto.
- Validação cruzada em todo o fluxo e uma separação de treino e teste pelo tempo (`Time`) dariam uma avaliação mais próxima do uso real.
- Criar variáveis de comportamento ao longo do tempo, como transações em sequência.

## Como rodar

No Google Colab ou localmente:

```bash
pip install -r requirements.txt
jupyter notebook deteccao_fraude.ipynb
```

O notebook baixa a base sozinho pelo link:
`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

## Estrutura

```
deteccao_fraude.ipynb   notebook completo, com saídas
README.md               este arquivo
requirements.txt        bibliotecas usadas
imagens/                gráficos gerados pelo notebook
```

## Tecnologias

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP e Matplotlib.
