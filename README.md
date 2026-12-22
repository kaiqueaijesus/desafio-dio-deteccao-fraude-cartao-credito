# Detecção de Fraude em Cartão de Crédito

Notebook desenvolvido no Google Colab para o desafio da DIO sobre detecção de fraude em transações reais de cartão de crédito (`creditcard.csv`)
carregado diretamente via URL "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

## 1. O problema e o desbalanceamento
A base contém 284.807 transações, com apenas ~0,17% de fraudes (`Class = 1`). Nesse cenário, a acurácia engana porque um modelo que prevê sempre "não é fraude" acerta ~99,83% das vezes sem detectar fraudes.
Por isso, o foco da avaliação está em **recall**, **precision** e **F1-score** da classe `1`, além de ROC-AUC e PR-AUC.

## 2. Preparação dos dados
- Criação de `Amount_log` com `np.log1p` e remoção de `Amount` bruto para reduzir assimetria e evitar redundância.
- Divisão treino/teste (80/20, com 98 fraudes no teste) usando `stratify=y` para manter a proporção de fraudes.
- Padronização com `StandardScaler` dentro de `Pipeline` para evitar vazamento de dados.

## 3. Comparação dos modelos (limiar 0,5)
- **Regressão Logística (baseline):** recall `0,9184`, precision `0,0603`, F1 `0,1131`, ROC-AUC `0,9711`, PR-AUC `0,7113`.
- **Random Forest (`class_weight="balanced"`):** recall `0,7449`, precision `0,9605`, F1 `0,8391`, ROC-AUC `0,9529`, PR-AUC `0,8541`.
- **XGBoost (`scale_pos_weight`):** recall `0,8776`, precision `0,2638`, F1 `0,4057`, ROC-AUC `0,9789`, PR-AUC `0,7754`.

## 4. Limiar de decisão, GridSearchCV e SHAP
- Ao baixar o limiar do XGBoost de `0,5` para `0,3`, o recall subiu de `0,8776` para `0,9082` e a precision caiu de `0,2638` para `0,1107` (mais falsos positivos).
- O `GridSearchCV` (3-fold estratificado, `scoring="recall"`) selecionou `model__learning_rate: 0.05` e `model__max_depth: 3` (recall médio na CV: `0,8681`).
- A análise com **SHAP** (`TreeExplainer` em amostra de 1.500 linhas, `summary_plot`) destacou `V14`, `V4`, `V10` e `V12` entre as variáveis de maior impacto.

## 5. O que mudei em relação à aula
- Estruturei os modelos em `Pipeline` com `StandardScaler` (evitando aviso de convergência na regressão logística).
- Calculei `scale_pos_weight` dinamicamente pela proporção do treino (em vez de valor fixo) e removi `use_label_encoder=False`.
- Ampliei a amostra do SHAP para 1.500 linhas com `summary_plot` para observar também a direção do impacto, além de incluir PR-AUC na comparação.
