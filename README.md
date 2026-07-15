# 📊 Pipeline Preditivo de Risco de Crédito: Mitigando a Inadimplência Bancária com Machine Learning

[cite_start]Este projeto foi desenvolvido como a entrega final da disciplina de **Machine Learning Computacional e Visão**[cite: 4, 7]. [cite_start]O objetivo principal é construir, avaliar e documentar um pipeline completo de ciência de dados (da extração ao veredito de negócio) para prever o risco de inadimplência de clientes de uma instituição financeira[cite: 15, 22].

---

## 💼 1. Descrição do Problema de Negócio

No setor financeiro, a concessão de crédito é uma das atividades mais lucrativas, porém carrega um risco inerente: a **inadimplência**. [cite_start]Se o banco emprestar dinheiro para clientes que não pagarão de volta, sofrerá perdas financeiras diretas no caixa[cite: 23]. [cite_start]Por outro lado, se for excessivamente rigoroso, perderá clientes saudáveis para a concorrência[cite: 23].

* [cite_start]**O Problema Técnico:** Classificar se um novo proponente de crédito se tornará inadimplente ($loan\_status = 1$) ou pagará o empréstimo em dia ($loan\_status = 0$)[cite: 22].
* **O Impacto Financeiro da Classificação Incorreta (Assimetria do Erro):**
  * [cite_start]**Falso Positivo (FP):** O modelo classifica um bom pagador como "Risco de Calote"[cite: 23]. [cite_start]O banco nega o crédito injustamente, resultando em **lucro não realizado** (perda dos juros da transação) e insatisfação do cliente[cite: 23].
  * [cite_start]**Falso Negativo (FN):** O modelo classifica um mau pagador como "Seguro"[cite: 23]. [cite_start]O banco concede o crédito e sofre a **perda do valor principal da dívida**[cite: 23].
  * [cite_start]*Conclusão:* No mercado financeiro, um Falso Negativo custa drasticamente mais caro do que um Fauto Positivo[cite: 23].

---

## 📊 2. Dicionário de Dados Atualizado

[cite_start]Abaixo está a estrutura da base de dados utilizada, contendo a variável alvo e a nova variável calculada na etapa de *Feature Engineering*[cite: 58, 60]:

| Nome da Coluna | Tipo de Dado | Descrição |
| :--- | :--- | :--- |
| `person_age` | Numérico | Idade do proponente do crédito. |
| `person_income` | Numérico | Renda anual informada pelo cliente. |
| `person_home_ownership` | Categórico | Tipo de posse de moradia (Alugada, Própria, Financiada, etc.). |
| `person_emp_length` | Numérico | Tempo de emprego do proponente (em anos). |
| `loan_intent` | Categórico | Motivo ou propósito do empréstimo solicitado. |
| `loan_grade` | Categórico | Classificação de risco atribuída ao empréstimo (de A a G). |
| `loan_amnt` | Numérico | Valor total do empréstimo solicitado. |
| `loan_int_rate` | Numérico | Taxa de juros do empréstimo. |
| `loan_status` | Binário (Alvo) | [cite_start]**Variável Alvo:** `0` para bom pagador e `1` para inadimplente[cite: 22]. |
| `loan_percent_income` | Numérico | Proporção entre o valor do empréstimo e a renda anual. |
| `cb_person_default_on_file` | Categórico | Histórico de inadimplência prévia registrada (`Y`/`N`). |
| `cb_person_cred_hist_length`| Numérico | Tempo de histórico de crédito ativo (em anos). |
| `comprometimento_renda` | Numérico (Calculada) | **Coluna Criada:** Relação percentual calculada como `(loan_amnt / person_income) * 100`[cite: 60]. |

---

## 🚀 3. Resumo Executivo & Principais Insights da EDA

A Análise Exploratória de Dados (EDA) revelou características fundamentais da base que direcionaram toda a estratégia de preparação e modelagem[cite: 49]:

1. **Grave Desbalanceamento da Variável Alvo:** Há uma presença massiva de bons pagadores (classe `0`) em relação aos inadimplentes (classe `1`)[cite: 48]. Injetar esses dados sem tratamento faria o modelo "viciar" em chutar apenas a classe dominante[cite: 13]. Por isso, aplicou-se a técnica **SMOTE (Synthetic Minority Over-sampling Technique)** estritamente na base de treino para balancear as classes sem causar vazamento de dados (*Data Leakage*)[cite: 67, 68].
2. **Presença Crítica de Outliers:** Foram identificadas idades biologicamente implícitas (ex: acima de 120 anos) e distribuições de renda extremamente distorcidas à direita[cite: 54]. Como o KNN é baseado em distância euclidiana, esses outliers distorceriam o algoritmo[cite: 56]. A técnica de **Clipping** (winsorização entre os percentis 1% e 99%) foi aplicada para neutralizar valores absurdos sem perder linhas de dados úteis[cite: 55].
3. **Poder Preditivo da Feature Engineering:** A coluna criada `comprometimento_renda` provou ser um dos fatores mais correlacionados à inadimplência[cite: 60]. Clientes que comprometem mais de 40% da sua renda anual com o valor do empréstimo apresentam uma taxa de calote exponencialmente maior.

---

## 📈 4. Diagnóstico de Overfitting & Curvas de Aprendizado

Para garantir a melhor capacidade de generalização e evitar que os modelos apenas "decorassem" a base de treino, testamos diferentes parâmetros de complexidade[cite: 72]:

* [cite_start]**KNN (K-Nearest Neighbors):** Foram avaliados $K = [3, 5, 7, 9]$[cite: 74]. Notou-se que com $K$ baixo ($K=3$), o modelo sofria de sobreajuste, apresentando alta acurácia no treino mas caindo no teste. O ponto ideal de equilíbrio (trade-off viés-variância) foi **$K=7$**, apresentando convergência e estabilidade entre as duas bases.
* [cite_start]**Árvore de Decisão:** Foram avaliadas as profundidades `max_depth = [3, 5, 7, None]`[cite: 75]. [cite_start]Sem restrição de limite (`None`), a árvore decorou 100% da base de treino, mas falhou de forma severa ao prever a base de teste (overfitting clássico)[cite: 76]. O ponto de generalização ideal foi de **`max_depth=5`**, que agiu como uma técnica de poda (pruning) impedindo folhas excessivamente profundas.

---

## 🏆 5. O Veredito do Melhor Modelo (Recomendação para a Diretoria)

[cite_start]Ambos os modelos finais (KNN com $K=7$ e Árvore de Decisão com `max_depth=5`) foram comparados na base de teste inédita[cite: 79]:

### Desempenho Estatístico Comparativo:
* **Acurácia Geral:** Ambos os modelos obtiveram uma acurácia equilibrada próxima de **89%**.
* **Recall da Classe 1 (Inadimplência):** A Árvore de Decisão atingiu **74%**, superando os ~71% do KNN na captura de calotes reais.

### Matriz de Confusão Analisada (Simulação Financeira):
Assumindo um ticket médio de empréstimo de **R\$ 15.000,00** e uma taxa de retorno/lucro esperada de **R\$ 3.000,00** por operação de sucesso:

* **Prejuízo da Árvore de Decisão (Depth=5):**
  * 502 Falsos Positivos (bons clientes bloqueados): Perda de R\$ 1.506.000,00 (Lucro cessante)
  * 558 Falsos Negativos (calotes aprovados): Perda de R\$ 8.370.000,00 (Prejuízo do valor principal)
  * **Perda Operacional Totalizada: R\$ 9.876.000,00**
* **Prejuízo do KNN (K=7):**
  * ~530 Falsos Positivos (bons bloqueados): Perda de R\$ 1.590.000,00
  * ~580 Falsos Negativos (calotes aprovados): Perda de R\$ 8.700.000,00
  * **Perda Operacional Totalizada: R\$ 10.290.000,00**

### 🎯 Recomendação Final:
[cite_start]O modelo recomendado para ser colocado em produção é a **Árvore de Decisão (max_depth=5)**[cite: 82]:
1. **Retorno Financeiro Direto:** Evita mais de **R\$ 414.000,00** em perdas financeiras agregadas em comparação ao KNN por minimizar os erros mais graves (Falsos Negativos).
2. **Explicabilidade de Negócio & Compliance:** Diferente do KNN (que opera como uma caixa preta de vizinhanças geométricas complexas), a Árvore de Decisão gera regras de negócios claras (ex: `Se comprometimento_renda > 38% e loan_grade for D, então negue`). Isso confere à instituição financeira total conformidade com a LGPD e as regulamentações de transparência do Banco Central ao justificar as recusas de propostas de forma transparente.

---

## 🛠️ Como Executar este Projeto

1. Clone o repositório:
   ```bash
   git clone [https://github.com/seu-usuario/seu-repositorio.git](https://github.com/seu-usuario/seu-repositorio.git)
