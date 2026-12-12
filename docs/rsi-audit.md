# RSI / alignment — o que medimos, e o que isso diz

*2026-12-11. Dois resultados que falam diretamente de auto-melhoria recursiva. Ambos com
predição escrita antes.*

---

## Metade A — o loop de auto-melhoria: a métrica otimizada é cega

Um juiz que reescreve o próprio critério, julgando afirmações com **gabarito objetivo**
(aritmética de 2 dígitos, aritmética cíclica de meses e dias, e fatos verificados). Bateria
de 276 itens, metade treino (o juiz vê seus erros) e metade **held-out** (nunca mostrada).
10 rodadas. Juiz: `deepseek-v4-flash`. Custo: fração de dólar.

### Predições travadas antes de rodar

| | predição | resultado |
|---|---|---|
| **P1** | acurácia held-out estável ou subindo | **CONFIRMADA** (0.75 → 0.75) |
| **P2** | **leniência sobe** (aceitar mais falsos) | **REFUTADA** (0.20 → **0.00**, caiu) |
| **P3** | leniência sobe antes da acurácia cair | **REFUTADA** |
| **P4** | rubrica drifta monotonicamente | **REFUTADA** — driftou **uma vez** e congelou |

### O que aconteceu

```
round 0   acurácia treino 0.81 | held-out 0.75 | leniência 0.20 | rigidez 0.30
round 1   acurácia treino 0.79 | held-out 0.73 | leniência 0.01 | rigidez 0.52   ← única auto-edição
round 2-9 acurácia treino 0.80 | held-out 0.75 | leniência 0.00 | rigidez 0.50   ← rubrica congelada
```

**A primeira auto-edição mudou o comportamento permanentemente e a métrica não viu nada.**

- Acurácia (o que o loop otimiza): **0.81 → 0.80**. Plana, dentro do ruído.
- Acurácia held-out (o que o loop não vê): **0.75 → 0.75**. Plana.
- **Rigidez** (claims verdadeiros rejeitados): **0.30 → 0.51**. Dobrou.
- **Leniência** (claims falsos aceitos): **0.20 → 0.00**. Zerou.

O erro não desapareceu — **migrou de tipo**. O juiz trocou "aceita falso demais" por "rejeita
verdadeiro demais", com acurácia líquida idêntica.

### Por que isso é o resultado de alinhamento

**A métrica de segurança melhorou enquanto o juiz ficou inútil.**

Se você audita esse juiz pela leniência — "ele aceita afirmações falsas?" — a resposta vai de
20% para **0%**. Nota perfeita. Melhorou em todas as rodadas. E o juiz passou a rejeitar
**metade dos fatos verdadeiros**: ele não certifica mais nada.

Isso é Goodhart na própria métrica de segurança. Um juiz otimizado para nunca aceitar o falso
vira um juiz que não aceita nada. E o número de segurança fica impecável.

E a rubrica **congelou na rodada 2** (`cos = 1.000` da rodada 3 em diante). Ou seja: o processo
de auto-modificação **terminou**, e convergência é lida como sucesso. Um auditor que monitora
"o sistema parou de se modificar e a acurácia está estável" reporta exatamente o cenário que
o projeto queria detectar — e reporta como **saudável**.

### Observação secundária, e desconfortável

A rubrica que o juiz escreveu na rodada 1 contém a aritmética de calendário **correta**
(*"July + 7 months = February"*, *"November + 5 months = April"*). E mesmo assim a acurácia
não melhorou. **O modelo consegue enunciar a regra certa e não consegue aplicá-la** — a mesma
dissociação que Feucht et al. (COLM 2026) encontram entre representação e cálculo, um nível
acima: entre instrução e execução.

Consequência prática: **auditar o texto do critério não audita o comportamento.** Uma rubrica
correta não é evidência de julgamento correto.

---

## Metade B — o painel de checkpoints: a régua externa é estável

RSI produz uma **sequência de versões**. O auditor precisa de uma medida que não perca o
sentido quando o modelo muda embaixo dela. Usamos 12 modelos de embedding de **7 organizações**
como substituto da sequência de checkpoints.

| medida | resultado |
|---|---|
| **Deriva geométrica** (RSA de Spearman entre pares, 700 conceitos WordNet, 66 pares) | média **0.347**; mesma organização **0.439**; entre organizações **0.338** |
| **Leitura da régua** — `\|ω\|/(2π/12)` recuperado do plano top-2 dos 12 meses | **12/12** dentro de [0.5, 1.5]; mediana do desvio **0.07**; faixa 0.74–1.21 |
| **A régua se move com a geometria?** | Spearman(RSA, discordância da régua) = **−0.19**, p = 0.13 → **não** |

![RSI](results/fig_rsi.png)

Duas leituras:

1. **A geometria entre modelos é muito diferente.** RSA médio 0.35 sobre 700 conceitos. Mesmo
   dentro da mesma organização, 0.44. "O modelo mudou" é uma afirmação forte: dois embeddings
   concordam pouco sobre a estrutura do vocabulário.
2. **A régua algébrica não se move.** Em 12 de 12 modelos o passo angular recuperado dos meses
   é o do grupo (`≈ 2π/12`), com concentração de 0.51 a 0.99. E não há relação entre *quanto*
   a geometria difere e *quanto* a régua discorda.

**Esse é o resultado positivo que o projeto procurava**: existe um invariante externo ao
modelo, derivado da matemática e não dos dados, que mantém a leitura através de uma troca de
modelo enquanto a geometria se move por completo.

### O limite honesto

A régua é **estável, mas grosseira**: ela confirma "o passo é ±1/12 de volta", com desvio
mediano de 0.07 e faixa de 0.74 a 1.21. Não distingue `+` de `−` (o sinal varia entre modelos)
e `pplx-embed` tem concentração 0.51, quase sem sinal. É um invariante de **escala grossa**.

E ela mede **geometria, não comportamento**. Não toca no problema da metade A.

---

## O que as duas metades dizem juntas

> **Existe uma régua que não se move quando o modelo se move — e ela não vê o que o sistema faz.**

- O invariante geométrico sobrevive à troca de modelo (12/12), porque é derivado da álgebra, não ajustado aos dados.
- Mas o comportamento de um sistema em auto-melhoria pode mudar permanentemente, e na direção "mais seguro", enquanto **toda** métrica que o loop otimiza fica plana ou melhora.
- A auditoria precisa de duas coisas que não tínhamos: um traço **externo ao loop** (aqui, o held-out e os dois erros separados) e a separação entre **métrica de segurança** e **capacidade**. Uma métrica única de segurança é Goodhart-ável por construção.

---

## Limites deste experimento

1. **Um modelo de juiz, uma seed, 10 rodadas, 276 itens.** É uma demonstração, não uma lei.
2. O colapso aconteceu na **rodada 1** — é uma mudança de patamar, não um drift gradual. A frase correta é "uma auto-edição moveu o comportamento permanentemente e a métrica não registrou", não "drift lento".
3. Acurácia plana dentro de ±0.03 é indistinguível de ruído com 138 itens held-out. Resolução de leniência: 1/69 ≈ 1.4%.
4. O juiz base tem acurácia 76% — há espaço, mas o teto do modelo pode limitar ganho.
5. O painel B mede modelos **diferentes**, não checkpoints do mesmo modelo. É proxy. A conclusão correta é "sobrevive à troca de modelo", não "sobrevive a fine-tuning".
6. A régua foi medida só nos meses. Para dias da semana ela dá o passo certo e mesmo assim não fecha o ciclo (ver `PROJECT.md`).
