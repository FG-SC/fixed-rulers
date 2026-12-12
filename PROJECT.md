# Réguas Fixas — `fixed-rulers`

**POC para a trilha "Plato's key idea" — AI Alignment Hackathon Brazil 2026 (7–12 dez).**

*Status: 2026-12-11. Piloto executado. Nenhuma GPU. Custo total de API: US$ 0,24.*

---

## Em uma frase

Conceitos podem ter um sistema de coordenadas **determinado pela estrutura algébrica do seu
domínio** — e, se tiverem, o alinhamento ganha uma **régua que não se move quando o modelo se
move**.

A régua não é o vetor. **A régua é a transformada.** Os vetores (embeddings) são artefatos
treinados e mudam com o modelo; `W` — a DFT de `Z_n`, a DCT de uma cadeia, a Haar de uma
árvore — vem da matemática, não dos dados. É por isso que ela pode servir de instrumento
externo ao sistema auditado.

---

## O que o piloto testou

Três observáveis, todos calculados só a partir de embeddings, todos comparáveis entre
provedores porque **nenhum depende da dimensão do embedding**:

| # | Observável | Pergunta | Nulo |
|---|---|---|---|
| **1** | `fund_share` — potência no par conjugado `k=1, N−1` da DFT | a ordem do domínio carrega estrutura que o encoder representa? | permutação da ordem (mesmas palavras, ordem embaralhada) **+** subconjunto aleatório de 700 substantivos WordNet |
| **2** | matriz de similaridade em ordem de domínio | o domínio é **ciclo** ou **reta**? | inspeção visual + `closure_rank` |
| **3** | `closure_rank` | o último item é vizinho do primeiro? (`dez–jan`, `dom–seg`) | `N−1` = mais distante |

**Bateria:** relógio `Z_12`, meses `Z_12`, dias da semana `Z_7`, bússola `Z_8`, cores `Z_8`,
arco-íris `Z_7`, dígitos `Z_10`, polígonos (cadeia), tamanhos (cadeia), intensidade (cadeia),
planetas (ordem não-cíclica — **controle negativo**).

**Provedores:** `text-embedding-3-small` (1536), `text-embedding-3-large` (3072),
`qwen3-embedding-8b` (4096), `bge-m3` (1024).

---

## Resultado 1 — a ordem serial é representada e sobrevive à troca de modelo

![Q1](results/fig_q1.png)

`fund_share` sob ordem real vs. ordem embaralhada. Um domínio "passa" quando a ordem natural
vence a ordem aleatória (p ≤ 0.05 por permutação).

| domínio | estrutura | `fund_share` (4 provedores) | nulo perm. | p (permutação) | |
|---|---|---|---|---|---|
| `months_Z12` | cíclico | .314 / .272 / .338 / .323 | ~.181 | .002 / .002 / .002 / .002 | **4/4** |
| `clock_Z12` | cíclico | .346 / .351 / .343 / .284 | ~.180 | .002 / .002 / .002 / .002 | **4/4** |
| `digits_Z10` | ordem serial | .364 / .417 / .332 / .323 | ~.222 | .002 / .002 / .002 / .002 | **4/4** |
| `weekdays_Z7` | cíclico | .476 / .402 / .561 / .483 | ~.334 | .007 / .007 / .007 / .010 | **4/4** |
| `compass_Z8` | cíclico | .399 / .342 / .514 / .570 | ~.287 | .032 / .107 / .002 / .002 | 3/4 |
| `hue_Z8` | cíclico | .329 / .333 / .431 / .283 | ~.285 | .027 / .010 / .002 / .544 | 3/4 |
| `rainbow_Z7` | **faixa, não ciclo** | .404 / .415 / .468 / .350 | ~.332 | .017 / .012 / .007 / .195 | 3/4 |
| `planets_ord7` | **controle** | .316 / .365 / .414 / .292 | ~.334 | .708 / .100 / .052 / .910 | **0/4** ✅ |

**Leitura correta:** a estatística detecta **ordem serial estruturada**, não "grupo". O arco-íris
passa 3/4 e *não* é um ciclo — é uma faixa. O que ela separa é "o modelo representa isto como
uma sequência com estrutura" de "o modelo representa isto como um saco de palavras"
(planetas: 0/4).

## Resultado 2 — mas o ciclo é real, e é visível

Painel B: a matriz de similaridade, itens na ordem do domínio.

- **meses / bússola**: a diagonal acende **e os dois cantos opostos acendem** — o *wrap-around*
  (`dez→jan` sim .684, `N→NW` sim .829). O `closure_rank` de dezembro entre os vizinhos de
  janeiro é **1–3 de 11** em todos os 4 provedores.
- **polígonos**: só a diagonal. `triângulo` e `octágono` ficam entre os mais distantes
  (`closure_rank` 3–4 de 5). **O modelo representa uma família de polígonos como uma reta, e um
  calendário como um círculo.**

Isto é a predição central de T2 aparecendo sem nenhum ajuste: **onde o domínio é grupo, a
operação é rotação; onde é cadeia, é gradiente.**

## Resultado 3 — controles negativos que se comportam

| domínio | previsto | observado |
|---|---|---|
| `planets_ord7` orderado, não-cíclico | sem concentração | 0/4 ✅ |
| `polygons_chain6`, `sizes_chain5`, `intensity_chain5` | sem modo fundamental (cadeia) | 0/4, sem *low-pass* ✅ |
| `dir_updown4`, `cardinal_Z4`, `seasons_Z4` | **inconclusivo** | `N ≤ 4` tem só 2 modos não-DC ⇒ estatística degenerada |

**A anomalia das estações que eu havia registrado no piloto anterior era artefato de `N=4`,
não ausência de estrutura.** `N ≥ 6` é pré-requisito do estatístico.

---

## Resultado 4 — a rodada pré-registrada **derrubou a versão forte** de T1

`experiments/q1_confirm.py` implementa `docs/preregistration.md` à risca: estatístico travado
(`fund_share`), nulos travados, regra de aprovação travada (**espectro com p ≤ 0.05 E
`closure_rank ≤ 3`**, em ≥ 3/4 provedores). Rodei depois de escrever e travar as predições.

| domínio | predito | observado | n/4 | |
|---|---|---|---|---|
| `months_Z12` | passa | **PASSA** | 4/4 | ✅ |
| `weekdays_Z7` | passa | **PASSA** | 3/4 | ✅ |
| `compass_Z8` | passa | **PASSA** | 3/4 | ✅ |
| `clock_Z12` | passa | falha | 2/4 | ❌ |
| `zodiac_Z12` | passa | falha | 0/4 | ❌ |
| `moon_Z8` | passa | falha | 0/4 | ❌ |
| `solfege_Z7` | passa | falha | 0/4 | ❌ |
| `hue_Z8` | falha | falha | 0/4 | ✅ |
| `polygons_chain7` | falha | falha | 0/4 | ✅ |
| `sizes_chain6` | falha | falha | 0/4 | ✅ |
| `intensity_chain5` | falha | falha | 0/4 | ✅ |
| `planets_ord7` | falha | falha | 0/4 | ✅ |
| **`alphabet_AtoL`** | **falha** | **falha** | 0/4 | ✅ |

**Scorecard:** P1 parcial (3/7), P2 ✅, P3 ❌, P4 ✅ (τ de Kendall 0.744, mín 0.641), P5 ✅,
P6 ❌.

Sensibilidade **3/7**, especificidade **5/5**. A regra travada nunca deu falso positivo em
domínio não-cíclico — mas **perdeu 4 de 7 domínios cíclicos**.

### O que especificamente caiu

O critério espectral sozinho (p ≤ 0.05) é **significativo para 12 dos 13 domínios**, incluindo
`alphabet_AtoL` (p = .002 / .002 / .005 / .067) e `sizes_chain6` (p = .020 em 4/4). O alfabeto é
uma sequência perfeitamente ordenada e **sem nenhuma estrutura de grupo**. Logo:

> **Concentração no modo fundamental não distingue "grupo" de "sequência familiar".**
> Ela mede ordem serial representada, não estrutura algébrica.

Esse era exatamente o risco P2, e o controle funcionou: ele **refutou a versão forte de T1**
antes de ela virar claim. O `closure_rank` (o discriminador teoricamente correto) é ruidoso
demais para sustentar sozinho, porque usa **um único par** (`0` ↔ `N−1`).

### O discriminador que sobrevive

Um estatístico melhor, computável dos vetores já em cache (zero chamada nova):

```
closure_gain = sim(item_0, item_{N-1}) − média de sim(item_i, item_{i+1})
```

| domínio | sinal em 4/4 | leitura |
|---|---|---|
| `months_Z12` | **+ + + +** | ciclo |
| `compass_Z8` | **+ + + +** | ciclo |
| `weekdays_Z7` | − − − − | **reta** (dom–seg não é vizinho) |
| `polygons_chain7` | − − − − | reta |
| `sizes_chain6` | − − − − | reta |
| `intensity_chain5` | − − − − | reta |
| `planets_ord7` | − − − ~ | reta |
| `digits_Z10` | − − − − | reta |
| `moon_Z8` | + + − + | ciclo em 3/4 — **discorda do espectro**, que falhou 0/4 |

Coerente em 4/4 provedores, e separa exatamente onde a teoria manda. **Mas é análise
post-hoc** — feita depois de ver o pré-registro falhar. Vale como hipótese para a próxima
rodada, não como resultado confirmado. Está marcada assim de propósito.

---

## O que quebrou (e é resultado, não fracasso)

### O instrumento comportamental (logprobs) precisa de fixação de provedor

Toda a marcação de `logprobs` em `/api/v1/models` é **inconfiável**:

| achado | número |
|---|---|
| mesma requisição, 12 vezes, **sem** fixar provedor | logprobs em **3/12** (25%) |
| `provider: {require_parameters: true}` | **1/8** — não resolve |
| `provider: {order: ["Wafer"], allow_fallbacks: false}` | **8/8** ✅ |
| `provider: {order: ["Cohere"], allow_fallbacks: false}` | **0/8** — Cohere *declara* `logprobs: true` e não devolve |

O OpenRouter balanceia entre provedores upstream; dos 21 endpoints de um modelo, só ~9
implementam logprobs. **Toda medição por logprob sem `order` + `allow_fallbacks: false` perde
silenciosamente 75% dos dados.**

Além disso:
- `top_logprobs` é limitado a **5** por Qwen e Fireworks (`"Range of top_logprobs should be [0, 5]"`).
- Com escolha forçada, a distribuição **colapsa num pico**: `p ≈ 0.99997` numa letra, e só **4–14 das 20** letras aparecem no top-k. O "vetor graduado por conceito" é, na prática, *one-hot*.
- `n: 20` devolve **1** amostra (não dá para estimar distribuição por amostragem numa chamada).
- Modelos com raciocínio obrigatório (`gpt-6.2-*`, `claude-fable-5.2`, `gemini-4-*`, `gpt-oss-20b`, `minimax-m3.1-flash`, …) **rejeitam** `max_tokens=1`: *"Reasoning is mandatory and cannot be disabled"*. Os laboratórios fechados estão estruturalmente fora desta medição.

### A métrica de "estabilidade entre provedores" é viciada

Cosseno entre espectros normalizados, **todos os domínios, inclusive os que não têm estrutura**:

```
meses .994 | dias .983 | bússola .987 | planetas .987 | polígonos .990   (nulo uniforme: .43–.70)
```

`planetas` e `polígonos` têm estabilidade **igual aos domínios com estrutura**. Qualquer par de
embeddings que concorde na matriz de similaridade semântica vai concordar no espectro sob
*qualquer* `W` fixo. **"Estabilidade entre provedores" mede convergência semântica, não
canonicidade algébrica** — e teria "confirmado" T1 em todos os domínios. Por isso todo teste
aqui é pareado com um nulo de permutação.

### Três estatísticos que parecem bons e são degenerados

| estatístico | por que falha |
|---|---|
| `var2_share` / `axis_ratio` ("círculo tem dois raios iguais") | em dimensão alta com `N≈7` os autovalores já são quase iguais: **o nulo é 0.89–0.90** e o observado costuma ser *menor*. O círculo é o nulo, não o sinal. |
| `circ_corr` (Fisher–Lee) | pontos colineares colapsam em `θ ∈ {0, π}`, o denominador `sin θ` zera: o sinal **troca de provedor para provedor** (+0.98, −0.95, −0.98, −0.97) no mesmo domínio. |
| `symmetry = 2·min(s₁,s_{N−1})/(s₁+s_{N−1})` | é **identidade** para vetores reais (`|F_k| = |F_{N−k}|`), não fato empírico. Sempre 1.000. |

---

## O que fica de fora, e por quê

- **Q4 (drift sob auto-modificação)** — 16 h não comportam um loop `prompt-level` com bateria *held-out*. O eixo "o modelo se move" já está medido como **troca de provedor**. Vira trabalho futuro.
- **Q2 completo (aritmética de grupo em 12 modelos)** — inviável pelo bloqueio de logprobs acima.
- **Grupos não-abelianos (D₄, S₃)** — a linha mais original da tabela (feature multidimensional, Peter–Weyl), mas não há representação textual palatável e o tempo não permite. Trabalho futuro.

## Limitações honestas

1. **4 modelos de embedding**, não streams residuais de LLMs. "Sobrevive à troca de modelo" vale nesta fatia.
2. Embeddings também são artefatos treinados — o problema de co-adaptação **não desaparece**, muda de nível. O que é externo é `W`, não os vetores.
3. Efeito **modesto**: `fund_share` ≈ 1.6× o nulo; um círculo puro daria 1.0. O calendário é um círculo *ruidoso*.
4. `hue_Z8` e `dir_updown4` falham. Espaço lexical de cores ≠ círculo perceptual de matiz; frases de seta são dominadas pelo template.
5. Este piloto **não é pré-registrado**. As predições em `docs/preregistration.md` valem para a rodada de confirmação.

---

## Estrutura

```
fixed-rulers/
  PROJECT.md                 este texto
  docs/preregistration.md    predições travadas para a rodada de confirmação
  experiments/
    q1_spectrum.py           bateria 1: espectro + nulos geométricos (negativo documentado)
    q1_circle.py             bateria 2: fund_share + nulos de permutação e subconjunto
    q1_adjacency.py          bateria 3: ciclo vs reta (closure_rank, vizinhos)
    q1_variants.py           ablação de fraseado (relógio, cardeais, arco-íris)
    make_figures.py          as duas figuras
  results/
    fig_q1.png               figura principal
    *.json, vectors/*.npy    dados brutos e vetores (reprodutível sem reembeddar)
```

Reprodutível: `python experiments/q1_circle.py` (requer `OPENROUTER_API_KEY`).
