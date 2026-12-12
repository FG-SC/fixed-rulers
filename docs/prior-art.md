# Prior art — o que já foi feito, e o que sobra

*Levantamento em 2026-12-11, dois agentes de pesquisa + verificação de venue. Status: a versão
forte da tese **já está publicada**. Este documento existe para não repetirmos 2026.*

---

## 1. O veredito, sem rodeios

A afirmação central do projeto original —

> "a estrutura algébrica do domínio determina uma base canônica, e isso aparece nas
> representações aprendidas"

— **foi feita e fundamentada em 2026**, de forma mais geral do que a nossa:

| trabalho | o que estabelece | venue |
|---|---|---|
| **Karkada, Korchinski, Nava, Wyart, Bahri** — *Symmetry in language statistics shapes the geometry of model representations* | Se a co-ocorrência depende só da distância num reticulado semântico latente (simetria de translação), as coordenadas PCA do embedding são `√λ_k(cos kx_i, sin kx_i)` — **modos de Fourier, nos embeddings**. Fronteira periódica → círculo (meses); fronteira aberta → curva 1-D aberta (anos históricos). Validado em word2vec, EmbeddingGemma e Gemma-2-2B. | **ICML 2026**, PMLR 306:56137–56172 · [arXiv:2602.15029](https://arxiv.org/abs/2602.15029) |
| **Storan, Tolias, Miolane** — *Group-Invariant Statistics Determine Embedding Geometry: Harmonic Analysis of Representations…* | Teorema geral: se as estatísticas forem invariantes sob um grupo finito/compacto `G`, os embeddings **são** elementos de matriz das irreps de `G`. Fazem exatamente uma estatística de energia em planos de Fourier nos embeddings de meses ("purity" 0.99/0.86 para k=1). Walsh `Z₂³` para analogias, `D₁₂` para acordes, `SO(3)` para o céu. | preprint arXiv:2610.00647 (v2, 7 dez 2026, em revisão) |
| **Nava & Wyart** | árvores WordNet → autovetores tipo wavelet (grosseiro→fino) | NeurIPS 2026 |
| **Modell, Rubin-Delanchy, Whiteley** — *The Origins of Representation Manifolds in LLMs* | **text-embedding-3-large** (API!) para nomes de cores e datas: topologia de laço ≠ reta, via hipótese de homeomorfismo | arXiv:2505.18235 (2025) |
| **Prieto, Stevinson, Barsbey, Birdal, Mediano** | autoencoders bag-of-words reproduzem o círculo dos meses **só da covariância de co-ocorrência** | ICLR 2026 · arXiv:2603.09972 |

**Consequência:** nosso resultado positivo (meses = ciclo) é replicação, não descoberta. E o
eixo teórico "álgebra → base canônica" — incluindo a coluna de árvore/Haar — está ocupado.
Argumentar isso em sábado é entregar trabalho de 2026 de novo.

---

## 2. O que a literatura nos dá de graça: o teste certo

Karkada et al. derivam a geometria das **estatísticas do corpus**, não da álgebra. Então a
pergunta que eles *deixam aberta* é melhor que a nossa tese:

> **A álgebra do domínio é necessária e suficiente para a geometria de Fourier no embedding?**

E nós já temos as duas respostas negativas, com controle pré-registrado:

**(a) NÃO É SUFICIENTE.** O alfabeto A–L é uma cadeia pura, sem estrutura de grupo, e dá
`fund_share` significativo em 3/4 provedores (p = .002 / .002 / .005 / .067).

**(b) NÃO É NECESSÁRIA.** Dias da semana são um `Z₇` genuíno e **não fecham** o ciclo em
nenhum provedor (`closure_gain` negativo em 4/4).

E o (b) não é anomalia: é **teorema**.

- **Dai (2020)**, *Word2vec Conjecture and A Limitative Result*, [arXiv:2010.12719](https://arxiv.org/abs/2010.12719): relações com ordem finita (dia da semana `Z₇`, meses `Z₁₂`, horas `Z₂₄` — os exemplos são dele) **não podem** ser representadas por diferenças de vetores sobre corpos de característica 0. Um passo aditivo tem ordem infinita; nenhum vetor fecha um ciclo. **O objeto correto é uma matriz ortogonal, não um offset.**
- **Feucht et al. (COLM 2026)**, *Arithmetic in the Wild*, [arXiv:2605.01148](https://arxiv.org/abs/2605.01148): no Llama-3.1-8B os **embeddings de token dos dias são ruidosos e não canônicos** ("Wednesday is most aligned with the number 17"; precisam de offsets ad-hoc). Ou seja: o negativo dos dias da semana já foi observado, do lado dos embeddings, dentro do modelo onde o círculo de *ativação* existe.
- E o achado principal deles: **estrutura na representação não implica estrutura no cálculo.** O Llama representa meses circularmente mas calcula com um código Fourier **decimal** (períodos 2,5,10,20,50,100) na camada 18, e erra justamente nas voltas.

Isso transforma o nosso negativo em **predição confirmada** — muito mais forte que "achamos
um resultado estranho".

---

## 3. Linear combination / dinâmica: por que o nosso teste estava fadado

| pergunta | quem já respondeu | o que diz |
|---|---|---|
| soma de vetores compõe significado? | **Mitchell & Lapata** ACL 2008 · Cognitive Science 34(8) 2010 · **Blacoe & Lapata** EMNLP 2012 | adição é baseline forte e semanticamente fraca; multiplicação ganha por pouco; composição "esperta" compra quase nada |
| e em **embeddings de API modernos**? | **Nagar, Rawal, Dhanania & Tan**, Findings ACL 2025 | regressão linear (ridge) é o melhor compositor; **adição quase tão boa** quanto qualquer outro modelo |
| aritmética de analogia é composição? | **Levy & Goldberg** CoNLL 2014 · **Linzen** RepEval 2016 · **Rogers et al.** *SEM 2017 · **Fournier, Dupoux & Dunbar** CoNLL 2020 ([arXiv:2010.03446](https://arxiv.org/abs/2010.03446)) | não: o termo dominante do 3CosAdd é **similaridade dentro do par**, não o offset. Analogia é regularidade estatística, não álgebra |
| um operador único leva um conceito no seguinte? | **Ethayarajh** EMNLP 2019 (rotação ortogonal rei→rainha) · **RotatE** ICLR 2019 (relação = rotação) · **Hernandez et al.** ICLR 2024 (operador afim em ativações) | sim, e é velho — mas **fora** de famílias cíclicas explícitas e em ativações |
| famílias ordenadas têm passo constante? | **Cacioli** arXiv:2603.20642 (lei de Weber, 96 células) · **Opitz & Michail** arXiv:2609.20821 · **Deng et al.** arXiv:2509.05691 | **não**: a geometria numérica é log-compressiva; nunca preferem reta; em text embedders a similaridade é dominada por semelhança **de string** |
| fluxo/campo vetorial sobre espaço de conceitos? | **Koopman ICDM 2025** (drift semântico como sistema dinâmico) · **Karkada et al. NeurIPS 2025** (dinâmica de treino em forma fechada) | existe para **tempo** e **treino**. Para uma família de conceitos estática: **nada publicado** |

**Conclusão sobre a sua ideia de combinações lineares:** o teste que eu rodei estava
teoricamente condenado, e a literatura explica por quê. Por Dai (2020), **nenhum offset
fecha um ciclo**; por Fournier et al., **sucesso de analogia é similaridade de par**, não
composição. O objeto certo é **uma rotação `R` com `R^N ≈ I`**.

E rodando isso corretamente, sai o nosso melhor resultado positivo:

```
meses  : ω/(2π/12) = -1.04, 1.21, 1.03, 0.92   4/4 provedores, z = 3.9-5.1
relógio: ω/(2π/12) =  1.05, -0.99, -1.05, 0.75  4/4 provedores, z = 3.4-4.5
dias   : ω/(2π/7)  =  0.99, 0.95, 0.90, 0.88   4/4 consistentes, z = 2.0-2.7
```

Um único passo angular, **exatamente igual ao período do grupo**. Mas: é corolário de
Karkada/Storan, então é replicação. O que salva é que **os dias da semana têm o passo certo
e mesmo assim não fecham** — o que exige uma explicação que a teoria atual não dá.

---

## 4. O que sobra como contribuição nossa

| contribuição | por que não é repetição |
|---|---|
| **O controle do alfabeto** | Storan usa só um baseline de direção aleatória. Nós mostramos que uma estatística espectral de Fourier **dispara numa cadeia sem grupo**. É um resultado de *métodos*: a estatística não é específica de estrutura algébrica. Ninguém publicou esse controle. |
| **O negativo dos dias da semana em embeddings de API** | Confirma Dai (2020) e a Appendix E de Feucht et al. (2026) **fora do modelo**, no regime acessível por API. É "predição confirmada de teorema", não anomalia. |
| **Auditoria de categoria: 12 modelos, 7 organizações** | Nenhum dos 12 tem `north` e `south` antipodais (cos médio **+0,74**; ada-002 em +0,91). Nenhuma publicação usa qwen3-embedding-8b nem bge-m3; bússola e nomes de polígonos não foram estudados. |
| **Fixação de provedor no OpenRouter** | `logprobs` presente em 3/12 requisições não fixadas; 8/8 com `order`+`allow_fallbacks:false`; Cohere **declara** suporte e devolve zero. Perda silenciosa de 75% dos dados. |
| **A lavagem de fraseado** | Ranjan (*SEM 2026) diz que palavra nua é degenerada; medimos: templating **piora** a separação geométrica (cos opostos 0.585→0.781, anisotropia 0.40→0.52) e reduz o sinal de ciclo. Ou seja, o regime nu é o **melhor** para geometria — mas o resultado é sensível a template (3 inversões de sinal). |
| **Reconciliação círculo vs espiral** | Meses/relógio = círculo fechado 3/4; bússola = círculo 4/4; polígonos/tamanhos = espiral ou ambíguo. Encaixa na previsão de Karkada de **condição de fronteira** (estatística periódica vs aberta) em vez de tipo algébrico. |

---

## 5. O que fazer com isso até sábado

**Não** apresentar "a álgebra do domínio determina a base" — é 2026 já publicado.

**Apresentar**: um *stress test* da teoria de 2026 no regime de embeddings de API, com dois
contraexemplos pré-registrados, um deles garantido por teorema.

Título de trabalho:
> **Does domain algebra survive the embedding endpoint? Two counterexamples.**

Narrativa de 3 minutos: a teoria de 2026 diz "estatística de translação → Fourier". Testamos.
Os meses obedecem (rotação de período exato, 4/4 modelos). Mas **o alfabeto obedece sem ser
grupo** e **os dias da semana não obedecem sendo grupo** — e um teorema de 2020 previa
exatamente isso. A álgebra não é necessária nem suficiente; o que manda é a estatística.

**Experimento de confronto que ainda vale rodar** (é o único que transformaria o negativo em
confirmação da teoria em vez de contraexemplo solto): calcular a invariância de translação
das estatísticas de co-ocorrência de **meses vs dias da semana** num corpus, e verificar se a
assimetria (segunda-sexta como semana de trabalho) prevê o negativo. Se previr, o nosso
anomalia vira um acerto da teoria.

---

## 6. Citações que eu **não** consegui verificar

Registradas para não serem usadas às cegas:

- **Fournier & Dunbar (2021)**, *Paraphrases do not explain word analogies*, arXiv:2102.11749 — só metadados, conteúdo não lido.
- **Nava & Wyart, NeurIPS 2026** (árvores → wavelets) — citado por um dos agentes, não verificado por mim.
- **Koopman ICDM 2025** (Mishra et al.) — abstract via índice; IEEE Xplore devolveu HTTP 202, corpo não lido.
- Patentes **US10860796B2** / **US20180373694A1** ("vector representation of linearly progressing entities", citando dias/meses/horas) — prior art de engenharia, não peer-reviewed.
- Um item Zenodo (Gupta 2026, DOI 10.5281/zenodo.22987454) sobre operadores de relação — sem venue, sem peer-review, **não citar**.
