# Pré-registro — rodada de confirmação

**Escrito em 2026-12-11, depois do piloto, antes da rodada de confirmação.**
O piloto (`PROJECT.md`, Resultados 1–3) não é pré-registrado — é exploratório, e várias
estatísticas foram descartadas ao longo dele. Este documento trava as predições da rodada
seguinte **antes** de qualquer chamada paga, para que o resultado seja interpretável.

A regra: se uma predição abaixo falhar, ela é reportada como falha. Não se troca o
estatístico depois de ver o dado.

---

## 0. Escopo do que está sendo testado

| Afirmação | O que exatamente se testa | Como se falsifica |
|---|---|---|
| **T1 — canonicidade** | a transformada `W` derivada do tipo algébrico do domínio põe potência nos modos que o tipo prevê | `fund_share` não supera o nulo de permutação em ≥ 3/4 provedores |
| **T2 — aritmética** | domínio de grupo admite operação de translação; cadeia não | o fecho do ciclo (`closure_rank`) não separa grupo de cadeia |
| **T3 — fixidez** | a assinatura não depende do modelo | o ranking de domínios por `fund_share` não tem τ de Kendall alto entre provedores |

**Fora de escopo por decisão explícita:** Q4 (drift), Q2 completo (logprobs em 12 modelos),
grupos não-abelianos. Ver `PROJECT.md`.

---

## 1. Bateria travada

> **Emenda 1 — 2026-12-11, antes de qualquer chamada da rodada de confirmação.**
> `phone_keys_ring` foi substituído por `moon_Z8` (fases da lua): o primeiro não tem
> representação textual limpa — "tecla 1 do telefone" não é o nome de um conceito. A
> substituição preserva o alvo (`Z_8` inequívoco, N ≥ 6) e foi feita sem olhar nenhum
> dado da rodada de confirmação.

**Domínios e o que se espera de cada um** (N ≥ 6 obrigatório — `N ≤ 4` tem só 2 modos não-DC
e a estatística é degenerada):

| domínio | N | tipo | predição |
|---|---|---|---|
| `clock_Z12` (horas) | 12 | `Z_12` | passa; `closure_rank` ≤ 3 |
| `months_Z12` | 12 | `Z_12` | passa; `closure_rank` ≤ 3 |
| `zodiac_Z12` | 12 | `Z_12` | passa *(novo — nunca testado)* |
| `weekdays_Z7` | 7 | `Z_7` | passa; `closure_rank` ≤ 3 |
| `compass_Z8` | 8 | `Z_8` | passa *(3/4 no piloto)* |
| `hue_Z8` | 8 | `Z_8` | **falha esperada**: lexical ≠ perceptual |
| `solfège_Z7` (dó…si) | 7 | `Z_7` | passa *(novo)* |
| `moon_Z8` (fases da lua) | 8 | `Z_8` | passa *(novo)* |
| `polygons_chain7` | 7 | cadeia | **não passa**; `closure_rank` ≥ N−2 |
| `sizes_chain6` | 6 | cadeia | **não passa** |
| `intensity_chain5` | 5 | cadeia | **não passa** |
| `planets_ord7` | 7 | ordem s/ grupo | **não passa** — controle negativo |
| `alphabet_AtoL` | 12 | ordem s/ grupo | **não passa** — controle negativo *(novo)* |

`alphabet_AtoL` é o controle mais importante que falta: o alfabeto é uma sequência
perfeitamente ordenada e **sem** estrutura de grupo. Se ele passar, o teste está medindo
"sequência conhecida" e não "estrutura algébrica" — e T1 cai.

**Provedores:** os mesmos 4 + `text-embedding-3-*` de outro provedor se disponível.
Mínimo para publicar: 4.

---

## 2. Estatístico travado

```
X  = embeddings do domínio (N x d), centrado na média
s  = |FFT(X)|^2 somado sobre d, descartado o modo DC, normalizado
fund_share = (s_1 + s_{N-1}) / sum(s)
```

Testes, ambos obrigatórios:

1. **Nulo de permutação** — 400 reordenações das mesmas palavras. p = P(perm ≥ obs).
2. **Nulo de subconjunto** — 400 subconjuntos aleatórios de N do pool WordNet (700).
3. **`closure_rank`** — posição (1 = mais próximo) do item `N−1` entre os mais similares ao item `0`.

**Critério de "passa":** `p_perm ≤ 0.05` **e** `closure_rank ≤ 3` no mesmo provedor; conta-se
`passa` se ≥ 3 de 4 provedores.

**Estatísticos proibidos** (degenerados — ver `PROJECT.md`): `var2_share`, `axis_ratio`,
`circ_corr`, `symmetry`. Não entram na rodada de confirmação.

---

## 3. Predições falsificáveis, numeradas

- **P1.** `clock_Z12`, `months_Z12`, `weekdays_Z7` passam em **4/4** provedores.
  *Falha se* algum ficar ≤ 2/4.
- **P2.** `alphabet_AtoL` e `planets_ord7` **não** passam em ≥ 3/4.
  *Se `alphabet` passar*, T1 está confundida e o projeto reporta isso como resultado negativo.
- **P3.** `closure_rank` **separa** grupo de não-grupo: média do rank normalizado
  (`1 − (rank−1)/(N−2)`) dos domínios cíclicos > 0.5, dos controles < 0.5, com separação
  de ≥ 0.25. *Cuidado:* no piloto isto foi **direcional mas ruidoso** (`weekdays` variou
  2/6 a 4/6 entre provedores). Se P3 falhar, a parte de ciclicidade cai e sobra só "ordem
  serial é representada" — que é o Resultado 1, mais fraco.
- **P4 (T3).** O ranking dos domínios por `fund_share` tem **τ de Kendall ≥ 0.6** entre
  todos os pares de provedores. *No piloto o cosseno foi ~0.99, então esta predição é
  quase certa — e por isso é a menos informativa. Está registrada porque é a que a
  literatura chama de convergência, e não custa nada.*
- **P5.** `hue_Z8` falha. *Se passar em 4/4*, o argumento de que o espaço lexical de cores
  não é o círculo perceptual está errado, e a ablação de fraseado perde a explicação.
- **P6.** `solfège_Z7` e `phone_keys_ring` passam. São os dois domínios novos onde o tipo
  é inequívoco. *Se falharem*, a bateria tem um problema de construção, não a tese.

---

## 4. O que conta como morte

| resultado | consequência |
|---|---|
| P1 falha | T1 não se sustenta; reportar como negativo com a bateria intacta |
| P2 falha (`alphabet` passa) | o teste mede familiaridade de sequência, não álgebra; T1 morre |
| P3 falha | sobra "ordem serial é representada em todos os provedores"; ciclicidade sai do claim |
| só P4 se confirma | não há resultado — estabilidade era o viciado já documentado |

**Compromisso:** qualquer um destes é publicável como resultado negativo, porque as predições
estão travadas acima e o piloto está separado no `PROJECT.md`.

---

## 5. Custo e orçamento

| item | estimativa |
|---|---|
| 13 domínios × 4 provedores × ~10 itens | ~520 textos ⇒ < US$ 0,10 |
| pool WordNet 700 × 4 provedores (cacheado em `results/vectors/`) | ~US$ 0,05 |
| **total** | **< US$ 0,25** |

Teto rígido: **US$ 2,00**. Acima disso, parar e reportar.
