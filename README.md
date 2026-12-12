# Fixed Rulers

**An algebraic invariant constrains representation — but it cannot audit behaviour.**

AI Alignment Hackathon in Brazil 2026 · Track: *Plato's Key Idea*

[**2-page paper**](paper/submission/short.pdf) · [**3-minute animation**](presentation/index.html) · [**Prior art**](docs/prior-art.md) · [**RSI findings**](docs/rsi-audit.md)

---

## The idea in one line

An audit instrument for a self-improving system must live *outside* it, or the instrument moves
with the object it measures. So we build a ruler from the **algebra of a concept domain** — the
DFT for a cyclic group, the DCT-II for a chain — rather than from data, and then we test it.

## What we found

**The ruler is real.** Applying the same transform to the 12 months recovers an angular step of
`|ω|/(2π/12) ≈ 1` in **12 of 12** embedding models from 7 organizations — while representational
similarity between those same models is only `ρ = 0.35`. An invariant derived from mathematics keeps
its value across a complete change of representational geometry, and its disagreement is
uncorrelated with how different two models are (Spearman −0.19, p = 0.13).

**The ruler is blind.** A judge that rewrites its own criteria keeps accuracy flat — `0.81 → 0.80`
over 10 rounds, `0.75 → 0.75` held-out — while **leniency falls 20% → 0%** and **strictness rises
30% → 51%**. The safety metric improves to a perfect score while the judge becomes unable to affirm
half the true claims. Its rubric freezes after a single edit. Goodhart on the safety metric itself.

**And it is not even specific to algebra.** Two pre-registered controls: the alphabet A–L, a plain
ordered chain with no group structure, *fires* our spectral statistic (`p = 0.002`, 3/4 models);
weekdays, a genuine `Z₇`, *never close* — a miss that a 2020 impossibility theorem predicts, because
no vector difference can carry a relation of finite order.

![Main result](results/fig_q1.png)

[![The animation](presentation/stills/03-control.png)](presentation/index.html)

*The 3-minute animation is a single HTML file — [open it](presentation/index.html) (arrow keys step
beat to beat, space plays). Stills in [`presentation/stills/`](presentation/stills/), narration
timings in [`presentation/narration.md`](presentation/narration.md).*

## Why this matters for RSI

Recursive self-improvement has one characteristic failure: **performance holds while meaning
moves**. Auditing that needs a trace the system cannot reach. Our two halves split cleanly:

- an algebraic invariant is a valid **representation**-level ruler — it survives model change;
- it is a poor **behavioural** auditor — it reads the coordinate system, not the computation.

A model can carry a perfect circle for months and still compute the answer with a decimal Fourier
code, erring on wrap-arounds ([Feucht et al., COLM 2026](https://arxiv.org/abs/2605.01148)). A ruler
that certifies coordinates while the algorithm drifts is the failure mode it was built to prevent.
The practical consequence: an RSI auditor needs an **external trace of behaviour**, and a single
safety metric is Goodhart-able by construction.

## Reproduce

```bash
export OPENROUTER_API_KEY=...        # embeddings + chat, no GPU, total spend under US$1

python experiments/q1_circle.py      # the ruler, with permutation and word-set nulls
python experiments/q1_confirm.py     # the pre-registered confirmation round
python experiments/rsi_loop.py       # the self-improvement loop
python experiments/rsi_checkpoints.py# does the ruler survive a change of model
python experiments/q2_dynamics.py    # is there a generator behind a concept family
```

Every figure and number in the paper comes from a script in [`experiments/`](experiments/).
Embeddings are cached locally in `results/vectors/` (gitignored — a few hundred MB), so once
populated most analyses re-run at zero API cost.

## What was already published (we do not re-claim it)

The theory that a domain's algebra fixes a canonical basis is **2026 work**: translation symmetry in
co-occurrence yields Fourier geometry in word and text embeddings ([Karkada et al., ICML 2026](https://arxiv.org/abs/2602.15029)),
generalised to arbitrary finite groups ([Storan et al., 2026](https://arxiv.org/abs/2610.00647)).
Our contribution is the *stress test* in the API-embedding regime: pre-registered controls, the two
counterexamples above, a 12-model category audit, and the dissociation between representation-level
invariance and behavioural drift. Full accounting, including citations we could not verify, in
[`docs/prior-art.md`](docs/prior-art.md).

## Layout

```
paper/submission/short.tex   the 2-page AIAF submission (compiles with pdflatex)
presentation/index.html      the 3-minute animation: one page, SVG frames from one time value
presentation/narration.md    the script with exact cue times
experiments/                 every experiment, each regenerating its numbers
results/                     JSON results, cached vectors, figures
docs/                        theory, pre-registration, prior art, RSI findings
```

## Limitations, stated plainly

The ruler is stable but coarse: it fixes the step to `±1/N` of a turn, does not resolve its sign,
and one model reaches concentration only `0.51`. The checkpoint panel compares **different models**,
not checkpoints of one — it supports "survives a change of model", not "survives fine-tuning". The
loop is one judge, one seed, 276 items, and its collapse is a step change at round 1, not gradual
drift. Embeds are prompt-template sensitive; we ablate it and report the three sign flips.

*The ruler measures. It does not save.*
