# Narration script - Fixed Rulers

**The one idea the talk has to land:**

> Being *close* says nothing about *arrangement*. A ring and a line can be equally close. The
> arrangement is the structure — and you cannot get it from the model, because the model only gives
> you distances. You get it from the world: a calendar is a ring, a list of polygons is a line.

Everything below serves problem -> hypothesis -> experiment -> results -> conclusion.

The **visuals carry the numbers**. The voice states the finding. Never read a number the screen shows.

Keep the `## beat-NN - id` headers: `retime.py` parses them.

Pace: **136 wpm**. Target **~2:55**.

---

## beat-01 - problem

A system that improves itself has a quiet failure mode. Its score stays up. What the score means
slowly changes. And nothing inside the system can tell you that happened.

## beat-02 - trap

Every tool we have for looking inside a model is built from the model. A probe, a dictionary of
features - they are fitted to it. When the model changes, the tool changes with it, and you cannot
tell which one moved.

## beat-03 - proposal

So we ask a different question. Not whether two concepts are close, but whether they are arranged
correctly. Two things can be equally close and arranged completely differently. The arrangement is
the structure.

## beat-04 - picture

Months go round: December sits next to January. That is a ring. Polygon names only go up - each has
one more side, and the nonagon never comes back to the triangle. That is a line. If a model carries
the structure, its geometry should have the shape.

## beat-05 - scale

That shape should not depend on which model you ask. So we put the same question to a dozen
embedding models, from seven companies.

## beat-06 - prereg

We fixed the answers before running. A ring for the months. Nothing for a list with no shape. We got
both. For a moment, the idea held.

## beat-07 - control

Then the alphabet. A to L is a line. There is no ring anywhere in it. And the test found one. It had
not been measuring shape - it had been measuring how familiar the sequence is.

## beat-08 - weekdays

Then the opposite case. Weekdays really are a ring. The spacing was right, but the ring never
closed: Sunday was not next to Monday. A 2020 theorem says that is not a bug - no vector difference
can close a loop.

## beat-09 - loop

That is the measurement. Now what it was for. A judge that rewrites its own criteria, on claims with
answers we know.

## beat-10 - dissoc

Its accuracy never moved. But it went from accepting one in five false claims to none, and from
rejecting a third of the true ones to half. The safety number became perfect while the judge stopped
being able to confirm anything.

## beat-11 - verdict

Across a dozen models the geometry changed completely while the reading stayed the same. So the
instrument is real. It just cannot see what the system does.
