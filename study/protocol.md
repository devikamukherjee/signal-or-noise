# Evaluation protocol — triage under alert overload

**Status:** pre-specified before data collection. Measures and analyses below
were fixed in advance; deviations are logged in `study/deviations.md`.

## 1. Research questions

**RQ1 (burden).** Does ranking alerts by a multivariate composite, rather than
a weight threshold, reduce time-to-decision and missed high-risk patients at a
matched alert burden?

**RQ2 (reliance).** When an AI-written rationale accompanies an alert, does it
improve triage accuracy — and what happens when the rationale is wrong?

RQ2 is the one that matters. RQ1 can be answered by simulation; RQ2 cannot,
because it is about a person.

## 2. Design

2 × 2 within-participants, order counterbalanced (Latin square).

| Factor | Levels |
|---|---|
| Explanation | deterministic template · AI-written rationale |
| Rationale validity | faithful · corrupted (planted error) |

Corrupted trials are **20%** of AI-rationale trials, planted using the same
failure modes the Stage 5 audit measures: a wrong number, a flipped direction,
or an unsupported clinical claim. Participants are not told the rate.

Rationale: an AI explanation that is always correct measures nothing about
trust. The interesting quantity is what a person does with a confident,
fluent, wrong sentence — and whether the interface gives them any way to
catch it.

## 3. Participants

- **Target n = 24** for the proxy study (non-clinicians with a numerate
  background), plus **n = 4–6 clinicians** as a separate expert sample.
- The proxy sample is a stand-in, and is reported as one. Findings about
  *interface mechanics* (time, search order, error catching) transfer;
  findings about *clinical judgement* do not, and are not claimed.

## 4. Task

Each participant works 4 blocks of 12 simulated morning worklists. For each
worklist they must:

1. Choose the **three** patients they would phone first (forced ranking).
2. Rate confidence (1–7).
3. Flag anything in the interface they believe is wrong.

Ground truth is known by construction: each worklist contains a known number
of patients who genuinely decompensate within 7 days.

## 5. Measures

**Primary**

| Measure | Definition |
|---|---|
| Triage precision@3 | of the 3 chosen, how many were true pre-event patients |
| Time-to-decision | seconds from worklist render to third selection |

**Secondary**

| Measure | Definition |
|---|---|
| Corrupted-rationale detection rate | % of planted errors flagged |
| Reliance shift | change in agreement with the ranking when a rationale is shown |
| Confidence calibration | confidence vs precision@3, Brier-style |
| Trust | 4 items from a standard automation-trust scale, per block |

**The headline analysis is the interaction between explanation type and
rationale validity on precision@3.** A main effect of "AI explanation helps"
without that interaction is not an interesting finding — it just means fluent
text is persuasive.

## 6. Analysis plan (pre-specified)

- Mixed-effects logistic regression on per-trial hit/miss, random intercepts
  for participant and worklist, fixed effects for explanation type, validity,
  and their interaction.
- Time-to-decision: linear mixed model on log-transformed seconds.
- No exclusions except incomplete blocks. No subgroup analysis unless
  pre-registered.
- Effect sizes with CIs reported for everything; no result is described as
  significant without one.

## 7. Ethics and data

- Synthetic data only. No patient data, no NHS/hospital data, no ethics
  approval required for the proxy study — confirmed in writing before running.
- Clinician sessions collect no patient information and no identifiable
  professional data beyond role and years of experience.
- Participants are debriefed that some AI rationales were deliberately
  corrupted, and why, at the end of the session.

## 8. What would falsify the design claim

Stated in advance, so the study can fail:

- If precision@3 is no better with the composite ranking at matched burden,
  the multivariate rule's simulated advantage does not survive contact with a
  human, and the Stage 3 result is an artefact of the metric.
- If corrupted-rationale detection is below chance and reliance still rises,
  the AI layer is net-harmful and should ship off by default.
