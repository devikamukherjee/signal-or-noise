# Signal or Noise

**A clinician triage interface for remote heart failure monitoring under alert overload.**

Remote heart-failure telemonitoring has a recurring failure mode that is not a
modelling problem. The classic clinical rule — *more than 2 kg of weight gain
in three days* — fires constantly on ordinary weight fluctuation, so a nurse
watching 200 patients works through a stream of alerts that are mostly nothing.
Trials that added monitoring without solving the triage layer have repeatedly
failed to move outcomes; the ones that worked put a person, with a workable
queue, in the middle.

So this project treats **nurse attention as the binding constraint** and asks a
design question instead of a prediction question:

> Given that a nurse can work through *N* alerts a morning, which alerting
> strategy finds the most patients who are actually decompensating — and can an
> AI-written explanation be trusted to help?

## What's here

| Stage | Module | What it does |
|---|---|---|
| 1 | `src/cohort.py` | Synthetic longitudinal cohort: daily weight, HR, systolic BP, symptoms, driven by a latent congestion state, with realistic adherence gaps **and confounded weight excursions that carry no congestion at all** |
| 2 | `src/rules.py` | Three alerting rules — fixed weight threshold, personalised baseline deviation, multivariate composite |
| 3 | `src/evaluate.py` | The load-bearing analysis: alert burden vs PPV vs sensitivity vs lead time, computed over merged alert **episodes** rather than alert-days |
| 4 | `app/Home.py`, `src/charts.py` | The triage worklist and patient detail view |
| 5 | `src/rationale.py` | AI-written "why is this patient flagged", plus the audit that scores it for hallucinated numbers, flipped directions, unsupported claims, and run-to-run instability |
| 6 | `study/protocol.md` | Pre-specified evaluation protocol with human participants |

## Headline result

Every rule swept across every threshold, then compared **at matched alert
burden** — because comparing rules at their default thresholds compares
arbitrary operating points, not rules.

At **1 alert per nurse per day** (panel of 200):

| Rule | Events caught | Alerts that were real |
|---|---|---|
| A · Fixed weight rule (>2 kg/3 d) | 42.5% | 11.5% |
| B · Personalised baseline | 42.5% | 10.9% |
| **C · Multivariate composite** | **100%** | **27.0%** |

Requiring corroboration across signals more than doubles detection at the same
cost in nurse time, because the confounded weight excursions that dominate the
weight rules' false alarms move weight *alone*.

The second finding is the one that changes a design: **past roughly 0.8 alerts
per nurse per day the composite rule catches nothing further.** Everything
bought above that point is false alarms. That is a staffing and configuration
decision, and the interface is built to expose it rather than bury it.

## The AI layer, and why it is off by default

The worklist's explanation is a **deterministic template** — always correct,
never fluent. The LLM rationale is the thing on trial, not the default. Audited
against the structured evidence it was given (mock client with planted failure
modes, 120 generations):

| Check | Rate |
|---|---|
| Fully faithful | 57.5% |
| Contained a number not in the input | 15.8% |
| Stated a direction opposite to the data | 15.8% |
| Introduced a clinical claim the input cannot support | 12.5% |
| Identical numbers across repeated runs of the same input | 74.2% |

Run it against a real provider by swapping `MockClient` for a client exposing
`.complete(system, user, temperature)`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/Home.py          # the triage interface
python scripts/run_evaluation.py   # the burden-matched comparison tables
python scripts/make_figures.py     # case-study figures (needs Chrome for kaleido)
```

Developed on Python 3.12 (`.python-version`). The pins install on 3.10-3.14.

**Deploying to Streamlit Community Cloud** — main file path is `app/Home.py`.
Cloud fixes the Python version in *Advanced settings* at deploy time and does
not read `.python-version`; changing it afterwards requires deleting and
redeploying the app. The pins here are chosen so the install succeeds on any
supported version, so that does not matter in practice.

## Honest limitations

- **The cohort is synthetic.** It is generated from published parameter ranges,
  not fitted to a real cohort, so the absolute numbers are properties of the
  generator. What transfers is the *shape* of the tradeoff and the interface
  built around it — not "the composite rule achieves 27% PPV".
- The confounder rate is a design assumption and the single most influential
  parameter in the whole analysis. `docs/DATA_MODEL.md` states it explicitly and
  the sensitivity analysis sweeps it.
- The composite rule's weights are chosen, not fitted. Fitting them on this
  generator would only recover the generator.
- Lead times are short (median 2–5 days). A rule that detects late but reliably
  may be less clinically useful than these numbers suggest.
- No clinician has used this yet. The protocol in `study/` is written; the
  study is not yet run.
