# The data model, and every assumption in it

This file exists so that a reader can **disagree with the generator on
specifics** rather than dismiss the whole thing as "made up". Every parameter
below is a stated choice with a stated basis.

## Why synthetic at all

The three real options for HF telemonitoring data each block this project:

| Option | Why not |
|---|---|
| MIMIC-IV and similar ICU/EHR sets | Inpatient episodic vitals, not daily home-measured weight over months. Wrong shape entirely. |
| Trial datasets (TIM-HF2, BEAT-HF) | Access-controlled, long approval cycles. |
| A hospital partner's telemonitoring export | Requires the collaboration this project is a job application for. |

More importantly: this project studies **how alert burden affects a human
triager**. That needs (a) exact ground truth for every alert, and (b) direct
control over the false-alarm rate as an independent variable. Real data gives
neither. Synthetic data is the correct instrument here, not a compromise —
the same way a psychophysics study uses generated stimuli.

The cost is real and stated in the README: absolute numbers are properties of
the generator. The *shape* of the tradeoff is what transfers.

## The generative structure

A latent congestion state `c(t) ∈ [0,1]`, unobserved, drives everything:

```
weight(t)  = baseline + drift(t) + 3.4·c(t) + confounder(t) + ε,  ε ~ N(0, 0.45²)
hr(t)      = baseline + 14·c(t)                                + ε,  ε ~ N(0, 5.5²)
sbp(t)     = baseline − 12·c(t)                                + ε,  ε ~ N(0, 8.0²)
symptom(t) = clip(round(4·c(t) + ε), 0, 5)
```

`c(t)` is zero except during a **prodrome** of 7–14 days before an event, over
which it follows a convex ramp `peak · t^1.8`. Convex, not linear, because
that reproduces the clinically important asymmetry: the last few days are
obvious and the first week is subtle, which is exactly the window a monitoring
programme is trying to buy.

## Parameters and their basis

| Parameter | Value | Basis |
|---|---|---|
| Patients with ≥1 event in 180 days | 22% | HF hospitalisation rates in monitored populations run roughly 30–40% annualised |
| Prodrome length | 7–14 days | Congestion accumulates over 1–3 weeks before admission; weight changes become detectable ~1 week out |
| Weight gain at full congestion | 3.4 kg | Consistent with reported mean gains of ~1–2 kg by the time of admission, with the ramp meaning most patients never reach peak |
| Day-to-day weight noise | σ = 0.45 kg | Scale precision plus diurnal, clothing and hydration variation |
| Heart rate rise | +14 bpm at peak | Compensatory tachycardia |
| Systolic BP fall | −12 mmHg at peak | Falling BP is a recognised late decompensation sign |
| Adherence | mean 82%, SD 13% | Home telemonitoring adherence typically 70–90%, declining over time |
| Risk window (the label) | 7 days pre-event | The window in which an alert is clinically actionable |

## The confounder, which is the whole point

`confounder(t)` adds transient weight bumps of **1.2–3.0 kg over 3–8 days**,
at a rate of **~2.2 per patient per 180 days**, with `c(t) = 0` throughout.
Dietary sodium, a holiday, a different scale, heavier clothing.

These are indistinguishable from real fluid retention *if you look only at
weight*, and trivially distinguishable if you require corroboration from heart
rate, blood pressure and symptoms. That asymmetry is the mechanism behind the
entire Stage 3 result.

**This is the most influential assumption in the project.** Set the confounder
rate to zero and the weight rules look fine. Set it too high and the composite
wins by construction. So:

- it is stated here, prominently, rather than buried in code;
- `scripts/sensitivity.py` sweeps it from 0 to 5 per patient per 180 days and
  reports how the burden-matched ranking changes;
- the honest claim is conditional: *given a confounder rate in this range,
  corroboration buys this much*. Establishing the real rate needs real data,
  and is the first thing to do with a hospital partner.

## Deliberate realism that makes the problem harder

- **Missingness is not random.** Patients with high congestion measure *more*
  often, so missingness correlates with the outcome. Any method that quietly
  imputes will be flattered by this.
- **Observations go stale.** Values are carried forward at most 3 days, then
  treated as absent. A rule that silently uses a 10-day-old weight is lying.
- **Baselines exclude today.** The trailing baseline is `shift(1)`-ed, so a
  value is never compared against a baseline it helped compute.
- **Some patients have two events**, separated by at least 30 days.
