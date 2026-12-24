# Changelog

## 0.3.1 (21 Dec 2026): a short copy of a day is no longer read as the whole day

* Correction 4: adsb.lol's preferred copy of 2026-11-16 (`staging-0`) holds only 55% of
  the day; ingest read it as complete, and the day, published fine on 17 Nov, was
  withheld three times when redone in points/3. Ingest now checks each copy against its
  size, skips a short one and reads the day's next copy (preferred first, then the other
  releases); if all are short, the day is marked incomplete. Manifests record skipped
  copies. Sealed test unaffected (its 16 Nov came from the whole `prod-0` copy); the
  sampling and scoring code of follow-up test 1 unchanged.

## 0.3.0 (28 Nov 2026): labels from the rules; follow-up test 1 declared

* The published label is decided by rules, not by the model: the rules' flags; otherwise
  jamming where at least 25% of usable aircraft report degraded NIC; otherwise
  `possible` (new label code 9, dotted amber on the map, not counted as a flag) where
  the rules give no verdict (in practice one degraded aircraft of 5-9); otherwise normal. Cells with
  1-2 aircraft keep the model's flags. The model's label is published as `model_label`
  next to its scores, as an experimental layer; summaries state `label_rule`.
* Why: the sealed test (model 56% against 74% for the integrity rule). Because the rule
  was chosen after that test, follow-up test 1 is declared now on 1-14 Dec 2026 (150
  cells, drawn on or after 15 Dec, against the 0.2 model), with `sealed-sample --kind
  followup1` and `sealed-score --baseline model_v0.2`, reusing the sealed test's code.
* Republished days (points/3 redo) also get the new label.

## 0.2.1 (28 Nov 2026): the sealed test, and points/3

* Bug 3 (review of 7 Nov 2026), held back until the sealed test was scored: a quality
  field readsb stops reporting (e.g. an expired `nac_p` while `nic` is still sent, 0.7%
  of ADS-B snapshots) is now missing instead of keeping its old value with a fresh age.
  Stored point format **points/3** (same columns). The nightly job treats a day
  published from points/2 as outdated and redoes it, newest first, 3-4 days a night
  (about 34 days, so roughly ten nights); each day's `summary.json` and the index record
  its format. The model is unchanged (trained on points/2).

* Sealed test drawn 19 Nov, labeled and scored once 28 Nov on the archived code: **the
  model does not pass** its gate (recall 56% against 74% for a NIC-share rule, paired
  difference -17.8 points, -26.7 to -7.8; false alarms near zero for both). README,
  evidence and model card lead with it.
* Correction 3: the share function counted numerators outside their denominator, giving
  an impossible question 4 band share (176%). Fixed with a test that fails on the old
  code; only the four question 4 numbers change (12.2% and 99.4%); the declared run is
  kept untouched beside `results/sealed_test_corrected.json`.

## Before the sealed draw, after the review of 9 Nov 2026

* Sealed test: `gnssguard sealed-score` written and tested before any label (estimands,
  inclusion probabilities, day-clustered and paired intervals, unsure bounds); one
  primary endpoint; inclusion probabilities, predictor values and a frames file frozen
  at the draw; empty and short groups handled (protocol, addendum 3).
* Split guard (`model/splits.py`): no train/validation/test overlap; benchmark training
  strictly before the test days; sealed days refused for training, evaluation and other
  samples until the sealed test is scored; `split.json` with each model.
* Nightly job: newest day first; `data/queue.json` with per-day state and at most 3
  attempts; one failing day no longer stops the run; given-up days in health and an
  issue; health and keep-alive run even on failure.
* Ingest: a day counts as done only if its files hold the manifest's rows; the manifest
  is removed before and written after the files move.
* Map: answers that arrive after a newer choice are dropped (request race).
* `evaluate` and `rolling` load the published model by default; rolling folds relabel
  synthetic backgrounds with their own label model; `disagreement-eval` no longer counts
  a rule "unknown" as a correct "normal" (set 1: D1 rules 12 -> 11, D4 1 -> 0;
  conclusions unchanged); mypy checks untyped functions.
* Documents: model-card synthetic and score-band numbers from `results/` and the
  weighted bands; OpenSky normal-cell share 0.2-9.3%; events judged by whether they
  stand out; README picture of 3 Nov (outside the sealed window), causal wording removed.

## Earlier: correction after the review of 7 Nov 2026

Measured effects in docs/evaluation_protocol.md, "Correction 1". The sealed test is still
scored with release 0.2.0 (model, labels, baseline, questions).

* Synthetic truth keeps dropped points and counts jamming and spoofing per type (bugs 1-2);
  recall reported end to end and on observable truth. No published synthetic number changes.
* Published model re-measured on synthetic attacks (hard jamming 99%, edges 98%, spoofing
  95%, stress 98%; jammer location 15 km); the README's earlier figures came from an
  earlier model.
* Score bands and calm-region false alerts weighted to the population, with named
  denominators (score below 0.1: about 4% interference; 0.9 or more: about 99%).
* Health against today's date: stale status and issue, stale banner on the map,
  persistent backlog, keep-alive for the nightly schedule.
* Provenance in every published day: commit, region boxes, point format, feature hash;
  model hash independent of line endings.
* Sealed-test addendum 1, declared before the draw: a GPSJam-style NACp baseline
  (development: 45% of hand-labeled interference against the model's 86%).
* Disagreement sets (`gnssguard disagreement-sample` / `disagreement-eval`): cells where
  the model and the rules part, labeled blind, outside the sealed days.
* README shortened to the problem, a map, three numbers with their limits and a pipeline
  diagram; detail moved to docs/evidence.md and docs/development.md; two case studies
  (docs/case_studies.md).
* Engineering: the command line split by area (`gnssguard/cli/`: pipeline, labels,
  checks, product; help text unchanged for all 32 commands); mypy and coverage (floor
  72%, now 74%) in CI; an interrupted publish keeps the previous day and index (staging
  folder and atomic swap, recovered on the next run); `gold-sample` refuses to overwrite
  before reading any data.
* Correction 2, before the sealed draw: samplers visited region-days alphabetically
  and, when a group had more region-days than cells, reached only the first ones
  (disagreement set 1, D4: Baltic only). Now region by region in turn with random days;
  `--key-order alphabetical` reproduces the earlier sets.
* Disagreement set 1 labeled: the model is not shown better than the rules where they
  disagree; its extra spoofing flags mostly not spoofing (4 of 19); it misses jamming
  edges with one degraded aircraft (Baltic, 17 of 18). Set 1b declared (outside the
  Baltic); `disagreement-sample --only`. Set 1b: 9 of 12 decided cells jamming (47-91%),
  short of the declared bar (lower bound above 50%); the sealed test decides.
* Prepared, merged after the sealed test: bug 3 (an expired NACp kept with a fresh age),
  point format points/3.

## 0.2.0 (6 Nov 2026): archived before the sealed test

DOI [10.5281/zenodo.24015201](https://doi.org/10.5281/zenodo.24015201), tag `v0.2.0`
(commit bf89f7f).

This release is archived with a DOI **before** the sealed test sample (5-18 Nov 2026)
is drawn on or after 19 Nov 2026. It fixes, with a public date:

* the model: `models/detector`, hash 81062b5eb365, trained 29 Sep-24 Oct 2026;
* the hand labels used for every decision so far (`labels/`), and the calibration
  table on the map (`models/score_bands.json`);
* the integrity-only baseline for the Phase 2 gate (share of aircraft with degraded NIC,
  s = 0.30 primary, 0.25 secondary) and the six sealed-test questions, including the
  0.1 label threshold (docs/evaluation_protocol.md).

Nothing in it may be changed for the sealed test; the next release reports its result.

**Correctness (Phase 0).** Point format points/2 with air data (airspeed, heading, roll,
wind); full re-ingest of 15 Sep-4 Nov 2026 (51 days) and a re-ingest check (identical
rows and features); decode errors and changed region boxes mark a day for re-run;
input failures withhold a day, a control alarm publishes it as "needs review"; hourly
gap check; every published result regenerated by `gnssguard benchmark` with hashes.

**Independent evidence (Phase 1).** Public event catalog (19 events, 5 with ground
measurements): 14 of 15 checkable events found (95% interval 70-99%). Hand review of
calm-region flags: about 0.1% false alarms among judged cells. Calibration set (150
cells): reviewer share by score band shown on the map. Blind relabel: 39 of 39.

**Signals and baselines (Phase 2).** Model against the integrity-only baseline on
development sets: 86% against 76% of interference, 56 of 80 spoofing cells against 0.
Air-data and position-spoofing signatures explored and documented; none added.

**External validation (Phase 3).** Ground check 1 (six EUREF stations around
Kaliningrad, 26 Oct-4 Nov 2026): no agreement with the map beyond a shifted-days
control, as stated before the data; `gnssguard ground-fetch` and `ground-check`.

**Product (Phase 4).** Incident pages: one page per catalogued event with the map, a
timeline, the evidence, an ordinary-day comparison and how to reproduce it
(`gnssguard incidents`, site: Incidents).

## 0.1.0 (1 Nov 2026)

First public version: streaming ingest from adsb.lol, weak-rule labels, jamming and
spoofing detectors, jammer localization (experimental), nightly map and open data.
