# Concert Setlist Oracle

[![tests](https://github.com/kavya-3008/concert-setlist-oracle/actions/workflows/tests.yml/badge.svg)](https://github.com/kavya-3008/concert-setlist-oracle/actions/workflows/tests.yml) · **[Live demo](https://kavya-3008.github.io/concert-setlist-oracle/)**

**Can you predict what a band will play tonight from the shows before it?** This project tries, using only the earlier shows of the same tour.

## What was found on a real tour

We took the real setlists of The 1975's *Still... At Their Very Best* tour (63 shows, 2023-09-26 to 2024-03-24) and, for every show after the fifth, asked each method to guess the songs using only the shows before it. The score, "songs recovered", is the share of the songs the band actually played that were on our list (the list is as long as the real setlist).

- The 1975 play almost the same show every night, so every method does well: 83% to 89% of songs recovered.
- **Nothing beat simply repeating the previous night's setlist (88.8%).** Choosing how fast to forget old shows from the past shows alone is statistically tied with it (88.4%, difference -0.4 points, 95% range -1.1 to +0.2). A learned blend is also tied (88.0%). Every other method is reliably a little worse (1.4 to 2.2 points), and counting all shows of the tour equally is worst (83.2%, 5.6 points behind).
- This differs from the made-up band, where repeating the last show was always the worst naive choice. A real tour's setlist is much stickier than the synthetic one, so what looked like a gain from recency weighting on synthetic data mostly disappears: on the real tour recency with a fixed speed is 2.2 points *behind* just repeating the last show.
- The extra ideas (carry-over from last night, song-to-song order, blends) did not help on real data either. Song-to-song order picks exactly the same songs as plain recency; it only changes the order, where it scored worse (92.7% vs 97.5% of song pairs in the right order).
- One caveat: this is one tour by one band, 58 scored shows, and shows from the same leg are not independent. These results say nothing about bands that rotate their sets more.

## Two more real tours: Harry Styles and Sabrina Carpenter

Same test on Harry Styles' *Love on Tour* (169 shows, 2021-09-04 to 2023-07-22, about 19 songs a night; cleaned to shows with at least 16 songs) and Sabrina Carpenter's *Short n' Sweet Tour* (70 shows, 2024-09-23 to 2025-11-23, about 21 songs a night; cleaned to shows with at least 19 songs). Songs recovered, same method as above:

| Method | The 1975 | Harry Styles | Sabrina Carpenter |
|---|---|---|---|
| Repeat the last show | 88.8% | 95.2% | 92.6% |
| Recent shows count more (decay chosen from past shows) | 88.4% | 96.0% | 92.1% |
| Recent shows count more, plus last night's songs | 86.8% | 96.2% | 93.1% |
| Most played over the whole tour so far | 83.2% | 79.5% | 88.2% |

What carries over: counting the whole tour equally is clearly worst on all three, and blends and song-to-song order never clearly beat simple recency. What differs: on The 1975 and Sabrina Carpenter nothing is clearly better than repeating the last show (her best, "plus last night's songs", is +0.5 points with a 95% range of -0.5 to +1.5, so a tie), while on Harry Styles the tuned recency (+0.8 points, range +0.1 to +1.4) and the last-night variant (+0.9, range 0.0 to +1.7) edge it out. Those gaps are under one point, so treat them as hints. The full table is on the demo page.

The [demo page](https://kavya-3008.github.io/concert-setlist-oracle/) opens with one real show (prediction beside what was played, each song marked hit or miss) and the full real-tour comparison.

## What was built

- A backtest that predicts each show from only the earlier ones, so nothing leaks from the future.
- Several simple prediction methods to compare (repeat the last show, recent shows count more, blends, and others).
- Offline tools and tests; `data/real/the_1975.json` is the saved real tour, so tests and the site never touch the network.
- A large set of experiments on a *synthetic* (made-up) band, kept further down. They are not evidence about real tours.

Setlist data from [setlist.fm](https://www.setlist.fm). The saved tour was fetched 2026-12-30 with `scripts/fetch_real.py` (cleaning only: keeps one tour, drops shows under 20 songs, tape intros and duplicates). The API key is read from the environment and never stored.

## Quickstart

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest
PYTHONPATH=. python3 scripts/build_site.py   # rebuilds docs/index.html
python3 -m oracle.cli data/sample_tour.json  # synthetic demo tour
```

`data/sample_tour.json` is **synthetic** (a fictional band) so the project runs offline.

## Synthetic-tour experiments (made-up band; not evidence about real tours)

### Model comparison on the synthetic tour with drift

| Model | Songs recovered | Order accuracy |
|---|---|---|
| Frequency | 73% | 77% |
| Recency-weighted | 76% | 77% |
| Recency + Markov order | 76% | 67% |
| Per-slot (opener/closer) | 76% | 77% |
| Recency + city (k=3) | 73% | 78% |
| Recency, auto-tuned decay | 76% | 78% |
| Recency + linear trend | 75% | 77% |
| Recency + carry-over (k=3) | 75% | 80% |
| Multi-timescale ensemble | 75% | 76% |
| Learned stacker (logistic) | 74% | 77% |
| Recency + decayed position order | 76% | 77% |

Recency helps because songs enter and leave rotation. Markov ordering hurts here since mid-set order is random in this data: a reminder to test on real tours before trusting a fancier model.

### Abrupt setlist overhaul: does a change-point restart help?

`oracle/changepoint.py`, synthetic tours with one overhaul (`generate_shift_tour`: the song pool switches at show 12, 18 or 24 and the two pools share 2 of 8 songs). The model restarts its recency history when two consecutive shows overlap its prediction by under 60%; threshold and patience were fixed in advance, not tuned. 40 tours per row (seeds 400-439), difference in overlap points vs recency with a 95% bootstrap interval over tours:

| Overhaul at | Recency overlap | Frequency | Auto-tuned decay | Change-point |
|---|---|---|---|---|
| show 12 | 76.5% | -10.8 | +2.3 (1.8 to 2.8) | +2.7 (2.4 to 3.0) |
| show 18 | 75.9% | -16.1 | +2.7 (2.3 to 3.2) | +3.1 (2.9 to 3.3) |
| show 24 | 75.6% | -9.7 | +2.9 (2.4 to 3.4) | +3.3 (3.1 to 3.5) |

Change-point beats plain recency on all 40 tours at every position. Honest caveat: auto-tuned decay already recovers most of that (+2.3 to +2.9), so detecting the change adds only about 0.4 points. With no overhaul it is a wash: on the drift tours the difference is -0.02 points (interval -0.06 to 0), on stationary tours exactly 0. A sensitivity check with threshold 0.5 gave a smaller gain (+1.0 to +1.7 over recency) and 0.7 matched 0.6, so the detector is somewhat threshold-sensitive. The shift is synthetic and abrupt by construction; real tours will need real data to say whether overhauls look like this.

### Is recency too noisy? Shrink toward the all-time rate

`oracle/shrunk.py`: p = (decayed count + s x all-time rate) / (decayed weight + s), so s = 0 is plain recency. Difference vs recency in overlap points (95% interval over 40 synthetic tours):

| Regime | s=1 | s=2 | s=5 |
|---|---|---|---|
| Drift 0.7 | -0.18 (-0.31 to -0.06) | -0.29 (-0.44 to -0.15) | -0.72 (-0.96 to -0.49) |
| Stationary | -0.08 (-0.20 to +0.04) | -0.12 (-0.25 to +0.01) | -0.32 (-0.48 to -0.16) |
| Rotating (rest 0.8) | +0.31 | +0.80 | +1.53 |

Negative result on the main regime: shrinkage hurts with drift, and more so as it strengthens, since the all-time rate is the stale signal drift invalidates. It helps only on rotating tours, where recency's long memory is diluted. A first attempt that shrank toward one shared tour-wide rate gave exactly 0.0 difference everywhere: that is a monotone transform of the probabilities, so it cannot change which songs are picked.

### Cold start: how much history is enough?

Song overlap by number of earlier shows, 40 synthetic tours (`oracle/learning_curve.py`). With drift 0.7, columns are 2-4 / 5-9 / 10-19 / 20-35 shows:

| Model | 2-4 | 5-9 | 10-19 | 20-35 |
|---|---|---|---|---|
| Frequency | 76.9% | 75.0% | 72.0% | 69.7% |
| Recency | 77.3% | 74.6% | 72.7% | 76.7% |
| Last 5 shows | 76.9% | 74.7% | 71.9% | 76.4% |
| Repeat last show | 76.8% | 72.2% | 71.6% | 73.9% |

Frequency gets worse with more history under drift (old shows dilute the current rotation); recency does not, so its advantage grows from +0.4 to +7.0 points. Without drift, all models sit at 74-79%, and frequency is flat at about 77% from 10 shows on. Caveat: history size equals tour position here (later shows gain an encore), so only compare models within a column. No single bucket has a significance test; these are means over 40 tours.

### Naive baselines (do the models beat copying recent shows?)

Overlap versus the recency model, in points, 40 synthetic tours per row (95% interval over tours):

| Regime | Frequency | Repeat last show | Last 5 shows |
|---|---|---|---|
| Drift 0.7 | -3.8 (-4.2 to -3.4) | -2.2 (-2.5 to -1.9) | -0.4 (-0.7 to -0.0) |
| Stationary | -1.1 (-1.4 to -0.7) | -2.9 (-3.3 to -2.4) | -0.1 (-0.3 to +0.2) |
| Rotating, rest 0.8 | +6.1 (+5.3 to +6.9) | -9.2 (-9.8 to -8.4) | +2.6 (+2.0 to +3.2) |
| Rotating, rest 1.0 | +14.0 (+13.2 to +14.7) | -9.6 (-10.1 to -9.0) | +6.8 (+6.3 to +7.4) |
| Cyclic, period 3, noise 0 | +1.0 (+0.5 to +1.6) | -17.3 (-18.9 to -15.7) | +0.0 (+0.0 to +0.0) |
| Cyclic, period 3, noise 0.3 | +1.7 (+1.1 to +2.2) | -5.9 (-6.8 to -5.1) | -1.2 (-1.6 to -0.8) |

Repeating the last show never beats recency. The unweighted last-5 window essentially ties recency on drift and stationary tours, so recency's exponential weighting buys little over a short window there; where songs are rested it wins because recency's longer memory dilutes the rest effect. Synthetic data only; the 0.85 decay was not retuned per regime, so part of the rotating-tour gap is a decay mismatch rather than a window-versus-exponential difference.

### Recalibration (isotonic)

The reliability table showed the recency model is underconfident for rare songs (predicted ~7%, played ~28%) and overconfident for staples (predicted ~98%, played ~92%). An isotonic calibrator (pool-adjacent-violators) fixes that shape. To avoid leaking, each held-out show is recalibrated using only earlier held-out folds, and the first 3 folds are skipped as warm-up (464 song-show cases scored).

| Probabilities | Brier score |
|---|---|
| Raw recency model | 0.2003 |
| Isotonic-recalibrated | 0.1975 |

That is only about a 1.4% improvement on 36 synthetic shows. The calibrator has little data to learn from, so treat it as a modest, unproven gain; it needs a real, longer tour to judge.

### Per-slot model (opener / closer)

`SlotModel` picks the opener and closer from recency-weighted slot frequencies, then fills the middle with the most probable remaining songs. Backtest on the synthetic tour (31 shows scored):

| Model | Opener exact | Closer exact | Songs recovered |
|---|---|---|---|
| Frequency | 100% | 100% | 72.7% |
| Recency-weighted | 100% | 100% | 75.5% |
| Per-slot | 100% | 100% | 75.5% |

Negative result: no gain. In this synthetic tour the opener and closer never change, so every model already gets them right, and the slot model reduces to the recency model. The test is not informative about real tours, where openers and closers rotate; the model is kept (with unit tests on a drifting closer) so it can be evaluated once real setlists are available.

### City effects

`CityModel` blends each song's recency probability with that song's rate in past shows in the target city, shrunk toward the global rate (`p = (n*p_city + k*p_global)/(n + k)`). `city_lift` lists the biggest city-vs-overall gaps. Backtest on the synthetic tour (31 shows scored), songs recovered: recency 75.5%; city model 71.8% (k=1), 73.4% (k=3), 73.9% (k=10).

Negative result: the city model is worse than plain recency at every shrinkage level, approaching it as k grows. The synthetic generator has no regional structure and each city has only 3-4 shows, so city rates mostly add noise (and ignore drift). Unit tests on a tour with injected East/West songs confirm the model does pick regional songs when the effect exists, so it is kept for real tours.

### Tuned recency decay

The recency model's decay (0.85) was a guess. `TunedRecencyModel` re-selects it at every fold from a grid (0.5 to 1.0) by running an inner walk-forward backtest on the training shows only, so nothing from the held-out show leaks in. A fixed-decay sweep on the full backtest (31 shows) gives songs recovered of 74.4% (0.5), 76.5% (0.6), 75.2% (0.7), 75.3% (0.8), 75.5% (0.85), 74.0% (0.9), 73.2% (0.95), 72.7% (1.0).

| Model | Songs recovered | Order accuracy |
|---|---|---|
| Recency (decay 0.85) | 75.5% | 76.5% |
| Recency, auto-tuned decay | 75.6% | 77.9% |

Negative result: tuning is a tie (+0.07 points of overlap, well within noise on 31 shows). The best fixed decay in hindsight (0.6) is about one point better, but the sweep is flat enough that a single show swings it, and the tuner mostly picked 1.0 early on (little drift visible yet) and 0.6 late. The tuner is kept because it removes a hand-set knob and should matter on real tours whose drift speed is unknown.

### Linear trend forecast

`TrendModel` asks whether a song's rate is *heading* somewhere rather than just where it has been: for each song it fits a decay-weighted straight line to its 0/1 presence over show index, forecasts one step ahead (clipped to [0, 1]) and blends that with the recency probability (`shrink` = share of trend). The synthetic tour phases songs in and out linearly, so this is the case where trend should help. Backtest (31 shows), songs recovered / order accuracy:

| Model | Songs recovered | Order accuracy |
|---|---|---|
| Recency (decay 0.85) | 75.5% | 76.5% |
| Trend, decay 0.9, shrink 0.5 (default) | 75.2% | 77.2% |
| Trend, decay 0.8, shrink 0.5 | 74.8% | 77.6% |
| Trend, decay 0.8, shrink 1.0 | 74.1% | 78.5% |
| Trend, decay 0.9, shrink 1.0 | 73.6% | 77.9% |
| Trend, decay 1.0, shrink 0.5 | 73.9% | 77.7% |
| Trend, decay 1.0, shrink 1.0 | 75.7% | 77.5% |

Negative result: no reliable gain. Across six settings song recovery ranges from 73.6% to 75.7% against 75.5% for plain recency, with no pattern in the settings (the single best one, +0.2 points, was picked in hindsight on 31 shows and is noise). Per-song 0/1 series are too noisy for a slope to be estimated from a few dozen shows, and the extrapolation mainly adds variance. Order accuracy moves up by about one point, but that comes from ranking probabilities differently, not from better song choice, so I would not read much into it. Kept as an informative baseline with unit tests for when a longer real tour is available.

### Carry-over from the previous show

`CarryoverModel` asks whether a song's chance depends on whether it was played at the previous show (negative for deliberate rotation, positive for songs being phased in). For each song it estimates P(play | played last show) and P(play | absent last show) from the history, shrunk toward the recency probability with strength `k`, and uses the one matching the last observed show. Backtest (31 shows), songs recovered / order accuracy:

| Model | Songs recovered | Order accuracy |
|---|---|---|
| Recency (decay 0.85) | 75.5% | 76.5% |
| Carry-over, k=1 | 72.9% | 80.4% |
| Carry-over, k=3 (default) | 74.5% | 80.3% |
| Carry-over, k=10 | 74.3% | 79.4% |
| Carry-over, k=30 | 74.4% | 77.3% |

Negative result: carry-over loses 1 to 2.6 points of song recovery at every shrinkage level, and the loss shrinks as k grows toward plain recency. A song's per-state rate rests on only a handful of transitions in a 36-show tour, so the estimate adds variance without a real signal to find. (Raw pooled rates look different, 72% after a play versus 45% after an absence, but that is mostly staples versus rare songs, not carry-over.) The order-accuracy rise of about 4 points comes from the model ranking probabilities differently, not from choosing better songs, so I would not read it as a win. Kept as an informative baseline with unit tests on alternating songs.

### Multi-timescale ensemble

The recency decay is a guess about drift speed. `EnsembleModel` hedges it by averaging the probabilities of recency models at several decays (default 0.6, 0.85, 1.0), with no inner tuning loop. Backtest (31 shows), songs recovered / order accuracy / Brier score of the probabilities:

| Model | Songs recovered | Order accuracy | Brier |
|---|---|---|---|
| Recency (decay 0.85) | 75.5% | 76.5% | 0.1987 |
| Recency (decay 0.6) | 76.5% | 77.8% | 0.2207 |
| Ensemble (0.6, 0.85, 1.0), default | 75.3% | 76.3% | 0.2015 |
| Ensemble (0.5, 0.7, 0.9) | 75.6% | 77.6% | 0.2075 |
| Ensemble (0.6, 1.0) | 74.9% | 76.7% | 0.2037 |

Negative result: no gain. Paired bootstrap against recency 0.85 on song overlap: default ensemble -0.2 points (95% interval -1.7 to +1.3), the (0.5, 0.7, 0.9) ensemble +0.1 (-1.9 to +2.4). Brier is slightly worse for every ensemble (0.2015 to 0.2075 vs 0.1987), because averaging in fast decays makes probabilities noisier. The ensemble simply lands between its members, so it is a hedge against a badly chosen decay, not an improvement over a decent one. Kept as an informative baseline with unit tests.

### Learned stacker (logistic regression)

The ensemble averages decays with fixed equal weights. `StackedModel` instead *learns* how to combine them: a pure-Python L2 logistic regression over per-song features (recency probability at decays 0.5, 0.85 and 1.0, plus a capped gap since the song last played). Training examples come only from the history (for each earlier show j, features from shows before j, label = played at j), so there is no leakage. Backtest (31 shows), songs recovered / order accuracy / Brier:

| Model | Songs recovered | Order accuracy | Brier |
|---|---|---|---|
| Recency (decay 0.85) | 75.5% | 76.5% | 0.1987 |
| Learned stacker, L2=1 (default) | 74.0% | 76.8% | 0.1999 |
| Learned stacker, L2=0.1 | 73.7% | 77.8% | n/a |
| Learned stacker, L2=10 | 75.0% | 76.6% | n/a |
| Learned stacker, L2=100 | 74.9% | 77.3% | n/a |

Negative result: no gain. Paired bootstrap against recency 0.85 on song overlap: -1.5 points (95% interval -3.5 to +0.4, includes 0). Brier is marginally worse (0.1999 vs 0.1987). Stronger regularisation moves it toward recency, as expected, but never past it. The stacker only has 5 to ~35 training shows to learn from and the labels are mostly coin flips, so the learned weights add variance rather than signal. The L2 sweep was run after seeing results and is for information only. Kept as an informative baseline with unit tests; it is the natural thing to retry on a longer real tour.

### Is any gain real? Paired bootstrap

Several sections above call differences "within noise" by eye. `oracle/significance.py` makes that explicit: each model's per-show song overlap is paired with recency's on the same 31 folds, and the shows are resampled 2000 times for a 95% interval on the mean difference (points of overlap, model minus recency).

| Model vs recency | Mean diff | 95% interval | Excludes 0? |
|---|---|---|---|
| Frequency | -2.8 | -5.7 to -0.3 | yes |
| Recency + Markov order | 0.0 | 0.0 to 0.0 | no (same songs) |
| Per-slot | 0.0 | 0.0 to 0.0 | no (same songs) |
| Recency + city (k=3) | -2.1 | -5.2 to +0.6 | no |
| Auto-tuned decay | +0.1 | -1.8 to +1.9 | no |
| Linear trend | -0.4 | -2.0 to +1.2 | no |
| Carry-over (k=3) | -1.0 | -4.2 to +2.0 | no |

Finding: the one reliable result is that recency beats plain frequency (about 2.8 points). Nothing else is distinguishable from recency, so the earlier "ties" and small losses are honestly undecided rather than established; with 31 shows an interval is roughly plus or minus 2 to 3 points, so only effects larger than that can be detected. Caveat: the interval treats shows as independent, but neighbouring shows share rotation state, so it is likely a little too narrow.

### Decayed-position ordering

Order accuracy has sat near 77% because every model sorts the chosen songs by their all-time mean slot. If songs drift within the set over a tour, a recency-weighted mean slot should order them better. `oracle/position.py` keeps the recency model's song choice exactly (so overlap is identical, 75.5%) and changes only the ordering.

Result: a tie. On the sample tour, order accuracy is 77.2% versus 76.5% for recency (+0.6 points, 31 folds, too few to separate from noise; position decays of 0.7 and 0.95 give 77.0% and 77.0%). Across 40 independent synthetic tours, the mean gain is +0.14 points with drift and +0.11 without; 22 tours improve and 18 get worse, and the bootstrap 95% interval (-0.25 to +0.54 and -0.25 to +0.50) includes zero in both cases. The generator has no within-set drift, so this is the expected null; the test suite checks that the model does follow a song that moves from opener to closer. Kept as a baseline for real tours, where slot drift may exist. No accuracy claim.

### Robustness across 40 synthetic tours

Every comparison above rests on one 36-show tour, where intervals are about plus or minus 2 to 3 points. `oracle/synth.py` now holds the tour generator (seed 11 reproduces `data/sample_tour.json` exactly; other seeds, lengths and drift strengths give independent fictional tours) and `oracle/multitour.py` backtests each model on many of them. Each model is paired with recency tour by tour, and the 95% interval resamples whole tours (independent by construction, so it avoids the shows-are-independent caveat). 40 tours (seeds 100-139), 36 shows each, difference in mean song overlap in points (model minus recency), and how many tours the model beat recency on:

| Model vs recency | Drift 0.7 (as the sample tour) | Tours won | No drift (drift 0) | Tours won |
|---|---|---|---|---|
| Frequency | -3.79 (-4.21 to -3.35) | 0% | -1.09 (-1.44 to -0.68) | 20% |
| Recency + city (k=3) | -1.74 (-2.07 to -1.39) | 5% | -0.76 (-1.08 to -0.44) | 25% |
| Auto-tuned decay | -0.61 (-0.93 to -0.28) | 22% | -0.26 (-0.50 to -0.01) | 40% |
| Linear trend | -0.39 (-0.73 to -0.07) | 32% | -0.57 (-0.78 to -0.36) | 15% |
| Carry-over (k=3) | -0.53 (-0.89 to -0.17) | 28% | +0.45 (+0.19 to +0.76) | 57% |
| Multi-timescale ensemble | -0.24 (-0.45 to -0.02) | 35% | +0.06 (-0.15 to +0.26) | 50% |
| Learned stacker | -0.66 (-0.95 to -0.40) | 25% | -0.15 (-0.38 to +0.09) | 38% |

Finding: with 40 tours the single-tour "ties" resolve. With drift, every alternative is reliably, if slightly, worse than plain recency (0.2 to 0.7 points for the recency variants, 1.7 for the city model, 3.8 for frequency); recency (mean overlap 75.1%) is the best model in this family, and the earlier reading that the ensemble and tuner were "ties" was too generous, they cost a little. With no drift, recency still wins or ties except carry-over, which gains 0.45 points. That is plausible, since each synthetic show draws 5 of 7 staples without replacement and so staples are mildly anti-correlated night to night, but it was found by looking at 14 intervals and is small, so treat it as a hypothesis to test on real tours, not a result. All of this describes the synthetic generator; none of it shows how the models behave on real concerts. The drift-0 column is only in this README (the site shows the drift-0.7 comparison).

### When does carry-over matter? A band that rests songs

Everything above uses tours with drift but no night-to-night memory, which is why the carry-over model only ever tied or lost. `generate_rotating_tour` in `oracle/synth.py` builds a different regime: a fixed opener and closer plus 6 of 14 rotating songs per show, where a rotating song played at the previous show has its draw weight cut by a `rest` strength (0 = no memory, 1 = never repeated back to back). There is no drift, so long-run rates are equal. `rotation_sweep` in `oracle/multitour.py` backtests on 40 tours (seeds 200-239, 36 shows) per rest level; differences are in song-overlap points versus recency, 95% interval over tours:

| Rest | Recency overlap | Frequency vs recency | Carry-over (k=3) vs recency |
|---|---|---|---|
| 0 | 57.2% | +0.5 (-0.0 to +1.1) | +0.2 (-0.4 to +0.8) |
| 0.5 | 52.4% | +2.5 (+1.8 to +3.1) | +8.0 (+7.1 to +8.9) |
| 0.8 | 46.5% | +6.1 (+5.3 to +7.0) | +23.4 (+22.3 to +24.4) |
| 1.0 | 34.6% | +14.0 (+13.2 to +14.7) | +46.9 (+46.2 to +47.7) |

Finding: with no rest the three models are indistinguishable. As rest grows, recency gets actively worse, because it ranks last night's songs highest and those are exactly the ones being rested; plain frequency beats it, and carry-over beats both by a wide margin. So the earlier "carry-over loses" result was a property of the generator, not evidence against the idea. Caveat: the generator was built to contain this structure, so the large gains are by construction and say nothing about real bands. The useful part is the diagnostic: on real tours, a negative raw carry-over rate (`CarryoverModel.carryover`) would be the sign to switch it on.

### Choosing the regime automatically

Carry-over wins when a band rests songs and recency wins when songs drift, and a real band's regime is unknown. `SelectedModel` (`oracle/selector.py`) runs an inner walk-forward over the training shows only, scores recency and carry-over by mean song overlap, and uses the better one (ties go to recency). Same 40-tour protocol, difference vs recency in overlap points, 95% interval over tours:

| Regime | Carry-over | Auto-selected |
|---|---|---|
| Drift 0.7 (seeds 100-139) | -0.53 (-0.89 to -0.17) | -0.21 (-0.41 to +0.01) |
| Drift 0 | +0.45 (+0.19 to +0.76) | +0.20 (-0.01 to +0.46) |
| Rest 0 | +0.18 (-0.40 to +0.77) | +0.07 (-0.30 to +0.46) |
| Rest 0.5 | +8.01 (+7.12 to +8.88) | +6.99 (+6.04 to +7.89) |
| Rest 0.8 | +23.39 (+22.28 to +24.44) | +21.91 (+20.86 to +22.90) |
| Rest 1.0 | +46.94 (+46.19 to +47.66) | +41.95 (+41.23 to +42.64) |

Finding: the selector does what it is for. It limits the damage of carry-over on drift tours (-0.2 instead of -0.5) and captures most of the large rest-regime gain without being told the regime. It never beats the best fixed choice in any regime, though: it pays a price for learning which model to trust (about 1 to 5 points of the carry-over gain at rest 0.5 to 1.0), and on drift tours it still does not beat plain recency. Treat it as insurance when the regime is unknown, not as an improvement. Synthetic tours only.

### A pooled carry-over factor instead of model selection

The selector pays for learning which model to trust, and per-song carry-over estimates are noisy (about 35 transitions per song). `PooledCarryoverModel` (`oracle/pooled.py`) shares one pair of multipliers across all songs: `f_in` for songs played at the previous show and `f_out` for the rest. Each is observed plays divided by the plays that songs' overall rates predict, pooled over all songs and transitions and weighted by rate*(1-rate) so near-certain staples have no say. The recency probability is multiplied by the factor matching the last show (capped at 1). With no night-to-night memory both factors are about 1 and it reduces to recency, so no selection step is needed. Same 40-tour protocol, difference vs recency in overlap points, 95% interval over tours:

| Regime | Auto-selected | Pooled carry-over |
|---|---|---|
| Drift 0.7 (seeds 100-139) | -0.21 (-0.41 to +0.01) | -0.05 (-0.26 to +0.16) |
| Drift 0 | +0.20 (-0.01 to +0.46) | -0.10 (-0.36 to +0.16) |
| Rest 0 | +0.07 (-0.30 to +0.46) | -0.27 (-0.72 to +0.19) |
| Rest 0.5 | +6.99 (+6.04 to +7.89) | +9.67 (+8.83 to +10.54) |
| Rest 0.8 | +21.91 (+20.86 to +22.90) | +19.74 (+18.90 to +20.53) |
| Rest 1.0 | +41.95 (+41.23 to +42.64) | +40.47 (+39.92 to +41.09) |

Finding: mixed, and informative. The pooled model is statistically indistinguishable from recency on every no-rest regime (all intervals include 0), so it costs nothing under drift, which is better than carry-over (-0.53) and the selector (-0.21 with an interval touching 0). It beats the selector at moderate rest (+9.7 vs +7.0) because it adapts smoothly instead of committing to one model. At strong rest it falls behind the selector (+19.7 vs +21.9 at rest 0.8, +40.5 vs +42.0 at rest 1.0), because a single shared factor cannot express the per-song structure that per-song carry-over captures. It does not beat the best fixed choice anywhere, and it loses the small drift-0 carry-over gain (+0.45) that per-song carry-over finds. Synthetic tours only.

### Error analysis

`error_analysis` splits backtest misses into *unreachable* (song never played earlier in the tour, so no history-based model can name it) and *reachable* (seen before, but left out of the prediction), and lists the most-missed and most-wrongly-picked songs. On the synthetic tour (31 shows scored, overlap pooled over all played songs rather than averaged per show, so it differs slightly from the tables above):

| Model | Songs recovered | Ceiling (seen-only) | Misses that were unreachable |
|---|---|---|---|
| Frequency | 72.9% | 99.3% | 2.2% |
| Recency-weighted | 75.9% | 99.3% | 2.5% |

Finding: the ceiling is ~99%, so almost all of the ~24% miss is reachable rotation error, not unseen songs. The weakness is deciding which rotating songs play on a given night, not cold start. Both models keep missing and over-picking the same mid-rotation songs (e.g. Last Train Home, Glass Summer, Paper Planes), which are roughly coin flips in this generator. Nothing here beats the baseline; it is a diagnostic and points future modeling effort at the rotating slots, not at surprise songs.

### Set-length forecasting

Every backtest above is handed the true set length, which nobody has before the show. `oracle/length.py` forecasts it from past shows and scores the whole pipeline (forecast length, then predict that many recency-model songs) with precision, recall and F1. In the synthetic tour sets grow from about 9-11 songs early to 10-13 late. Backtest, 31 shows:

| Length forecast | Mean abs. error (songs) | Bias | F1 |
|---|---|---|---|
| Overall mean | 1.10 | -0.58 | 73.7% |
| Decayed mean (0.85) | 0.97 | -0.19 | 75.1% |
| Last 5 shows | 1.10 | -0.13 | 75.5% |
| (reference: true length given) | 0 | 0 | 75.5% |

Result: a recency-aware length forecast recovers nearly all of the loss from not knowing the length (F1 75.1-75.5% vs 75.5% with the true length), while the plain mean, the current CLI default, under-predicts by about half a song and costs about 1.8 points of F1. Caveats: the gaps between the two recency-aware forecasters are within noise on 31 shows, a decay sweep (0.5 to 0.9) moved F1 only between 74.9% and 75.7%, and mean absolute error is not better for the last-5 forecaster than the overall mean (the gain is in bias, which is what shifts precision against recall). The sum of the recency model's probabilities is mathematically identical to the decayed mean length, so it is not a separate row. Also, F1 with a true length equals the overlap metric used elsewhere, so the real finding is that length error costs under 2 points here.

### Choosing the set size by expected F1

Rather than forecast a length, `oracle/decision.py` ranks songs by recency probability and takes the k that maximises the approximate expected F1, `2 * (sum of top-k probabilities) / (k + sum of all probabilities)`. Thresholds on probability are the simpler alternative. Backtest, 31 shows, no true length used:

| Size rule | Precision | Recall | F1 | Avg size bias (songs) |
|---|---|---|---|---|
| Expected-F1 optimal | 71.4% | 88.8% | 78.9% | +2.6 |
| Threshold 0.4 | 71.2% | 88.5% | 78.6% | +2.6 |
| Threshold 0.5 | 73.1% | 80.4% | 76.1% | +1.1 |
| Threshold 0.6 | 76.4% | 69.3% | 72.0% | -1.0 |
| (reference: decayed length forecast) | 75.9% | 74.9% | 75.1% | -0.2 |

Result: a real gain on F1. Paired bootstrap against the decayed-length pipeline on per-show F1: +3.8 points, 95% interval +1.0 to +6.4 (excludes 0). The rule deliberately over-predicts by about 2.6 songs, trading precision for recall, which F1 rewards; if you want the exact-length "songs recovered" metric, or care more about precision, it is not the better choice. Caveats: synthetic tour, threshold 0.4 was close to the optimum (so the benefit is mostly "include coin-flip songs"), and the bootstrap treats shows as independent.

### Does expected-F1 sizing hold on 40 tours?

The +3.8 F1 gain above came from one 36-show tour. `sizing_scores` in `oracle/multitour.py` re-runs the comparison on the same 40 synthetic tours (seeds 100-139) as the robustness study, pairing each size rule with the decayed-length pipeline tour by tour; the interval resamples whole tours. F1 difference in points (rule minus decayed-length pipeline), and tours won:

| Size rule | Drift 0.7 | Tours won | No drift | Tours won |
|---|---|---|---|---|
| Expected-F1 optimal | +5.18 (+4.76 to +5.62) | 100% | +3.08 (+2.61 to +3.55) | 100% |
| Threshold 0.4 | +5.10 (+4.68 to +5.53) | 100% | +3.04 (+2.58 to +3.52) | 100% |
| Threshold 0.5 | +3.03 (+2.60 to +3.44) | 100% | +1.97 (+1.49 to +2.45) | 88% |

Mean F1 with drift: decayed-length pipeline 74.0%, expected-F1 79.2%, threshold 0.4 79.1%, threshold 0.5 77.1%. Finding: the gain is real and larger than the single-tour estimate (+5.2 vs +3.8 points); it wins on every one of the 40 tours with or without drift. Expected-F1 is essentially tied with a fixed 0.4 threshold, so the benefit comes from deliberately over-predicting (recall is worth more than precision under F1), not from the optimisation itself. Caveats: all synthetic, the decayed-length baseline rounds a mean length and is not the strongest possible length forecaster, and the thresholds were chosen after seeing the single-tour result.

### Expected-F1 sizing on recalibrated probabilities

Expected-F1 sizing assumes the probabilities are honest, and the calibration section shows they are not. `oracle/calibrated_size.py` re-runs the sizing rule on isotonic-recalibrated probabilities, fitting the calibrator on earlier held-out folds only (3-fold warm-up, 28 shows scored) and comparing against raw-probability sizing on the identical folds.

| Probabilities used for sizing | F1 | Avg size bias (songs) |
|---|---|---|
| Raw recency | 79.0% | +2.7 |
| Isotonic-recalibrated | 79.4% | +3.6 |

Negative result: a tie. Paired bootstrap on per-show F1: +0.4 points, 95% interval -1.2 to +1.9 (includes 0). Recalibration also pushes the chosen set larger (+3.6 songs over the true length versus +2.7), because it lifts rare songs toward their true rate. With under 30 shows the calibrator is itself noisy, so this is undecided rather than disproven; worth retrying on a long real tour. Kept with unit tests (including a no-leakage check).

**Multi-tour check.** `calibrated_sizing_scores` in `oracle/multitour.py` repeats this on the 40 synthetic tours (seeds 100-139), pairing raw and recalibrated sizing on identical folds; the interval resamples whole tours. F1 difference in points (recalibrated minus raw):

| Setting | Raw F1 | Recalibrated F1 | Difference (95% interval) | Tours won | Size bias raw / recal. |
|---|---|---|---|---|---|
| Drift 0.7 | 79.06% | 79.29% | +0.23 (-0.02 to +0.47) | 62% | +2.7 / +3.7 |
| No drift | 80.92% | 80.54% | -0.38 (-0.55 to -0.20) | 22% | +1.0 / +1.1 |

Finding: still no gain. With drift the +0.2 points is indistinguishable from zero; without drift recalibration is reliably slightly worse. The single-tour +0.4 was noise, and isotonic recalibration does not help set sizing on this generator (it just makes the chosen set larger). Caveat: synthetic tours with only about 28 scored shows per tour for the calibrator to learn from, so a long real tour could differ.

### Surprise candidates, backtested

The "surprise candidates" feature (rotating songs that are "due") had never been evaluated. `oracle/surprise.py` scores any ranking rule by precision@k: of the k rotating songs (play rate 5-50%) it names before a show, how many were actually played, versus the base rate of a random pick from the same pool. Backtest, 31 shows, k=5 (k=3 in brackets):

| Ranking rule | Top-k played | Random pool pick |
|---|---|---|
| Due heuristic (recent rate minus overall rate, the old default) | 44.7% (44.1%) | 48.0% |
| Longest gap since last played | 46.7% (43.0%) | 48.0% |
| Recency-weighted probability | 54.6% (54.8%) | 48.0% |

Finding: the original "due" heuristic is slightly worse than picking at random, and a gap-based rule is no better. In this synthetic tour songs are phased in and out rather than on a cycle, so being absent signals that a song is leaving, not that it is overdue. Ranking by recency probability beats the base rate by about 6.5 points at both k. That is only 155 picks, so the standard error is roughly 4 points: suggestive, not conclusive. The site now lists surprise candidates by the recency rule; `SetlistModel.surprise_candidates` is left unchanged for comparison.

### Do the surprise picks hold up on 40 tours?

The 6.5-point edge above rested on 155 picks from one tour. `surprise_lifts` in `oracle/multitour.py` repeats the backtest on the 40 synthetic tours (seeds 100-139), scoring each rule as top-5 precision minus that tour's random-pick base rate; the interval resamples whole tours. Lift over random in points (95% interval), and tours won:

| Ranking rule | Drift 0.7 | Tours won | No drift | Tours won |
|---|---|---|---|---|
| Due heuristic (old default) | -1.35 (-2.24 to -0.50) | 35% | -6.48 (-6.98 to -6.04) | 0% |
| Longest gap | -0.30 (-0.96 to +0.34) | 48% | -6.37 (-6.88 to -5.86) | 0% |
| Recency probability | +3.76 (+3.11 to +4.39) | 100% | +3.82 (+3.33 to +4.36) | 100% |

Finding: the suggestive single-tour result is confirmed, and it is smaller than first measured (+3.8 points, not +6.5). Recency-probability ranking beats a random rotating pick on all 40 tours, with or without drift. The old "due" rule is reliably worse than random (slightly with drift, badly without), and longest-gap is no better than random with drift and badly worse without. The lesson is that "absent for a while" signals a song is leaving rotation, not that it is overdue, at least in this generator. Caveat: synthetic tours only; a real band with a genuine rotation cycle could reverse this. `SetlistModel.surprise_candidates` is still unchanged.

### Analog model: do similar shows predict what comes next?

`AnalogModel` (`oracle/analog.py`) finds earlier shows that looked like the latest one (Jaccard similarity, raised to the 4th power), averages the shows that followed them, and blends that 50/50 with the recency probability. It targets bands that cycle through setlist templates, which neither recency nor carry-over can see. `generate_cyclic_tour` makes such tours: `period` fixed templates used in turn, with each song swapped for a random other song with probability `noise`. The blend, sharpness and decay were fixed before testing (I did try sharpness 1 and blend 0.25 as sensitivity checks; they were worse on the rest regimes and slightly worse on drift tours, so I kept the defaults). 40 tours per row (seeds 300-339), difference vs recency in overlap points, 95% interval over tours:

| Cycle length | Noise | Recency overlap | Analog vs recency | Tours won |
|---|---|---|---|---|
| 2 | 0 | 56.9% | +43.12 (+40.00 to +46.56) | 100% |
| 2 | 0.1 | 66.4% | +24.45 (+22.14 to +27.13) | 100% |
| 2 | 0.3 | 65.8% | +3.30 (+2.36 to +4.18) | 88% |
| 3 | 0 | 74.9% | +24.50 (+22.40 to +26.68) | 98% |
| 3 | 0.1 | 71.0% | +15.25 (+13.47 to +17.11) | 98% |
| 3 | 0.3 | 62.4% | +3.30 (+2.61 to +4.03) | 92% |
| 4 | 0 | 65.2% | +33.08 (+30.25 to +35.96) | 100% |
| 4 | 0.1 | 65.3% | +18.74 (+16.67 to +20.94) | 100% |
| 4 | 0.3 | 61.2% | +2.80 (+2.19 to +3.45) | 88% |

Where there is no cycle it does no harm: on the 40 drift tours (seeds 100-139) it differs from recency by -0.03 (-0.33 to +0.25) points, with no drift +0.01 (-0.21 to +0.25), and on the sample tour it recovers 75.4% vs 75.5%. It also helps on the rest regime from earlier, since "what followed a similar show" captures rest too: +4.28 (+3.62 to +4.94) at rest 0.5, +13.69 at rest 0.8, +40.26 at rest 1.0 (for comparison, per-song carry-over gets +8.0, +23.4 and +46.9 at those rest levels, the selector +7.0, +21.9 and +42.0, and the pooled factor +9.7, +19.7 and +40.5, so analog is the weakest of the rest-aware models except at rest 1.0, where it is level with the pooled factor).

Finding: a clear win where the structure exists, a tie where it does not. The gains are large because the generator contains exactly the cycle being searched for, so they say what the idea can do, not that real tours cycle. Real tours may have no template cycle at all; the transferable result is that the model is safe (ties recency) when the cycle is absent. Synthetic tours only.

### Explanations ("why this song?")

`oracle/explain.py` gathers per-pick evidence from the shows (play count, recent appearances, shows since last played, recency-weighted probability) and renders it as a sentence. `TemplateExplainer` works offline and is what the site uses. `GeminiExplainer` asks an LLM to rephrase the same facts, takes an injectable `generate` callable, and falls back to the template when there is no `GEMINI_API_KEY` or the call fails. Because the numbers come from code, not from the model, an explanation cannot invent statistics.

This changes no predictions, so there is nothing to backtest: it is a presentation feature. The Gemini path is only unit-tested against a mock and has not been run against the real API.

### Calendar-time decay (days off)

Recency counts shows, so a three-week break costs nothing. `CalendarRecencyModel` halves a show's weight every h calendar days. Tested on 40 synthetic tours per row with irregular dates (1-day gaps, or 2-14 day breaks for 30% or 60% of gaps), where setlist drift follows either the calendar or the show count. Overlap difference vs show-count recency, points (95% interval over tours):

| Regime | 2 days | 4 days | 8 days |
|---|---|---|---|
| Drift by calendar, 30% breaks | -0.38 (-0.80 to +0.03) | +0.03 (-0.32 to +0.37) | +0.29 (-0.01 to +0.56) |
| Drift by calendar, 60% breaks | -0.49 (-0.87 to -0.14) | -0.19 (-0.56 to +0.15) | +0.09 (-0.29 to +0.42) |
| Drift by show count, 30% breaks | -0.33 (-0.70 to +0.03) | -0.10 (-0.36 to +0.15) | -0.05 (-0.31 to +0.22) |
| Drift by show count, 60% breaks | -0.70 (-1.05 to -0.34) | -0.34 (-0.70 to +0.01) | -0.01 (-0.32 to +0.29) |

A tie at best: no half-life reliably beats show-count recency, and short half-lives are worse. Not evidence against the idea for real tours, where a break may coincide with a setlist change; the synthetic drift is gradual.

### Probability quality: Brier and log loss, not just overlap

Overlap only checks the top-k ranking, so two models can tie on picks while giving different probabilities. `oracle/probscore.py` scores every model's per-song play probability on each held-out show (Brier and clipped log loss) over 40 synthetic tours, paired on identical folds, with a bootstrap interval over tours. Differences vs recency (decay 0.85), times 1000, positive means worse:

| Regime, metric | Freq. | Decay 0.7 | Decay 0.95 | Shrunk s=2 | Ensemble | Carry-over | Trend | Pooled carry-over |
|---|---|---|---|---|---|---|---|---|
| Drift, Brier (recency 0.199) | +19.9 | +8.7 | +8.1 | +1.5 | +3.1 | +4.3 | +5.1 | +0.4 (ties) |
| Drift, log loss (recency 0.598) | +40.1 | +44.3 | +13.8 | +1.3 | +8.0 | +4.5 | +18.5 | -0.4 (ties) |
| Stationary, Brier (recency 0.159) | +6.5 | +9.1 | +1.6 | -0.4 | +1.3 | -3.7 | +6.0 | +1.7 |
| Stationary, log loss (recency 0.506) | +6.3 | +54.2 | -4.5 | -5.6 | +1.3 | -17.6 | +19.8 | +4.2 (ties) |

With drift nothing reliably beats recency at 0.85 on either loss. Without drift, carry-over and shrinkage give better probabilities, and carry-over's Brier gain is the largest, even though it only tied recency on overlap there. So overlap hides some real differences in probability quality. All numbers are from synthetic tours and say nothing yet about real tours.

### Ranking quality: average precision and AUC

Overlap fixes the set size to the true length and Brier/log loss judge calibration; neither says how well a model orders *all* candidate songs. `oracle/ranking.py` ranks every song seen so far by each model's probability on each held-out show and scores it with average precision (AP) and ROC AUC (tied scores get no credit for list order). Over 40 synthetic tours, paired on identical folds, score difference vs recency (decay 0.85) in percentage points, with a bootstrap interval over tours:

| Regime, metric | Recency | Freq. | Decay 0.7 | Decay 0.95 | Shrunk s=2 | Ensemble | Carry-over | Trend | Pooled carry-over |
|---|---|---|---|---|---|---|---|---|---|
| Drift, AP | 0.845 | -3.64 | +0.14 | -1.31 | -0.42 | -0.49 | -0.26 | -0.05 (ties) | -0.17 |
| Drift, AUC | 0.724 | -5.35 | -0.02 (ties) | -2.47 | -0.61 | -0.66 | -0.92 | -0.19 (ties) | +0.02 (ties) |
| Stationary, AP | 0.868 | -2.12 | -0.05 (ties) | -0.82 | -0.29 | -0.41 | +0.54 | -0.27 | -0.41 |
| Stationary, AUC | 0.839 | -1.17 | -0.41 | -0.78 | -0.19 | -0.29 | +0.39 | -0.59 | -0.36 |

The ranking view agrees with overlap and the probability losses. With drift nothing beats recency at 0.85 (decay 0.7 is +0.14 AP, interval +0.03 to +0.26, a tiny gain that wins on only 62% of tours), and frequency and slow decay lose clearly. Without drift only carry-over improves the ranking (+0.5 AP, +0.4 AUC, better on 70-82% of tours); shrinkage and the ensemble are slightly worse here, though they had better probabilities. No new model, and all numbers are from synthetic tours.

### Conformal shortlists: promise a recall instead of a size

`oracle/shortlist.py` picks a target recall (80%, 90%, 95%) and sets the probability cut-off from the recency model's own earlier walk-forward folds (split-conformal quantile, no look-ahead). Recall counts songs already seen on the tour. Mean over 40 synthetic tours (seeds 800-839):

| Tours | Target | Achieved recall | Shortlist size | Top-k recall, same size |
|---|---|---|---|---|
| Drift 0.7 | 80% | 81.4% | 11.5 | 81.3% |
| Drift 0.7 | 90% | 91.9% | 13.6 | 91.8% |
| Drift 0.7 | 95% | 96.4% | 14.7 | 96.0% |
| Stationary | 80% | 82.3% | 8.9 | 83.2% |
| Stationary | 90% | 90.5% | 10.6 | 90.7% |
| Stationary | 95% | 94.8% | 13.0 | 94.8% |

The coverage promise holds (within about 1.5 points, slightly conservative with drift). It is not a better ranking: a fixed top-k of the same average length recalls the same amount (within 1 point), so the value is knowing how long the list must be, not extra hits. Synthetic data only.

### Interactive explorer

The site now has a "Try it" panel: sliders choose which show to predict and the recency decay, and the page shows the predicted setlist beside the real one with hits, misses and extras marked. It runs client-side from `oracle/explorer.js`, a port of `RecencyModel`. This changes no model, so there is no backtest number; the check is parity: `tests/test_explorer.py` runs the JS under node and requires the same setlist and probabilities (to 1e-12) as the Python model across several seeds, show indices and decays, including Python's round-half-to-even set length. Example from the page on the synthetic tour: show 35 at decay 0.85 recovers 8 of 10 songs; show 21 at decay 0.6 recovers 9 of 12.

**Bring your own tour.** The panel also has a "Use your own tour" section: choose a JSON file or paste it (same shape as `data/sample_tour.json`; `date` and `city` optional, at least 5 shows). It is parsed and validated in the page with `parseTour` (clear errors for bad JSON, missing or empty `songs`, non-string songs), sorted by date when every show has one, and the slider's last position predicts the next, unplayed show. A whole-tour backtest at the chosen decay is shown using `backtestRecency`, which the tests require to equal Python's `evaluate.compare` overlap to 1e-12 (set length given, 5 shows of warm-up). On the synthetic tour at decay 0.85 it reports 76% of songs recovered over 31 shows. Everything runs locally in the browser; nothing is uploaded. No model changed, so no new accuracy claim.

## How it works (v0.1)

- **Play rate**: fraction of shows a song appears in. High means a staple.
- **Typical position**: average normalized slot in the set (0 = opener, 1 = closer).
- **Prediction**: take the most likely songs for the typical set length, ordered by typical position.
- **Surprise candidates**: songs that are played sometimes but have been absent recently, so they are "due".
- **Backtest**: predict each show from only the shows before it and report how much of the real setlist was recovered.

## Roadmap

Plan for depth with real data, not more models on synthetic data:

- [x] 1. Real data: The 1975, *Still... At Their Very Best* (63 shows) saved in `data/real/the_1975.json`
- [x] 2. Real results: backtest on the real tour (repeating the last show wins; tuned recency ties it)
- [x] 3. Demo page rebuilt around the real tour; synthetic material moved to a labelled section
- [x] 4. README rewritten in plain language
- [x] 5. Second real artist: Harry Styles, *Love on Tour*, compared with The 1975
- [x] 6. Third real artist: Sabrina Carpenter, *Short n' Sweet Tour* (ties the last-show baseline, like The 1975)
- [ ] 7. Next artist: The Weeknd

Done earlier (all on synthetic data, so treat the conclusions as untested on real tours):

- [x] Baseline frequency/position model + backtest
- [x] Recency-weighted probabilities (tours drift)
- [x] Markov ordering model, compared in the backtest (does not beat the baseline on synthetic data)
- [x] Calibration: reliability bins and Brier score
- [x] Per-slot model: opener and closer predicted separately (ties the recency model on synthetic data; encore/surprise slots still open)
- [x] Recalibrate probabilities (isotonic regression, evaluated out-of-sample): small gain only
- [x] Trend forecast: extrapolate each song's rate with a weighted line (ties recency on synthetic data)
- [ ] Small transformer over song sequences, only if real data shows order structure
- [x] Explanations for each pick ("why this song?"): evidence computed from the shows, offline template explainer, optional Gemini rephrasing behind an injectable interface (tested with a mock; no live Gemini call has been made)
- [x] City effects: do tours rotate songs by region? (shrunk per-city model; loses to recency on synthetic data, which has no regional structure)
- [x] Tune the recency decay without leakage (inner walk-forward; ties the fixed 0.85 on synthetic data)
- [x] Error analysis: reachable vs unreachable misses, most-missed songs (shown on the site)
- [x] Set-length forecasting: predict how many songs, score the full pipeline with F1 (recency-aware forecast nearly matches knowing the true length; shown on the site)
- [x] Backtest the surprise-candidate feature (the old "due" rule does not beat random; recency ranking does by ~6.5 points, within noise-ish; shown on the site)
- [x] Carry-over model: does playing a song last night change tonight's odds? (loses to recency on synthetic data; shown on the site)
- [x] Paired-bootstrap significance of every model vs recency (only recency > frequency is reliable; shown on the site)
- [x] Expected-F1 set-size selection, no length forecast needed (+3.8 F1 points over the decayed-length pipeline, interval excludes 0; shown on the site)
- [x] Multi-timescale ensemble of recency models (ties recency on overlap, slightly worse Brier on synthetic data; shown on the site)
- [x] Learned logistic-regression stacker over recency features (loses slightly to recency on synthetic data; shown on the site)
- [x] Expected-F1 sizing on isotonic-recalibrated probabilities (ties raw sizing, +0.4 F1 points, interval includes 0; shown on the site)
- [x] Multi-tour robustness study: every model vs recency on 40 independent synthetic tours, with and without drift (alternatives are reliably slightly worse with drift; shown on the site)
- [x] Multi-tour check of expected-F1 sizing: +5.2 F1 points over the decayed-length pipeline with drift, +3.1 without, winning on all 40 tours (shown on the site)
- [x] Multi-tour check of surprise candidates: recency ranking beats random by +3.8 points on all 40 tours; the old "due" rule is worse than random (shown on the site)
- [x] Multi-tour check of recalibrated sizing: no gain with drift (+0.2 points, interval includes 0), slightly worse without (-0.4); shown on the site
- [x] Decayed-position ordering: order by recency-weighted mean slot (ties recency on synthetic data, no within-set drift to exploit; shown in the comparison table)
- [x] Small web UI: an in-browser explorer on the site (pick any show and a decay, see predicted vs actual setlist); JS port of the recency model in `oracle/explorer.js`, tested against the Python model under node
- [x] Richer web UI: load your own tour JSON (file or paste) in the browser, predict its next unplayed show, and see a whole-tour backtest at the chosen decay; input validation and the JS backtest are tested under node against the Python `compare`. Nothing is uploaded to a server
- [x] Rotating-tour regime (bands that rest songs): carry-over beats recency by +8 to +47 points as rest strength grows, and recency drops below plain frequency; synthetic by construction, shown on the site
- [x] Regime-adaptive model: choose recency or carry-over by inner walk-forward (limits carry-over's drift losses, keeps most of its rest-regime gain, never beats the best fixed choice; shown on the site)
- [x] Pooled carry-over factor (one shared repeat multiplier, no model selection): ties recency without rest, beats the selector at rest 0.5 (+9.7 vs +7.0), loses to it at rest 0.8 and 1.0; shown on the site
- [x] Naive floor baselines (repeat last show, unweighted last-5 window) across drift, stationary, rotating and cyclic regimes: repeating the last show is always worse than recency (-2 to -17 points); the last-5 window is within 0.4 points of recency on drift/stationary tours, +2.6 to +6.8 on rotating tours, -1.2 on noisy cyclic tours; shown on the site
- [x] Cold-start learning curve: overlap by history size (2-4, 5-9, 10-19, 20-35 shows) over 40 tours; with drift, frequency falls from 76.9% to 69.7% as history grows while recency stays at 74-77%; shown on the site
- [x] Change-point recency for abrupt setlist overhauls (new tour leg): restarts history after two low-overlap shows; +2.7 to +3.3 points over recency on every one of 40 shift tours, but only ~0.4 to 0.5 over auto-tuned decay, and ties recency without a shift; shown on the site

- [x] Shrunk recency (decayed rate pulled toward each song's all-time rate): negative result, -0.2 to -0.7 points vs recency on drift tours (stronger shrinkage is worse), +0.3 to +1.5 on rotating tours; shrinking toward one shared rate is rank-invariant (exactly 0.0); shown on the site
- [x] Calendar-time decay (half-life in days, for tours with days off): tie at best on synthetic gapped tours, best half-life +0.3 points (interval touches 0), short half-lives -0.4 to -0.7; shown on the site
- [x] Probability-quality leaderboard: Brier and log loss of every probability model over 40 tours (recency 0.85 is unbeaten with drift; carry-over and shrinkage win on stationary tours; shown on the site)
- [x] Ranking-quality leaderboard: average precision and ROC AUC of every probability model over 40 tours (agrees with overlap and the losses: recency 0.85 unbeaten with drift, only carry-over better without; shown on the site)
- [x] Conformal shortlists: choose a target recall and set the probability cut-off from earlier folds; achieved recall lands within ~1.5 points of target on 40 tours, but ties a same-length top-k list (informative calibration, no ranking gain; shown on the site)

## Config

Copy `.env.example` to `.env` and add `GEMINI_API_KEY`. The key is read from the environment and never committed.

## Live site

https://kavya-3008.github.io/concert-setlist-oracle/ (regenerate with `PYTHONPATH=. python3 scripts/build_site.py`)
- [x] Analog model (successors of similar shows) on cyclic-template tours: +3 to +43 points over recency when a cycle exists, ties recency on drift tours and the sample tour; shown on the site
