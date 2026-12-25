# Benchmarks

How faint a planet does a search engine of faintpath find? These benchmarks answer with measured numbers, always on the same images and the same synthetic planets, so that every change of an engine can be judged.

## Method

Each test field is a square of 10.35′ with all SPHEREx images of bands 1 to 3 that show it. For one visit of the telescope the bench

1. gives the images to the engine. The engine knows nothing about the test;
2. cuts the visit into four blocks of time, gives them another order and searches, 200 times. No real object can be followed then, so everything found is false. Inside a block nothing changes, because errors that stay for days must stay together. The signal that only 5 % of these empty searches reach is the **alarm level**;
3. searches the real images. A candidate above the alarm level is a **false candidate**, because no unknown object is expected in these fields;
4. adds 2,000 synthetic planets to the original pixels, five at a time, and searches again. A planet counts as found if a candidate above the alarm level lies within 15.4″ (2.5 pixels) of its true place;
5. fits the share of planets found as a function of their brightness. The score is the V magnitude at which **half of the planets are found**.

The synthetic planets are at 80 to 500 AU, have the colour of the Sun, and move as seen from the spacecraft. There are two populations:

- **any orbit**: every direction and every speed that keeps a planet in the Solar System. This is the main score.
- **near-circular orbit**: the speed of a circular orbit, in a direction within 30° of the ecliptic. This is easier.

The uncertainty is the 68 % range from 200 random selections of the planets and of the empty searches. In 600 simulated benches with a known answer, this range contained the true depth in 66 to 70 % of the cases. The depth at which 80 % are found is less reliable: 57 to 68 %, and up to 0.04 mag too deep beside a very bright star.

## Run it

```bash
faintpath bench fetch            # once, 0.5 GB of disk
faintpath bench run --engine fixed-sky --out new.json
faintpath bench compare benchmarks/results/fixed-sky.json new.json
```

There are two engines, `baseline` and `fixed-sky`. All six fields take about 10 minutes with the baseline and up to two hours with `fixed-sky`, with seven processes and 16 GB of memory.

`--quick` gives a first impression with fewer planets. Two engines are compared on identical planets, so a change of a few hundredths of a magnitude is visible. A change counts as *better* or *worse* if it exceeds twice its uncertainty. A verdict can still be wrong by chance, so a single *better* among twelve comparisons proves little. Look at all fields together.

## Fields

There are six kinds of sky: few, medium or many stars, near the ecliptic or far from it. Each kind has one open and one locked field. Three open fields were known before: the place of the dwarf planet Eris, a very bright star, and a part of the Milky Way. The other nine were drawn by chance, and [`choose_fields.py`](choose_fields.py) shows how. The definition of each field lists its images with a fingerprint of their pixels. If NASA changes an image, `fetch` reports it instead of silently producing other scores.

The **locked fields** are for final checks only, for example before a release. Whoever improves an engine with their help makes them useless. `faintpath bench run --locked REASON` writes every use into a list next to the results before it starts. For the results in this repository that is [results/locked-fields.md](results/locked-fields.md).

## Scores

V magnitudes, bigger is better, with 2,000 planets for each population and field. `faintpath bench show benchmarks/results/fixed-sky.json` prints the complete table.

### Fixed-sky engine

This engine explains all images of a field with a sky in which nothing moves, and searches what remains along all orbits between 80 and 500 AU that are bound to the Sun. Measured on 25 December 2026.

| Field | Half found, any orbit | Better than the baseline by | Half found, near-circular orbit | All planets found, any orbit | False candidates |
|---|---|---|---|---|---|
| few-stars-near | 20.24 (+0.04 −0.03) | 0.73 (+0.05 −0.04) | 20.24 (+0.02 −0.03) | 81 % | none |
| few-stars-far | 20.52 ± 0.03 | 1.09 (+0.06 −0.05) | 20.55 (+0.03 −0.02) | 85 % | none |
| medium-stars-near | 20.02 (+0.01 −0.03) | 1.80 (+0.04 −0.06) | 19.95 (+0.02 −0.03) | 77 % | 1 (6.2σ, level 6.2σ) |
| medium-stars-far | 20.47 (+0.02 −0.03) | 1.11 ± 0.05 | 20.49 ± 0.02 | 84 % | none |
| many-stars-near | 19.92 (+0.02 −0.03) | 1.36 (+0.03 −0.04) | 19.89 (+0.02 −0.03) | 76 % | none |
| many-stars-far | 19.61 (+0.03 −0.02) | 2.83 (+0.08 −0.10) | 19.61 (+0.04 −0.03) | 71 % | 1 (6.7σ, level 6.5σ) |

The dwarf planet Eris is found with 18.8σ, 0.3″ from its true place.

How well the fixed sky is explained, in the searched visit of each field:

| Field | 68 % of all places are within, detectors 1 / 2 / 3 | Light a planet loses, typical | Light lost by one in ten, more than |
|---|---|---|---|
| few-stars-near | 0.97 / 0.96 / 0.96 σ | 14 % | 22 % |
| few-stars-far | 0.97 / 0.97 / 0.96 σ | 7 % | 10 % |
| medium-stars-near | 0.96 / 0.96 / 0.96 σ | 21 % | 26 % |
| medium-stars-far | 0.96 / 0.97 / 0.97 σ | 11 % | 12 % |
| many-stars-near | 0.95 / 0.94 / 0.95 σ | 27 % | 34 % |
| many-stars-far | 0.96 / 0.96 / 0.94 σ | 23 % | 28 % |

The first column would be 1.00 σ for pure noise. It is measured in single images, at least 49″ away from stars brighter than magnitude 13. The other two come from 80 planets of magnitude 19, whose light the model partly takes for fixed light. The scores above contain this loss already.

What the scores say:

- **All possible orbits are searched.** The version of 24 December tried 66 orbits, and found half of the planets at 19.88, 19.79, 19.66, 19.81, 19.45 and 18.90 (fields in the order of the table). The new search is 0.36 to 0.73 mag deeper, most of all far from the ecliptic, where one visit lasts 40 to 45 days. Any orbit and near-circular orbits now give the same depth.
- **Bright planets are not lost any more.** Of 9,204 planets brighter than magnitude 17.5, 9,197 are found, before 8,717. Five of the seven others leave the field during the visit.
- **Both false candidates are only just above their level, and both are no planets.** The level is made so that 5 % of empty searches exceed it. Two or more in six fields are then expected in 3 % of all cases, so the real images may have slightly more strong signals than the mixed-up ones. No known object is at either place. The Zwicky Transient Facility has 23 and 8 images from the same days. Along the two paths they show nothing, with a noise of 1.3 to 1.9 µJy, where 32 and 50 µJy would be expected from a body in sunlight.
- Trying many more orbits gives chance more opportunities. The level rose from 5.1 to 5.7σ to 6.0 to 6.6σ. The scores contain this.
- **Single images still contain events that are not noise**, many of them probably cosmic rays: 0.1 to 21 of 10,000 places are beyond 5σ. At least 88 % of them appear in one image only. Because one image adds at most 4σ, only 1 of about 181,000 places remains beyond 5σ when the visit is added up.
- The surroundings of bright stars stay the weakest point. The 181,000 places above leave out 30″ around stars brighter than magnitude 12. Of 2,211 such places 2 are beyond 5σ, both in *medium-stars-near*. The strongest is 8.3σ.

### Baseline engine

The simple engine that everything is compared with. Measured on 25 December 2026.

| Field | Half found, any orbit | Half found, near-circular orbit | All planets found, any orbit | False candidates |
|---|---|---|---|---|
| few-stars-near | 19.42 (+0.04 −0.01) | 19.65 ± 0.02 | 63 % | none |
| few-stars-far | 19.35 (+0.05 −0.04) | 19.79 ± 0.03 | 51 % | none |
| medium-stars-near | 18.14 (+0.07 −0.05) | 18.33 ± 0.02 | 38 % | 1 (12.0σ, level 11.9σ) |
| medium-stars-far | 19.32 (+0.05 −0.04) | 19.75 (+0.03 −0.04) | 56 % | none |
| many-stars-near | 18.63 (+0.03 −0.02) | 18.81 ± 0.02 | 54 % | none |
| many-stars-far | never | 17.04 (+0.07 −0.02) | 8 % | none |

The dwarf planet Eris crosses *few-stars-near*. The engine finds it with 11.7σ, 2.3″ from its true place.

What the scores say about this engine:

- The sky matters more than anything else. In *many-stars-far*, a dense part of the Milky Way, false signals reach 11.8σ, and never half of the planets are found, however bright they are.
- Far from the ecliptic one visit lasts 40 to 45 days, and the 66 trial orbits are too few for it. In *few-stars-far* and *medium-stars-far* 27 and 17 % of the planets brighter than magnitude 17.5 are lost.
- Very bright planets are found a little less often than fainter ones in some fields, probably because the engine rejects outlying pixels.

### Can the bench see a small change?

The baseline engine was changed so that it loses 10 % of the light of every planet. In theory that costs 0.11 mag. Measured on 23 December 2026, when the empty searches still mixed the times of all images.

| Field | Change, any orbit | Change, near-circular orbit |
|---|---|---|
| few-stars-near | −0.11 (+0.03 −0.01), worse | −0.09 ± 0.02, worse |
| few-stars-far | −0.10 (+0.03 −0.04), worse | −0.13 (+0.02 −0.01), worse |
| medium-stars-near | −0.14 (+0.05 −0.02), worse | −0.11 (+0.01 −0.02), worse |
| medium-stars-far | −0.09 (+0.03 −0.02), worse | −0.09 (+0.01 −0.03), worse |
| many-stars-near | −0.13 ± 0.02, worse | −0.14 (+0.03 −0.01), worse |
| many-stars-far | −0.05 ± 0.04, same | −0.11 (+0.02 −0.03), worse |

So a change of 10 % is seen in every field, but in *many-stars-far* only with near-circular orbits. The same engine tested twice gives exactly the same answers.

## Star shapes

`star_shapes.py` is not a benchmark of the search. It makes `src/faintpath/star_shapes.npz`: the correction of NASA's star shapes, how the light depends on the place inside a pixel, and the brightness scale. It also makes `src/faintpath/halo.npz`: the light that bright stars spread beyond the 7 × 7 pixels of their shape, between 1 % (detector 2) and 3 % (detector 6) of all their light. It needs about an hour and must run again when NASA publishes new star shapes. Until then the software refuses images that were made with other shapes.

```console
uv run python benchmarks/star_shapes.py learn 1 2 3 4 5 6
uv run python benchmarks/star_shapes.py scale STAR ...
uv run python benchmarks/star_shapes.py halo 1 2 3 4 5 6
uv run python benchmarks/star_shapes.py finish
```

The names of the standard stars are in the file. None of the places used for learning is a test field.
