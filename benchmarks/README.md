# Benchmarks

How faint a planet does a search engine of faintpath find? These benchmarks answer with measured numbers, always on the same images and the same synthetic planets, so that every change of an engine can be judged.

Synthetic planets are made by us, so they could share a mistake with the search. Therefore the software is also tested with [every known distant body that is bright enough](known-worlds.md).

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

## Known worlds

`faintpath bench worlds` searches for real bodies as if nobody knew them, and compares the number found with the number that the limits promise. [The table](known-worlds.md) shows every search with version 0.2.0, also the misses. A [job on GitHub](../.github/workflows/worlds.yml) looks every week for new images and new bodies, and keeps the newest table and every single result in the release [known-worlds](https://github.com/DHBhensdadia/faintpath/releases/tag/known-worlds).

```bash
faintpath bench worlds plan worlds                  # which bodies, which visits
faintpath bench worlds run worlds                   # hours, or use --part 1/10
faintpath bench worlds show worlds --out table
```

## Evidence for candidates

`faintpath evidence` says whether a candidate is real. `faintpath bench evidence` measures how often it is wrong, with three kinds of signals from the stored searches for known worlds:

1. **Known bodies.** The command is not told their names, and has to find them again in the images of ZTF and in other visits.
2. **Signals that chance explains.** All signals that are no known body, and that fewer than half of all empty searches show. They should be called "no body".
3. **Planted bodies.** They have random orbits between 80 and 500 AU and signals of 6.5 to 11 σ, and are put into the pixels of every visit. In each other visit they are a little brighter or fainter (14 %), like real bodies that rotate. No other telescope can see them, so ZTF is not asked.

A [job on GitHub](../.github/workflows/evidence.yml) does this for all searches. It is started by hand, because it needs about 80 hours of computing.

```bash
faintpath bench evidence run searches answers --part 1/40     # files of searches, from the release
faintpath bench evidence show answers --out table
```

## Run it

```bash
faintpath bench fetch            # once, 0.5 GB of disk
faintpath bench run --engine fixed-sky --out new.json
faintpath bench compare benchmarks/results/fixed-sky.json new.json
```

There are two engines, `baseline` and `fixed-sky`. All six fields take about 10 minutes with the baseline and up to two hours with `fixed-sky`, with seven processes and 16 GB of memory. For the very dense *locked-many-stars-near* use `--processes 1`: its data only just fit into this memory, and more processes are slower.

`--quick` gives a first impression with fewer planets. Two engines are compared on identical planets, so a change of a few hundredths of a magnitude is visible. A change counts as *better* or *worse* if it exceeds twice its uncertainty. A verdict can still be wrong by chance, so a single *better* among twelve comparisons proves little. Look at all fields together.

Look also at the two lines below the table. They count the planets that one engine finds clearly (1.5 times the alarm level) and the other one loses. A few bright planets among thousands do not change the depth, but losing them is a mistake.

## Fields

There are six kinds of sky: few, medium or many stars, near the ecliptic or far from it. Each kind has one open and one locked field. Three open fields were known before: the place of the dwarf planet Eris, a very bright star, and a part of the Milky Way. The other nine were drawn by chance, and [`choose_fields.py`](choose_fields.py) shows how. The definition of each field lists its images with a fingerprint of their pixels. If NASA changes an image, `fetch` reports it instead of silently producing other scores.

The **locked fields** are for final checks only, for example before a release. Whoever improves an engine with their help makes them useless. `faintpath bench run --locked REASON` writes every use into a list next to the results before it starts. For the results in this repository that is [results/locked-fields.md](results/locked-fields.md).

## The same result on other computers

[`results/eris.zip`](results/eris.zip) is a stored search for Eris, made on a Mac with an ARM processor. A [job on GitHub](../.github/workflows/repeat.yml) does it again on Linux, with processors from Intel or AMD and from ARM. Anybody can do the same:

```bash
faintpath results repeat benchmarks/results/eris.zip
```

Measured on 28 December 2026 with version 0.2.0:

| | Mac, ARM | Linux, Intel or AMD | Linux, ARM |
|---|---|---|---|
| Candidates | 1 | 1 | 1 |
| Signal of Eris | 19.46 σ | 19.42 σ | 19.44 σ |
| Its place, compared with the Mac | | 0.06″ away | 0.01″ away |
| Signal that chance reaches | 6.59 σ | 6.61 σ | 6.61 σ |
| Half of the planets found | V 20.162 ± 0.026 | V 20.153 | V 20.155 |
| Nine of ten of the planets found | V 19.990 ± 0.018 | V 19.972 | V 19.979 |
| `repeat` says | | not the same | the same |

On the same computer every number is the same in every digit. Another processor rounds the last digit differently, and then a few pixels fall to the other side of a border, for example the one that decides whether a pixel is an outlier. A synthetic planet beside such a pixel needs up to 10 % more or less light, and one planet can move the limit to the next one. The weak signals behind the candidates are noise, and which of them are just strong enough for the list changes as well: 23 on the Mac, 23 and 22 on Linux.

`repeat` calls two results the same if they have the same candidates, with signals that differ by less than 0.2 σ and places by less than 1″, if the signal that chance reaches differs by less than 0.1 σ, and if no limit differs by more than its uncertainty. On Linux with Intel or AMD the last limit misses this by a little: it differs by 0.019 mag, and its uncertainty is 0.018. We did not change the rule for that.

**How usual is this?** We drew 16 of the 217 searches for [known worlds](known-worlds.md) by chance and did them again. They were made on Linux with Intel or AMD, and repeated on the Mac. All 16 are the same by this rule. Signals differ by at most 0.11 σ, places by 0.25″, the signal that chance reaches by 0.04 σ, and the limits by about half of their uncertainty at most (0.02 mag for half of the planets). A body exactly at its limit can still be found on one computer and missed on another. This happened once in the 217 searches, with 2004 PF115.

## Scores

V magnitudes, bigger is better, with 2,000 planets for each population and field. `faintpath bench show benchmarks/results/fixed-sky.json` prints the complete table.

### Fixed-sky engine

This engine explains all images of a field with a sky in which nothing moves, and searches what remains along all orbits between 80 and 500 AU that are bound to the Sun. Measured on 28 December 2026.

| Field | Half found, any orbit | Better than the baseline by | Half found, near-circular orbit | All planets found, any orbit | False candidates |
|---|---|---|---|---|---|
| few-stars-near | 20.22 (+0.02 −0.03) | 0.80 (+0.02 −0.05) | 20.22 (+0.02 −0.04) | 80 % | none |
| few-stars-far | 20.52 (+0.04 −0.03) | 1.17 (+0.05 −0.06) | 20.53 (+0.05 −0.02) | 85 % | none |
| medium-stars-near | 19.98 ± 0.02 | 1.85 (+0.04 −0.08) | 19.93 (+0.02 −0.03) | 76 % | none |
| medium-stars-far | 20.43 (+0.02 −0.03) | 1.11 (+0.04 −0.06) | 20.44 ± 0.02 | 83 % | none |
| many-stars-near | 19.88 (+0.02 −0.03) | 1.25 ± 0.04 | 19.87 ± 0.02 | 74 % | none |
| many-stars-far | 19.53 ± 0.03 | the baseline never finds half | 19.53 (+0.04 −0.03) | 69 % | none |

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

- **All possible orbits are searched.** Any orbit and near-circular orbits give the same depth, also far from the ecliptic, where one visit lasts 40 to 45 days.
- **Bright planets are not lost.** Of 9,204 planets brighter than magnitude 17.5, 9,183 are found.
- **No false candidate is left.** The version of 25 December had two, and it was too optimistic about chance: its empty searches mixed the times of all images, and that destroys errors that stay for days. With the empty searches of today both would have been below the level.
- **The level is honest now, and the depth is the same or better.** With the empty searches of today, the version of 25 December finds half of the planets at 20.23, 20.23, 19.94, 20.39, 19.90 and 19.54 (fields in the order of the table). In *few-stars-far* it would need 8.9σ instead of 6.4σ. Three causes of false signals are gone since then: electronic copies of bright stars, the short trail beside them, and noise that was stated too low at difficult places. Leaving out the trail costs 0.01 mag at most.
- **Single images still contain events that are not noise**, many of them probably cosmic rays: 0.1 to 21 of 10,000 places are beyond 5σ. At least 88 % of them appear in one image only. Because one image adds at most 4σ, only 1 of about 181,000 places remains beyond 5σ when the visit is added up.
- The surroundings of bright stars stay the weakest point. The 181,000 places above leave out 30″ around stars brighter than magnitude 12. Of 2,211 such places 2 are beyond 5σ, both in *medium-stars-near*. The strongest is 8.3σ.

### Locked fields

Nobody looked at these six fields while the software was made. They were used twice: for version 0.1.0 on 26 and 27 December 2026, and for version 0.2.0 on 28 December 2026, each time with the final search. The table shows version 0.2.0. `faintpath bench show benchmarks/results/locked-fixed-sky.json` prints the complete table.

| Field | Half found, any orbit | Half found, near-circular orbit | All planets found, any orbit | False candidates |
|---|---|---|---|---|
| locked-few-stars-near | 20.44 (+0.02 −0.03) | 20.46 ± 0.02 | 84 % | none |
| locked-few-stars-far | 20.54 ± 0.03 | 20.57 (+0.01 −0.04) | 85 % | none |
| locked-medium-stars-near | 20.35 (+0.03 −0.02) | 20.36 (+0.03 −0.02) | 82 % | none |
| locked-medium-stars-far | 20.38 (+0.02 −0.04) | 20.33 (+0.02 −0.04) | 83 % | 1 (6.5σ, level 6.37σ) |
| locked-many-stars-near | 18.25 ± 0.03 | 18.17 ± 0.03 | 49 % | none |
| locked-many-stars-far | 18.90 (+0.02 −0.03) | 18.91 (+0.02 −0.03) | 59 % | none |

- **Quiet and medium fields are about as deep as the open ones.** The engine was not tuned to its own test fields.
- **Bright planets are not lost here either.** Of 9,204 planets brighter than magnitude 17.5, 9,189 are found.
- **The Milky Way can be much harder than in the open fields.** *locked-many-stars-near* is 10° from the centre of the Milky Way. There the engine needs 13 GB of memory, and loses about two magnitudes against a quiet field.
- **Version 0.2.0 is as deep as version 0.1.0.** All twelve comparisons say "same", and of 15,928 planets that were clearly found, one is lost and seven are new. The largest difference is in *locked-many-stars-near*: 18.25 instead of 18.30 (change −0.05, +0.03 −0.01). The signals there are 1 % weaker, and the alarm level is 7.5σ instead of 7.2σ.
- **One false candidate in twelve fields.** The alarm level lets one in 20 empty searches pass, so 0.6 are expected. It is the same signal as with version 0.1.0. There, `faintpath search` found it with 6.3σ, said that chance alone reaches this in 8 of 100 searches, and did not call it a candidate.
- The first run stopped in *locked-many-stars-near*, because one image had too few usable pixels. The bench was repaired, and nothing else was changed.
- **The limits of a search agree with the bench here too.** For half of the planets they differ by 0.02 mag at most, and for nine of ten by 0.05 mag ([table](../README.md#what-would-have-been-found)). A first comparison gave limits that were 0.07 mag too good in *locked-many-stars-far*. The script of that comparison used pixels with faint copies of bright stars, which the search and the bench leave out. It was repaired, and all twelve fields were measured again. The software was not changed.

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

## Spectra

`spectra.py` compares [measured spectra](../README.md#measure-a-spectrum) with spectra of the Hubble telescope ([CALSPEC](https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/)). None of the eleven stars was used to set the brightness scale:

```console
$ uv run python benchmarks/spectra.py
Measured light / light seen by Hubble       D1       D2       D3       D4       D5       D6
1732526_stisnic_009                      0.987    0.985    0.986    0.986    1.000    1.009
1743045_stiswfcnic_001                   1.005    0.991    0.988    0.992    1.003    0.980
1812095_stisnic_008                      1.010    1.006    1.000    1.002    0.998    0.993
2m003618_stiswfcnic_006                  1.016    1.004    0.989      nan      nan      nan
2m055914_stiswfcnic_005                  0.992    0.951    0.965      nan      nan      nan
agk_81d266_stisnic_007                   0.989    0.998    0.997      nan      nan      nan
c26202_stiswfcnic_008                    0.998    0.996    1.051    1.112    1.142    1.377
g191b2b_stiswfcnic_004                   0.990    1.007    0.918    1.010    1.001    1.005
lds749b_stiswfcnic_001                   1.021    1.007    0.996    0.940    0.968    0.706
vb8_stiswfcnic_004                       1.023    1.031    0.997      nan      nan      nan
wd1057_719_stiswfcnic_001                0.980    0.981    1.046    1.024    0.920    1.285
middle                                   0.998    0.998    0.996    1.002    1.000    1.005
```

The Hubble spectra end near 2.5 µm. Beyond that, in detectors 4 to 6, the files have a calculated spectrum, or nothing (`nan`). The largest differences there belong to the three faintest stars, which have less than 0.4 mJy at these wavelengths. The largest one compared with its uncertainty is C26202 in detector 4: 1.11 ± 0.04. In detector 3, G191-B2B lies on the electronic copy of a bright star, and its uncertainty is 0.76.

It takes about half an hour. Each spectrum is stored, and is not measured again.

## Bright stars

`bright_stars.py` measures [stars that are too bright for a part of the camera](../README.md#stars-that-are-too-bright-and-images-that-are-disturbed), and compares them with their known light. It shows two numbers for each detector: the known light in Jy, and the measured one as a share of it. A `>` means that the star is refused, and that only a lower limit is given.

```console
$ uv run python benchmarks/bright_stars.py
Known light in Jy / measured share            D1            D2            D3            D4            D5            D6
bd60d1753_mod_007                    0.31  1.026   0.19  1.021   0.11  1.002   0.05  1.007   0.03  1.000   0.02  0.980
hd180609_mod_006                     0.45  1.023   0.31  1.015   0.17  1.004   0.08  1.007   0.05  1.003   0.04  0.980
hd116405_mod_006                     1.01  0.980   0.59  0.974   0.32  0.975   0.15  0.983   0.09  1.000   0.07  0.996
hd37725_mod_007                      1.31  0.964   0.91  0.989   0.52  0.964   0.25  0.980   0.15  1.015   0.11  1.011
hd2811_mod_006                       2.81 > 0.57   1.98  0.867   1.14  0.936   0.55  0.984   0.32  1.009   0.25  1.026
hd165459_mod_005                     4.71 > 0.35   3.13 > 0.50   1.76  0.828   0.84  1.029   0.49  0.993   0.37  0.986
hd163466_mod_005                     5.33 > 0.32   3.77 > 0.40   2.19 > 0.60   1.05  0.998   0.61  0.999   0.47  0.985
hd37962_mod_009                      3.52 > 0.47   3.40 > 0.46   2.28 > 0.71   1.13  0.955   0.65  1.007   0.49  0.996
hd106252_mod_007                     5.05 > 0.33   4.63 > 0.33   3.13 > 0.46   1.53  0.990   0.88  1.005   0.67  0.962
hd158485_mod_005                     6.94 > 0.24   4.65 > 0.34   2.67 > 0.58   1.27  0.863   0.74  1.038   0.57  1.014
hd205905_mod_008                     9.43 > 0.19   8.57 > 0.17   5.63 > 0.27   2.77 > 0.48   1.60  1.010   1.22  1.004
hd159222_mod_007                    11.65 > 0.15  10.74 > 0.16   7.19 > 0.22   3.49 > 0.40   2.02  1.006   1.51  0.962
middle                                     1.001         0.989         0.969         0.987         1.006         0.991
```

Eleven of the twelve stars were not used to find out which pixels are right. But the correction that gives bright stars 3 to 8 % of their light back was learned from 38 standard stars, and these are among them. Learned from only half of the stars, it is right within 2.9 % for the other half (68 % of them).

The three values below 0.9 are the ones closest to the limit, where the camera spoils up to two thirds of the images. In the others, only one to four pixels are left. The camera stopped them in the first tenth of the exposure, when the telescope is not perfectly still: one of ten such images shows more than 20 % too little light. The program states a larger error there.

It takes about half an hour, and each spectrum is stored.

## Images and detectors

Two more programs measure the [list of all images](../README.md#the-list-of-all-images):

```bash
uv run python benchmarks/focal_plane.py test --exposures 500 --seed 12
uv run python benchmarks/image_search.py --places 1000 --seed 2026
```

`focal_plane.py` compares the map of the detectors with the sky maps that NASA stores in the images. With `make` it measures the map again and stores it in `src/faintpath/focal_plane.npz`. `image_search.py` compares the list with NASA's image search. If only one of them has an image, the sky map in the image decides who is right.
