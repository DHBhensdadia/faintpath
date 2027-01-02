# faintpath

[![Checks](https://github.com/DHBhensdadia/faintpath/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/DHBhensdadia/faintpath/actions/workflows/checks.yml)

Search NASA SPHEREx images for faint, distant and moving objects, and measure how faint the search could really see.

SPHEREx photographs the whole sky again and again in near-infrared light. A distant planet would appear in these images as a very faint point that slowly changes its place. faintpath models everything that stays fixed, removes it, and adds up the remaining light along many possible orbits.

Every search ends with a measured result:

- **a candidate**, together with a measured answer to the question how often chance alone shows the same, or
- **a detection limit** for exactly this search. Synthetic planets are added to the same images, and the same search shows how much light each of them needs to be found. The limit is given as brightness, and as planet size and distance.

## Status

Version 0.2 is a science engine for the command line. It works at any place in the sky, finds distant worlds without any hint, and every search says which planets it would have found. A web application follows later.

Outside of the Milky Way, one visit of the telescope is enough to find half of the planets of magnitude 20.0 to 20.5. In the Milky Way it is 18.2 to 19.9. [These scores](benchmarks/README.md) are measured with synthetic planets in twelve fields.

| Command | What it does |
|---|---|
| `faintpath find` | [Finds any star, planet or position](#find-a-target), and the images that show it |
| `faintpath search` | [Looks for moving bodies](#search-for-moving-bodies), and [measures what it would have found](#what-would-have-been-found) |
| `faintpath evidence` | [Tests a candidate](#is-a-candidate-real) in images that were not used to find it, and says what follows |
| `faintpath results` | [Keeps every result](#earlier-results), says when it is outdated, and does a search again to compare every number |
| `faintpath images` | [Loads any place in the sky](#look-at-a-place) from all SPHEREx images, cleaned and ready to use |
| `faintpath spectrum` | [Measures the spectrum of one object](#measure-a-spectrum) from 0.75 to 5 µm, apart from its neighbours, and how much light molecules take |
| `faintpath detectors` | [Shows a place in all six detectors](#see-a-place-in-all-six-detectors), arranged as in the telescope |
| `faintpath watch` | [Shows a place at every visit](#watch-a-place) of the telescope as a film, and lists what changed |
| `faintpath index` | [Keeps the list of all images](#the-list-of-all-images), and tells when NASA has replaced one |
| `faintpath sky` | [Subtracts everything that does not move](#subtract-everything-that-does-not-move), and shows what remains |
| `faintpath stars` | [Measures the brightness of known stars](#how-exact-is-the-brightness), and compares it with other telescopes |
| `faintpath planet` | [Calculates how bright a planet would look](#how-bright-would-a-planet-look), as a range |
| `faintpath bench` | Tests the search with [synthetic planets](benchmarks/README.md) and with [all known distant bodies](benchmarks/known-worlds.md) that are bright enough |

## Install

Needs Python 3.13 or newer.

```bash
pip install git+https://github.com/DHBhensdadia/faintpath@v0.2.0
faintpath --version
```

To work on the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Find a target

Type a name or a position. `faintpath find` says what it is, where it is in every visit of the telescope, and how many images show it:

```console
$ faintpath find Eris
136199 Eris: minor planet, place and motion from JPL

Visit                                RA       Dec   moves      AU   D1   D2   D3   D4   D5   D6
  1  2025-07-10 to 2025-07-25   27.3768   -0.1175   80.5″   95.54   19   19   18   19   19   19
  2  2025-12-26 to 2026-01-16   26.3279   -0.4353    3.3′   95.40   18   18   19   18   19   18
  3  2026-07-11 to 2026-07-22   27.5036   +0.1477   57.6″   95.49   18   18   20   18   18   20
335 images show it.
Its place is known to 0.037″ (3 σ).

To search visit 1 there (2025-07-10 to 2025-07-25):
  Size  holds every body beyond     time
    4′  122 AU                     2 min
    6′  74 AU                      3 min
    8′  55 AU                      4 min
   10′  45 AU                      6 min
   12′  38 AU                      8 min
   15′  31 AU                     11 min
…
```

All commands take the same names and positions, so `faintpath search Eris --visit 2` searches the place where Eris was in that visit.

- **Names.** 29,067 nearby stars, brown dwarfs, planets of other stars and well-known objects of the deep sky are part of the software, and it knows how 30,677 named asteroids and comets are written. For any other name it asks JPL, NASA's Exoplanet Archive, Wikidata and NED. Short forms like "WISE 0855" work too. If a name has several meanings or a typing error, you get a list to choose from, never a silent guess. In a shell, a name or position with brackets needs quotes: `faintpath find "Mars (planet)"`.
- **Positions.** Degrees or hours, with or without units, in J2000, B1950, galactic or ecliptic coordinates: `1h49m24s -00d09m25s`, `RA(J2000) = 27.35, Dec = -0.157`, `l=151.6 b=-59.5`. The first line of the answer says how the text was understood.
- **Motion.** Stars move with their own motion and parallax, and worlds on their orbits, seen from the spacecraft. The uncertainty grows with time.
- **Old coordinates.** The closest brown dwarfs move several arcseconds in a year, and many lists still have their old places. If a fast star was at your position once, you get a note:

```console
$ faintpath find 133.7881 -7.2442
Position: right ascension 133.7881°, declination -7.2442° (J2000)
Note: WISE 0855-0714 was here in 2014. Today it is 109″ away. To follow it, type its name.
```

The last table helps to choose the size of a search. A body near the Sun crosses a small field in days. The table tells from which distance on every body that starts in the middle stays inside, on any orbit around the Sun, and how long the search takes with everything it loads and measures. The times are learned from earlier runs on your computer.

## Look at a place

Which images show a place, and when were they taken?

```console
$ faintpath images 25.9 -1.9
Visit                         D1    D2    D3    D4    D5    D6
2025-07-10 to 2025-07-24      20    20    19    20    20    19
2025-12-26 to 2026-01-16      20    20    19    20    20    19
2026-07-11 to 2026-08-06      19    20    20    19    20    20
354 images
```

Load a field of 10 arcminutes from the images of detectors 1 to 3, and store it as a FITS file:

```bash
faintpath images 25.9 -1.9 --size 10 --detectors 123 --save field.fits
```

This reads about 4 % of each image and nothing else. The 177 images above take one minute on a line of 70 Mbit/s. The file contains a list of all pieces and, for each of them, three layers with their position in the sky:

| Layer | Content |
|---|---|
| `IMAGE` | Brightness in MJy/sr without the glow of the sky. Pixels that cannot be trusted are empty |
| `NOISE` | Uncertainty of each pixel, in the same unit |
| `FLAGS` | The warnings of NASA for each pixel, unchanged |

Add `--stars` and `--worlds` to mark what is already known in every image:

```console
$ faintpath images 27.3785 -0.1191 --detectors 123 --stars --worlds Eris --save eris.fits
…
32 stars marked, from Gaia DR4.
136199 Eris: in 56 of 211 images, 95.15 to 95.69 AU away.
```

The tables `STAR_PLACES` and `WORLD_PLACES` give the pixel of each star and world in each image, on the day of the image and seen from the spacecraft. A world is a planet, asteroid or comet, by its name, number or designation.

With `--wavelengths`, two more layers give the exact wavelength and band width of every pixel. `faintpath images --help` shows how to choose dates and detectors.

Some things differ from what you might expect:

- **Pixels with the flag `OUTLIER` are kept.** It marks what is brighter than its surroundings and not a known star, and faint moving objects are exactly that. Without these pixels, 73 % of the light of Eris would be left, 67 % of Makemake and 55 % of Haumea. With our rule it is more than 99 %.
- **The glow of the sky is removed with a smooth curve along the wavelength**, because every row of a detector sees another one. What remains is typically 0.08 of the noise of a pixel, also in the light of helium in the upper atmosphere. Few images have more than 0.3, and the column `UNEVEN` of the table `LIST` gives the value of every image.
- **Exact wavelengths come from the calibration of the detectors.** The table inside the images is made for display and is wrong by up to a third of a band width at some edges.

### The list of all images

All commands find their images in a list on your computer. It has 14 MB, is fetched when it is needed, and is renewed every week. So the answer above takes less than two seconds and needs no internet.

```console
$ faintpath index
1,778,547 images of 298,503 exposures
compared with NASA's archive on 2026-12-27 at 04:00 UTC
dr1: 1,179,406 images, 2025-04-24 to 2026-05-14
qr3: 599,141 images, 2026-05-14 to 2026-11-23
```

The list holds only the direction, the turn and the time of each exposure. [One map of the six detectors](benchmarks/focal_plane.py), measured from 500 exposures, tells which pixel of which image shows a place. In 2,987 other images it is typically 0.09 pixels off, and for 99 % of them less than 0.42 pixels at every edge. This is more exact than NASA's image search, which takes the edges of an image for straight lines. In truth they are curved by up to eight pixels. At 1,000 random places both name the same 512,886 images. In 2,843 cases, all within 8.1 pixels of an edge, only one of them has the image, and the sky map in the image itself agrees with our list in 98.7 % of these.

NASA sometimes replaces images by better ones, under the same name. Has that happened since you stored a file?

```bash
faintpath index check field.fits
```

A [program on GitHub](.github/workflows/images.yml) compares the list with NASA's archive every Thursday, and with NASA's search at 100 random places. `faintpath index update --from-nasa` does the same comparison on your computer. If there is no list, NASA's search is used.

### How exact are the positions?

| Compared | With | Difference |
|---|---|---|
| Known worlds beyond 17 AU, among them Eris, Pluto and Sedna | JPL's own view from SPHEREx, May 2025 to December 2026 | at most 0.0004″ |
| Known worlds from 0.4 to 6 AU | the same | at most 0.008″ |
| 20,785 images of stars in six fields, detectors 1 to 3 | Gaia DR4, moved to the date | half of the images are off by less than 0.11″, the worst of 739 by 0.40″ |
| Light of Pluto, Makemake and Haumea | their predicted places | 0.05″, 0.06″ and 0.12″ on average |

A pixel is 6.15″ wide, so nearly all of the difference in real images comes from the positions that NASA measures for each image, and not from the calculation. Images whose positions NASA could not measure well are left out. So are images whose sky map from NASA is wrong at one side, by 1 to 40 pixels. That happens in 0.3 % of the images, and nothing in the file says it. But a detector cannot change its shape, and that gives them away: all of 150 such images were recognised, and none of 1,000 good ones was refused.

### How exact is the brightness?

`faintpath stars` measures every isolated star at a place in all images and compares it with the catalogues of three other telescopes: Gaia (bands z and y), 2MASS (J, H and Ks) and WISE (W1).

```console
$ faintpath stars 240 10 --size 8
Measured brightness compared with the catalogues
                               Gaia     Gaia    2MASS    2MASS    2MASS     WISE
        Gaia number      G        z        y        J        H       Ks       W1
4455120239854884480  11.77   -0.2 %   +1.4 %   -0.3 %   -1.0 %   -0.7 %   -0.6 %
4455026747007022976  12.45   -0.8 %   +0.6 %   -0.1 %   -1.1 %   +0.3 %   -0.6 %
4455133365274963072  13.60        -        -   +1.2 %   -2.2 %   -1.7 %   -0.3 %
4455027228043332864  14.02        -        -   +1.0 %   -0.7 %   +2.7 %   +0.3 %
              typical star   -0.5 %   +1.0 %   +0.5 %   -1.1 %   -0.2 %   -0.4 %
    single stars differ by    0.4 %    0.7 %    0.9 %    0.3 %    1.5 %    0.2 %
           number of stars        2        2        4        4        4        4
```

`--save FILE.csv` stores all values.

This is the same comparison for our six open test fields. None of them was used to set the scale. A minus means that faintpath measures the star fainter than the catalogue.

| Band | Typical star, all fields | Typical star, field by field | Single stars differ by | Stars |
|---|---|---|---|---|
| z (Gaia), 0.90 µm | −0.7 % | −1.4 to 0.0 % | 1.2 % | 258 |
| y (Gaia), 0.96 µm | 0.0 % | −0.7 to +0.5 % | 1.4 % | 258 |
| J (2MASS), 1.24 µm | −0.3 % | −1.0 to +1.4 % | 2.2 % | 250 |
| H (2MASS), 1.65 µm | −0.8 % | −2.3 to +1.8 % | 3.7 % | 249 |
| Ks (2MASS), 2.16 µm | −1.2 % | −2.3 to +0.2 % | 3.2 % | 259 |
| W1 (WISE), 3.37 µm | −1.4 % | −2.4 to −0.9 % | 1.6 % | 125 |

In Python, `faintpath.light.measure` gives the brightness of any place in an image, in µJy, with its uncertainty and its exact wavelength. 10,000 places in one image take 0.3 seconds. What it does differently:

- **The star shapes of NASA are corrected with real stars.** They are slightly too wide in most detectors. This moves stars by up to 0.3″ inside a pixel and makes faint ones 2 to 4 % too bright. With the correction the shift is below 0.04″ in detectors 1 to 4.
- **The place inside a pixel matters.** In detectors 1 to 3 a star in the middle of a pixel looks 2 to 6 % brighter than the same star at a corner. Repeated images of the same stars show it. Each detector has its own correction, and detectors 4 to 6 need only a small one.
- **The noise is calculated from the expected light, not from the measured one.** Otherwise pixels that are bright by chance count less, and all faint light comes out too low.
- **The scale comes from standard stars of the Hubble telescope.** Their spectra also show that the catalogues are up to 3 % away from this scale. The table above takes that into account.
- **The uncertainty was tested.** If it is right, 68 % of repeated measurements differ by less than one uncertainty. At the emptiest places of four fields it is 67 to 69 % in every detector. For bright stars without close neighbours it is 68 to 69 % in detectors 1 to 4, and between 58 and 74 % in single fields. These stars also set the part of the uncertainty that grows with the light. For the eleven standard stars, which did not, it is 65 to 76 %. Beside other stars the true uncertainty is larger, because the light of the neighbours is not removed yet.

[`benchmarks/star_shapes.py`](benchmarks/star_shapes.py) repeats the learning from the public images, with isolated Gaia stars at four other places and eleven standard stars.

## Measure a spectrum

Every image of SPHEREx shows an object at another wavelength. `faintpath spectrum` measures it in all of them and joins the values to one spectrum:

```console
$ faintpath spectrum SIMP J013656.5+093347 --picture simp.svg
SIMP J013656.5+093347: cold dwarf, place and motion from Gaia DR3
311 measurements from 3 visits, 2025-07-12 to 2026-07-24. 102 of 102 channels are measured.

Detector  Wavelengths      Images  Average light in µJy
D1        0.75 to 1.10 µm      54  1,617 ± 17
D2        1.11 to 1.63 µm      53  5,742 ± 34
…
No sure change from image to image. A typical one is below 1.2%.

Light that is missing where a molecule absorbs
  water           1.14 µm   39% ± 1%
  water           1.40 µm   81% ± 1%
  methane         1.70 µm   perhaps 10% ± 2%
  water           1.88 µm   57% ± 2%
  methane         2.29 µm   41% ± 2%
  water           2.70 µm   46% ± 1%
  methane         3.32 µm   58% ± 1%
  carbon dioxide  4.26 µm   11% ± 2%
  carbon monoxide 4.61 µm   43% ± 1%
…
```

![A bright line with dark gaps, and below it a curve with deep valleys at the wavelengths of water, methane, carbon dioxide and carbon monoxide](docs/spectrum.svg)

*A brown dwarf at a distance of 20 light years. Above, thin slices of all images stand side by side, as if a spectrograph had looked at it. The dark gaps are light that water and methane keep back in its atmosphere. The even line below it is an ordinary star.*

This takes one and a half to three minutes with loading, and longer for worlds, because their path is cut into pieces. `--save FILE.fits` stores the 102 channels with their covariance, every single measurement, and the molecules. `--visit` uses one visit only.

- **Neighbours are taken away.** A pixel is 6″ wide, so the light of close stars overlaps. All images of a detector are explained together: the object, every star of Gaia around it, and light that no catalogue lists. The uncertainty contains how well these can be told apart. Close to the centre of the Milky Way, several known stars share each pixel. Only bright objects can be measured there, and the stated errors can be too small. The answer says when.
- **Moving objects are followed.** Planets, asteroids and comets are measured where they are in each image, against images from other days that show what is behind them. Their light is given for their usual distance from the Sun and from us, and the search for ices compares it with sunlight. An ice is only named if its stronger bands do not contradict, and never closer than 4 AU to the Sun, where rock absorbs at the same wavelengths.
- **A change is only called one if two detectors see it.** SPHEREx looks at each place with two detectors at the same moment. What only one of them sees is no change of the object. A rotating asteroid changes while SPHEREx goes from wavelength to wavelength, which can look like a band. So the uncertainties contain how strongly and how fast the object changes.
- **"Cannot be said" is an answer.** A band is only judged where its middle and both sides were measured well enough, and "perhaps" means between 3 and 5 σ.
- **Old positions are understood.** If no star is at a position today, but one was there since the year 2000, that star is measured, and a note says so.

How exact is it?

| Measured | Compared with | Result |
|---|---|---|
| [Eleven stars](benchmarks/README.md#spectra) of 0.9 to 170 mJy, two of them cold dwarfs. None of them was used to set our scale, but two were among the 38 that set the correction for bright stars | Spectra of the Hubble telescope ([CALSPEC](https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/)), up to 2.5 µm | Middle 0.998, 0.998 and 0.996 of the light in detectors 1 to 3. Every star between 0.95 and 1.05, except one that lies on the copy of a bright star in detector 3 (0.92 ± 0.76) |
| The brown dwarf SIMP J0136 | Spectrum of the Webb telescope | 0.95 to 0.99 of its light in the six detectors |
| 103 stars of magnitude 11.5 to 16.5, 27 of them with a neighbour within 12″ | Gaia, 2MASS and WISE | Middle difference between −0.7 and +1.8 % in all six bands. With a neighbour, W1 is 5.6 % below WISE, which can hardly separate such stars |
| A star with a bright neighbour 6″ beside it | 2MASS | Within 3.5 %. All light in the pixels together would be 1.4 to 1.6 times its light |
| 576 artificial brown dwarfs, added to real images beside real stars | Their known light | Typically 1.6 % off at 3 mJy, and 12 % at 0.3 mJy (5 % where there are few stars, 41 % where there are the most). 68 % are within 1.06 and 1.09 stated errors |
| 74 steady stars | No change at all | One is said to change. An added change of 5 % is found in 164 of 168 cases down to magnitude 15.5, and in 92 of 128 cases below |

Of a galaxy, only light that looks like a point is measured. The spectrum has the resolution of SPHEREx, 35 to 130.

### Stars that are too bright, and images that are disturbed

```console
$ faintpath spectrum "Barnard's Star" --picture barnard.svg
Barnard's Star: star, place and motion from Gaia DR3
88 measurements from 4 visits, 2025-08-15 to 2026-09-22. 34 of 102 channels are measured.

Detector  Wavelengths      Images  Average light in µJy
D1        0.75 to 1.10 µm      26  too bright, at least 1,700,000
D2        1.11 to 1.63 µm      55  too bright, at least 1,500,000
D3        1.66 to 2.40 µm      38  too bright, at least 1,500,000
D4        2.44 to 3.77 µm      57  too bright, at least 1,300,000
D5        3.83 to 4.41 µm      33  4,861,073 ± 119,553
D6        4.43 to 4.99 µm      55  3,652,831 ± 70,756
…

What disturbed the images (204 of 292 are left out)
                                            Images  Left out  Light, compared with the other images
  it fills its own pixels                      292       202  –
  pixels that do not work                       10         0  -1.8% ± 4.7%
  electronic copy of a bright star               5         0  –
  afterglow of an earlier star                   3         0  –
  edge of the mirror that splits the light       2         2  –
Nothing of this changes the light clearly.

All points together can be too high or too low by 3%.
In detector 5 by 6%, because many images there cannot be used: it is too bright.
Note: it is so bright that its middle pixels get full and spill into others. In 88 images, only the pixels that stopped in time are used, and each of these values has an error of 6 to 9 %.
Note: in detectors 1, 2, 3 and 4, Barnard's Star fills its middle pixels more than 6 times during one exposure. They spill into all others around, so nothing there is right. It is only known how bright it is at least.
barnard.svg: the light spread out by wavelength, and the exact values
```

![A bright line that is dark in the middle for the first four detectors, with the words: too bright. Below, dotted lines with arrows that point up, and a curve in the last two detectors](docs/too-bright.svg)

*Barnard's Star is too bright for four of the six detectors. There the picture shows only how bright it is at least.*

The camera stops a pixel when it is half full. The light until then is right. But the pixel goes on filling, and after twice that time it spills into its neighbours. They look up to 5 times too bright, and often no mark in the image warns about it. This begins at about 0.2 Jy in detector 4, 0.3 Jy in detectors 1 to 3, and 1 Jy in detectors 5 and 6. That is a star of magnitude 8 to 9 in the infrared.

- **Bright stars are measured with the pixels that stopped in time.** These are the ones that get at least half as much light as the brightest one. They have stopped before anything spilled. This reaches stars that are 6 times too bright. Bright stars also lose 3 to 8 % of their light in the fit, and get it back.
- **Above that, the answer is a refusal with a reason**, and the light that the star has at least. No number is better than a wrong one.
- **Every disturbance has a name and a measured effect.** The table counts the images that were hit by particles, crossed by a satellite, or show the afterglow of an earlier star, a reflection, or the electronic copy of a bright one. It also compares the light in these images with the light in all others. Usually nothing changes, because the disturbed pixels are left out. If something does change, a sentence says so. The names of 524 exposures with strange light come from [NASA's list](https://spherex.caltech.edu/page/anomalyimages).
- **Close to a bright star, the uncertainty is larger.** What such a star leaves beside it is up to 30 times the noise of a faint object. We measured it at empty places around 14 stars, and it is a part of the uncertainty. If the star spills over the place itself, nothing is measured there, and the answer says that the star is the reason.

| Measured | Compared with | Result |
|---|---|---|
| [Twelve standard stars](benchmarks/README.md#bright-stars) of 0.02 to 12 Jy, in six detectors | Their known light (CALSPEC) | 46 of the 49 measured values are between 0.93 and 1.04 of the known light. The other three are the ones closest to the limit, with 0.83 to 0.87. The other 23 are refused, and the star is really brighter than the stated "at least" |
| 37 standard stars, with 40 images in each detector | Their known light | Where less than a tenth of the images is refused, 68 % of the values are closer than 2.4 %. Where it is more, they are closer than 5.7 %, and the program states an error of 6 % |
| Empty places beside six bright stars | No light at all | 68 % are within 0.87 to 1.08 stated errors. Before, a place could be wrong by 31 |
| The electronic copies in three examples that NASA shows | The places where they are | Named in 161 of 168 images, and never at 43 places without a copy |
| 429 comparisons of one visit of a steady star with its other visits | No change of the colour | None is called a change |

## See a place in all six detectors

```console
$ faintpath detectors 2MASS J04151954-0935066 --size 6 --picture place.svg
2MASS J04151954-0935066: cold dwarf, place and motion from UltracoolSheet
412 images from 3 visits
Detector  Wavelengths      Images  Channels  Points down to         2MASS J04151954-0935066
D1        0.75 to 1.10 µm      61  17 of 17  20.1 mag (34 µJy)      187 ± 4 µJy
D2        1.11 to 1.63 µm      82  17 of 17  19.8 mag (44 µJy)      574 ± 4 µJy
D3        1.66 to 2.40 µm      60  17 of 17  19.5 mag (56 µJy)      243 ± 3 µJy
D4        2.44 to 3.77 µm      58  17 of 17  19.2 mag (75 µJy)      261 ± 4 µJy
D5        3.83 to 4.41 µm      84  17 of 17  19.2 mag (78 µJy)      2,489 ± 14 µJy
D6        4.43 to 4.99 µm      62  17 of 17  18.9 mag (100 µJy)     1,707 ± 19 µJy
The light is the average of the images, and its scale can be wrong by 3%. faintpath spectrum measures each wavelength.
```

![Six pictures of the same stars in two rows, with a ruler of wavelengths below each](docs/detectors.svg)

*The same six arcminutes of sky in all six detectors, from 0.75 to 5 µm. The marked brown dwarf has only [about 750 K](https://arxiv.org/abs/astro-ph/0611062) (480 °C). In detector 1 one hardly sees it, in detectors 5 and 6 it outshines nearly everything around it. Ordinary stars do the opposite.*

The pictures stand as in the telescope: two detectors above each other look at the same place at the same moment. The same shade is the same light in all of them, so an object that is brighter in one picture really shines more there. The table says how faint a point can be, and how many of the 17 channels of a detector were seen. A target that moves is shown in one visit. `--save` stores the pictures in MJy/sr with their uncertainties and the coordinates of the sky.

Both commands are new and not in version 0.2.0. Until the next version, install them with `pip install git+https://github.com/DHBhensdadia/faintpath`.

## Watch a place

What did a place look like at every visit of the telescope, and what changed there?

```console
$ faintpath watch "Barnard's Star" --movie barnard.svg
Visit  first and last day        images  D1  D2  D3
    1  2025-08-15 to 2025-09-01          18  23  18
    3  2026-03-11 to 2026-03-23          19  19  18
    5  2026-08-16 to 2026-09-22          19  24  19
Not shown, because a detector has too few images: 2 (2025-09-30 to 2025-10-01), 4 (2026-04-10 to 2026-05-04)
From visit 1 to visit 5:
  No         RA       Dec  what                                                   D1, µJy           D2, µJy           D3, µJy
   1   269.4460   +4.7701  star, G 8.2, moved 10.3″ (the target is here)                 –                 –                 –
Half of the 280 bright stars changed by less than 0.8 %, nine of ten by less than 2.1 %.
…
```

![Barnard's Star moves by 10 arcseconds in a year, and all other stars stand still](docs/barnards-star.svg)

The answer takes three to five minutes, because the whole place is explained first. The film is one file. Open it in any browser: it fades from visit to visit, stops while the mouse is on it, and shows only the first and the last visit, without movement, if moving pictures are turned off on the computer.

`--picture FILE.svg` draws two visits, their difference and all images together for a paper. White places in the difference were not measured in both visits. `--save FILE.fits` stores all pictures in MJy/sr with their uncertainties, and the list of changes. `--compare 1 3` chooses the visits. Planets, asteroids and comets move within a visit, and `--every 2` shows them in pieces of two days. The command is new and not in version 0.2.0. Until the next version, install it with `pip install git+https://github.com/DHBhensdadia/faintpath`.

SPHEREx has large pixels, and every image shows a place in other colours. In a plain average of the images of a visit, the middle of a steady star changes by 8 to 17 % from visit to visit. Whoever compares two such averages sees changes everywhere. So faintpath does not average stars. It knows them from the model of the [sky that does not move](#subtract-everything-that-does-not-move), measures how bright each one was in this visit, and paints all of them with one shape. What the images show beyond that is averaged and added, so nothing new can get lost.

A calm picture must not hide a real change, so this was tested with changes that we put into the images. Three test fields, detectors 1 to 3:

| Tested | Result |
|---|---|
| Steady stars from visit to visit, in their brightest place | half of them change by less than 0.5 to 1.0 %, nine of ten by less than 1.5 to 2.4 % |
| Stars that we made 1.03 to 3 times brighter in one visit | shown with the right light within 0.7 %. If several bright stars change at once in a field with few stars, within 1.9 % |
| Points that nobody has listed | steady ones are shown with the right light within 0.6 %, new and moving ones within 2 % |
| Empty places in the difference of two visits | 68 % within 0.95 to 0.97 σ, 0.2 to 0.4 % beyond 3 σ. Pure chance gives 68 % and 0.3 % |
| The list of changes, for nine pairs of visits | five entries. One is Eris, which nobody had told the program. The other four are probably errors, two of them at the same star |

A change is only listed if a second detector shows it too. Three things to know:

- **The middle of a very bright star is missing in the images.** Such a star is painted with its usual light, from what is left of it. A note says so, and why. Up to 100″ beside it, its halo can cause false changes.
- **More images do not always show fainter things.** From some number of images on, faint stars and galaxies that nobody has listed are brighter than the noise. The last lines of the answer say for each detector where that is.
- **Two visits are not compared if that would be wrong**, for example with fewer than six images, and the answer says why.

## Subtract everything that does not move

A planet we look for is fainter than most stars and galaxies in the same images. `faintpath sky` explains all images of a place with a sky in which nothing moves, and subtracts it from one visit of the telescope:

```console
$ faintpath sky 240 10 --size 8 --picture sky.png --save sky.fits
Visit 3 of 4: 2026-07-13 to 2026-07-26, 77 of 228 images
Detector  images  stars       noise     rest      > 5σ    weaker
       1      69    134    6.43 µJy   0.97 σ    0.00 %     1.7 %
       2      60    134    6.04 µJy   0.96 σ    0.00 %     2.5 %
       3      94    134    4.65 µJy   0.96 σ    0.00 %     2.2 %
noise:  uncertainty of the light of a point in the whole visit
rest:   68 % of all places in single images are below this value. 1.00 σ means pure noise
> 5σ:   places in the whole visit where more than noise remains
weaker: places where a planet must be more than 0.5 mag brighter than in empty sky
A faint planet loses 13 % of its light, because the model explains it as a fixed one. One in ten loses more than 16 % (20 planets tested).
With all detectors together, a planet must be more than 0.5 mag brighter than in empty sky in 1.9 % of the field, and more than 2 mag in 0.1 %.
…
```

![Many stars on the left, almost only noise in the middle, and on the right a black map with bright spots at the places of the brighter stars](docs/fixed-sky.png)

*Detector 1, before and after, with the same scale. The bright star has a G magnitude of 11.8, and a small rest of it remains. The map on the right shows where the search is weaker: black is as good as empty sky, white means that a planet must be 3 mag brighter or more. The white spot at the left edge is the electronic copy of a star half a degree away, which is left out. North is up, and the field is 8 arcminutes wide.*

The calculation usually takes less than a minute after the images are loaded, and 3 GB of memory for this size. Difficult fields need more: one and a half minutes around the galaxy M 87, 8 minutes and 9 GB in the middle of the Orion Nebula, and 20 minutes and 11 GB for a place with 32,000 stars close to the centre of the Milky Way. `--visit` chooses the visit, and the FITS file contains the visit before and after, and the noise, in µJy, and the map of the weaker places in magnitudes.

Close to the poles of the ecliptic SPHEREx takes thousands of images. There the command uses at most 60 images of each detector from the visit and 90 from all others, spread evenly over time.

How it works:

- **All images of a detector are explained together, in their original pixels.** Nothing is moved or stacked before, so every star keeps its exact shape. Every star of Gaia gets one smooth spectrum, because each image shows it at another wavelength.
- **The images tell their own condition.** Some are shifted by a few hundredths of a pixel, smeared, or slightly brighter than others, and in crowded fields the glow of the sky is hard to tell from faint stars. All stars of an image together, and all images together, show it. In the first visits of the mission this makes the largest difference.
- **Faint light that no catalogue lists** is described by a fine raster, with one smooth spectrum for each place. It stands for galaxies and very red stars.
- **Bright stars shine farther than their star shape.** Up to 3 % of the light lies outside, more on one side than on the others. The software knows this halo for every detector.
- **Electronic copies of bright stars are left out.** A bright star leaves faint copies of itself elsewhere in the image, 64 or 128 columns to the side for example. NASA marks them only where they can be seen in a single image. Weaker ones add up over a visit, and because the telescope turns slowly, they creep over the sky like a distant planet: in one field, three of them reached 7 to 9 σ. A bright star also has a short trail in the image, always on the same side, and it is left out too. In a usual field both cost 1 % of the area, and at most 7 % in the 102 visits we measured.
- **A planet cannot hide itself.** How much unknown light the model may assume, and where the noise is higher than expected, is learned from the *other* visits, when the planet was somewhere else.
- **The search knows where it is weak.** Close to a bright star more than noise remains, often the same in all images of a visit. The software learns how much, and says for every place how much brighter a planet must be there.
- **One image alone decides nothing.** At each place it adds at most 4 σ, so cosmic rays do not look like planets.

Some light of a slow planet is still taken for fixed light. The command measures this share with artificial planets, and every brightness of a planet has to be corrected for it.

Around very bright stars and in bright nebulae the search is much weaker. In a field of 8 arcminutes around Polaris a planet must typically be 3.6 mag brighter than in empty sky, and in the middle of the Orion Nebula 3.0 mag. The map is reliable up to a loss of 2 mag. In the six test fields 68 % of the places are then within 0.8 to 1.0 of the stated noise. Closer to bright stars the true noise can be more than twice as high as stated. The command also says when more than 1 % of the places are beyond 5σ.

## Search for moving bodies

`faintpath search` subtracts the fixed sky from one visit of the telescope, and then adds up what remains along all orbits that a body can have. Nothing tells it what to expect. The names come from JPL, after the search:

```console
$ faintpath search 27.35 -0.157 --size 8 --visit 1 --picture eris.png
Visit 1 of 3: 2025-07-10 to 2025-07-25, 63 of 204 images
6,205 orbits from 30 to 500 AU were tried at every place that is at least 50″ away from the border.
    signal  place (J2000)          distance          68 %       motion      light           chance
 1  19.3 σ  01:49:30.6 -00:07:06      93 AU     88 to 100  2.95 ″/day     80 µJy below 1 in 1,000  136199 Eris (2003 UB313)
Could it be chance?
 1  Too strong for chance: below 1 in 1,000 searches.
In this place, chance alone reaches 6.9 σ in 1 of 20 searches. Whoever searches 20 places must expect one false candidate.
…
```

![A bright point on the left, and on the right only a faint smear at the same place](docs/eris.png)

*Eris, 96 AU away, in 63 images from two weeks. Left: all images added along its path. Right: added without any motion. Each picture is 2 arcminutes wide, with north up and east on the left.*

Without `--visit` the command takes the visit with the most images. If nothing is a candidate, it says so, together with the strongest signal and how often chance reaches it.

The four best known dwarf planets, each in a field of 8 to 10 arcminutes, searched from 30 to 500 AU:

| World | Signal | Off by | Distance, 68 % range | True distance |
|---|---|---|---|---|
| Pluto | 28.8 σ | 0.5″ | 35.4 AU (35.0 to 35.9) | 35.0 AU |
| Haumea | 29.4 σ | 0.4″ | 51.6 AU (49.1 to 54.2) | 49.4 AU |
| Makemake | 31.1 σ | 0.2″ | 52.9 AU (51.2 to 54.6) | 52.3 AU |
| Eris | 19.3 σ | 0.2″ | 93 AU (88 to 100) | 95.5 AU |

All four are below 1 in 1,000. In the field of Pluto, which has more than 1,200 stars, the two strongest other signals have 6.9 σ. They are no candidates: in this field, chance does the same in 70 of 100 searches.

How it works:

- **All possible orbits are tried.** During one visit the path of a distant body depends on five numbers: its place, its own motion and its distance. An even grid covers all orbits that are bound to the Sun, so that no body is farther than about 3″ from the nearest one. Around every strong place the software then climbs to the exact path, and nothing of the signal is lost.
- **The distance comes from the motion of the Earth.** A near body swings more than a far one while SPHEREx moves around the Sun. This works well for a visit of several weeks, and badly for one of a few days. The stated range counts every distance by how well its best orbit fits. We tested it with 1,039 synthetic planets between 30 and 500 AU that were just bright enough to be found: the true distance was inside the 68 % range for 79 % of the planets that reflect all colours equally, and for 74 % of those with the colours of known worlds. For real bodies see [the table of known worlds](benchmarks/known-worlds.md).
- **The light is a little too low.** Synthetic planets of magnitude 16 to 20 typically lose 5 to 12 % in a field with few stars and 6 to 30 % in a crowded one, because the model of the fixed sky explains a part of a slow body as fixed.
- **A candidate must move.** If something that stands still explains the light almost as well, it is no candidate. This is also asked for each detector alone, because a very red star that changes can shine in one of them only. A supernova or a star that changes can be bright enough to look like a slow body, so bright candidates are looked at once more. Their light may differ by up to 30 % from image to image, and one place of their path may show something else, because a planet passes many stars. Where something stands still nearby, their orbit also has to explain the light better than a star that may flicker by any amount. Of 2,400 artificial stars that flicker, one passed. A planet can only be told from such a star if it moves: in the same test none of 444 planets was lost that moved by 2″ or more during the visit, but 14 of 276 that moved by 1 to 2″.
- **Difficult places are treated with more care.** Beside stars and galaxies small errors belong together in many images. The search assumes more noise there, so that false signals are equally frequent everywhere.
- **Chance is measured, not assumed.** The visit is cut into four blocks of time, and the blocks change places. No real body can be followed then, so everything that is found is false. Ten such searches (more in small fields) count the weak false signals of this place, and a law from 1,900 searches of 102 other visits says how many strong ones belong to them. Every candidate gets its own number: how many searches show such a signal although nothing moves. Beside the very brightest stars the law is wrong, as around Polaris, where false signals of 9 σ are usual. The software notices this, uses only the searches of the place itself, and says so. We tested the stated chance with 110 such searches at each of four difficult places, among them Polaris and the centre of the Milky Way: a stated 5 % happened in 2.5 to 6.3 % of them. But the searches for [known worlds](benchmarks/known-worlds.md) closer than 20° to the centre of the Milky Way had 4 false candidates in 24 fields, where chance gives about one. So do not trust a single faint candidate there.
- **The border is not searched.** Nothing closer than 50″ to the border of the field is reported, because a part of its path could be outside. A field needs at least 4 arcminutes.
- **A candidate is not yet a planet.** Everything that chance shows in fewer than 1 of 20 searches is called a candidate. Whoever searches 20 empty places must expect one.

The search from 30 AU tries up to 280,000 orbits at every place. With `--distances 80 500` it is much faster. `--save` stores all signals as a table.

Close to the poles of the ecliptic, above about 80° latitude, one visit can have more than 1,000 images. The command then uses 60 of each detector. `--all-images` uses all of them, in groups. In a field of 5 arcminutes at 87.5° latitude with 934 images, the same planets then had 2.5 times the signal, and the level of chance stayed the same (5.6 and 5.8 σ), so the search went about 1.0 mag deeper. The preparation took 6 minutes instead of one.

## What would have been found?

A search without a candidate only means something if we know what it could have seen. So `faintpath search` ends with its own limits. The search above goes on like this:

```console
What this search would have found, measured with 78 synthetic planets:
- half of the planets with V 20.16 ± 0.03, and nine of ten with V 19.95 ± 0.05,
  if they reflect all colours equally
- nine of ten planets with the colours of known worlds, up to these distances
  (from the darkest to the brightest planet):
                  1 Earth mass    5 Earth masses   10 Earth masses   20 Earth masses
neptune                      -     180 to 250 AU     200 to 280 AU     210 to 330 AU
clear                        -     250 to 360 AU     280 to 400 AU     300 to 450 AU
methane-ice      230 to 340 AU     290 to 420 AU     310 to 470 AU    340 to >500 AU
water-ice        180 to 340 AU     230 to 400 AU     250 to 450 AU    280 to >500 AU
rock             140 to 230 AU     180 to 290 AU     190 to 310 AU     210 to 350 AU
Check: the complete search ran again with 27 planets close to their limit. 16 should be
found and 11 missed. 24 of 27 had this result.
```

![Six panels: for five kinds of planet the sizes that are found at each distance, and a map of the field with the faintest planet found on each path](docs/limits.svg)

*The drawing of `--limits limits.svg`. In the dark area, nine of ten planets are found even if they are as dark as the darkest known world of their kind.*

How it works:

- **Real images, real orbits, real colours.** About 100 synthetic planets on random orbits that are bound to the Sun are added to the images of this visit. They have the measured star shapes, and the light that a planet of each kind shows at the exact wavelength of each pixel (see [below](#how-bright-would-a-planet-look)).
- **The whole software has to deal with them.** The fixed sky is explained again with the planets in the images, so the light that a slow planet loses there is lost here as well. Stars, gaps between images and the edge of the field count too.
- **Each planet tells how much light it needs.** Its light is made stronger and weaker until the search just finds it. That says far more than "found" or "missed": 100 planets fix the limit as well as about a thousand that are only counted. The same planets then serve for every size, distance and kind.
- **A short way that is checked every time.** Around each planet, the same search runs in a small square only. Near their limits, 532 of 537 planets had the same result in this small search and in the complete one. In every search of yours, the complete search also runs again with some of the planets, and the last line says how often the short way was right.

How exact are the limits? Measured in the twelve test fields, and with real bodies:

- **They agree with the test bench.** The bench has its own code for planting. This was measured with version 0.1.0, and the scores of the bench are the same since then. In each field we compare about 1,100 planets of the limits with about 1,000 of the bench. Nobody looked at the locked fields while the software was made. Magnitude, limits / bench:

  | Test field | Half are found | Nine of ten are found |
  |---|---|---|
  | few stars, near the ecliptic | 20.25 / 20.26 | 20.00 / 20.03 |
  | few stars, far from it | 20.65 / 20.63 | 20.19 / 20.21 |
  | medium, near | 19.99 / 19.98 | 19.64 / 19.68 |
  | medium, far | 20.48 / 20.47 | 20.22 / 20.25 |
  | many stars, near (Milky Way) | 19.93 / 19.92 | 19.47 / 19.52 |
  | many stars, far (Milky Way) | 19.64 / 19.64 | 19.21 / 19.26 |
  | locked: few stars, near the ecliptic | 20.48 / 20.48 | 20.25 / 20.24 |
  | locked: few stars, far from it | 20.58 / 20.58 | 20.31 / 20.34 |
  | locked: medium, near | 20.39 / 20.41 | 20.14 / 20.17 |
  | locked: medium, far | 20.37 / 20.37 | 20.05 / 20.10 |
  | locked: many stars, near (Milky Way) | 18.35 / 18.33 | 17.84 / 17.88 |
  | locked: many stars, far (Milky Way) | 18.91 / 18.93 | 18.55 / 18.59 |

  For half of the planets, no field differs by more than 0.02 mag. For nine of ten, the limits are 0.03 mag too careful on average, and 0.05 mag at most.
- **The complete search agrees.** In the 217 searches for known worlds, it ran again with 5,205 planets close to their limits. 2,752 should be found, and 2,720 were. For 94 % of the single planets the prediction was right.
- **Real bodies agree.** GitHub searches for all known bodies beyond 30.5 AU that are bright enough, without telling the search about them, and does it again whenever there are new images. How likely each one is found is calculated from its light in other visits and the limits of this one. In 217 visits of 70 bodies, 93.1 ± 4.2 should be found, and 101 were. All 49 with a chance above 90 % were found, and 3 of the 80 with a chance below 10 %. [The table](benchmarks/known-worlds.md) shows every one, also the misses.
- **The uncertainty is as large as stated.** In 120 measurements with other random planets, the limit was inside the stated range in 70 % of the cases for half of the planets, and in 78 % for nine of ten. It only covers the choice of the planets, not errors of the planet model.

**Found does not always mean the right orbit.** A planet with a strong colour is hardly seen in some of the images, and then an orbit that is close to it only in the others can win. Therefore the orbit of every candidate is fitted once more, from every orbit nearby, and each detector tells how bright the body is. Of 419 planets with the colours of known worlds that were just bright enough, 12 (3 %) still had an orbit that was more than 15″ off in the middle of the visit. Without the second fit it was 31 (7 %). So the distance and the motion of a faint candidate stay a first guess. The limits count such planets as found, if most of the light of the candidate comes from the planet.

What the limits do not tell: the own heat of a planet is left out, and a planet unlike all known worlds can be darker or brighter than these ranges. The brightness limits are for planets spread evenly over the logarithm of the distance. `--planets 500` measures with more planets, `--planets 0` leaves the limits out, and `--limits limits.csv` stores them as a table.

## Is a candidate real?

A search picks the strongest of millions of orbits, so the images that have found a candidate cannot prove it. `faintpath evidence` looks for it in images that were not used: in those that another telescope, [ZTF](https://www.ztf.caltech.edu), took in the same nights, and in the other visits of SPHEREx, months earlier or later. This is Sedna, 84 AU away:

```console
$ faintpath search 61.7639 8.8241 --size 8 --visit 1
…
$ faintpath evidence dbe5f2565d7c 1 --all --picture sedna.svg
Signal 1 of result dbe5f2565d7c, 2025-08-18 to 2025-09-15
04:07:06.7 +08:50:13   8.0 σ   54 to 88 AU   35 µJy   chance: below 1 in 1,000 searches
ZTF, another telescope, in the same nights                 found   a body shows   chance shows
  ZTF: 14 images (green 8, red 6)                         13.7 σ         14.9 σ          2.2 σ
  A body shows this 7,600 times more often than chance.
SPHEREx, in other visits                                   found   a body shows   chance shows
  SPHEREx, 2026-08-15 to 2026-09-01                        5.6 σ          8.0 σ          4.6 σ
  SPHEREx, 2026-01-25 to 2026-02-21                        7.9 σ          8.2 σ          4.6 σ
  A body shows this 2,300 times more often than chance.
The images that have found it                              found  a steady body
  detector 1                                               4.8 σ          4.4 σ
  detector 2                                               5.1 σ          4.4 σ
  detector 3                                               4.0 σ          5.0 σ
  first half of the visit                                  6.6 σ          5.6 σ
  second half of the visit                                 4.7 σ          5.6 σ
  without its strongest moment                             7.0 σ          7.7 σ
  They were chosen because they show a signal, so they cannot prove a body.
…
ANSWER: known. This is 90377 Sedna (2003 VB12).
```

![Nine rows. Each begins with a small picture of the light along the path, and shows how much light there is compared with a body and with chance](docs/evidence.svg)

*The drawing of `--picture`. At the yellow line, the images show as much light as a body has. The grey bars are what chance shows. Each small picture is the sum of all images of its row along the path.*

The answer is stored beside the result, and is shown again at once. A known body ends the questions early, unless `--all` is given. A candidate that nobody knows takes one to twenty minutes, and up to an hour in the crowded middle of the Milky Way. If an archive does not answer, it is asked again after 30 seconds and after two minutes. What is still missing then is named in the answer, and asked for again the next time.

How it works:

- **It begins with the same search.** The images of the visit are searched once more, which takes some seconds. So the page starts at the orbit that has the signal. If this version finds another signal than the stored search, the page says so.
- **Every orbit that fits is followed.** A visit of some weeks does not fix an orbit. So up to 60,000 orbits that show nearly the same light are followed to the nights of the other images. In the same nights they agree within some arcseconds. Half a year later they spread over a strip of several arcminutes, and much more for near bodies. The strip is covered with fields, the most probable one first, and everything that does not move is removed there as in a search.
- **The noise is measured, not assumed.** In a crowd the stated noise is up to a third too high, because the model of everything that does not move is careful there. So the same orbits are laid over all places of the images, nearly all of them empty, and the signals are in units of what they show. The search does the same.
- **Very bright bodies are dimmed.** From 8 σ in a usual image, errors of the star shapes and of the places in the images count more than noise. Then all images are used as if they had more noise, until a usual one shows 4 σ. The page says so.
- **Chance gets the same freedom.** The best of all these orbits always shows some light. So the same orbits are laid over 24 other places of the same images, where the candidate cannot be. What they find there is what chance shows.
- **One number for each set of images** says how many times more often a body shows this light than chance does. A body may be fainter or brighter than in the first visit: known worlds differ by 7 to 17 % between two visits, and we allow 20 %. The ratio of their light in visible colours and in those of SPHEREx differs more, and a planet with an atmosphere can be 20 times brighter for ZTF. No set counts more than 10,000 times.
- **Before anybody looks, a body is improbable.** We assume 20 unknown bodies this bright in the whole sky. This is an estimate, and it could be 3 or 100. Together with the measured chance of the search this says how many bodies there are for each false signal.
- **Then there are four answers.** *Known*: a body of JPL or [SkyBoT](https://ssp.imcce.fr/webservices/skybot/) is on the same path at the beginning, in the middle and at the end of the visit. *No body*: the other images show its light at least 100 times less often for a body than for chance. *Unexplained*: a body is at least 99 times more probable than chance. *Undecided*: everything else, together with what can decide it.
- **Ordinary reasons are measured, not guessed.** The images that have found the candidate say what else can have made its light. It is measured again without its strongest moment, without each detector, and without the images in which a bright star, a known asteroid, a satellite or damaged pixels are near the path. A reason is named if its images are clearly brighter than all others (3 σ), or if one moment holds more than half of the light. We put artefacts and asteroids into the pixels of a real visit, on the paths of weak signals: the right reason was named for 10 of 12 artefacts and 10 of 11 asteroids. Most of them hold only a fifth of the light, because no image counts more than 4 σ in a search. The rest is noise.

## Earlier results

Every search is stored. Ask for the same search again, and the result is there in two seconds, also without internet. `faintpath results` lists all of them, and says what has changed since:

```console
$ faintpath results
1021353b5e18  01:49:24.0 -00:09:25  8′  2025-12-26 to 2026-01-20  27.35000 -0.15700
              no candidate, limit V 20.23
              made on 2026-12-28, nothing has changed since
ef0a953bb11c  01:49:30.4 -00:07:03  6′  2025-07-10 to 2025-07-25  136199 Eris
              1 candidate: 136199 Eris (2003 UB313), limit V 20.16
              made on 2026-12-28, nothing has changed since
3e2222399d8d  01:49:30.1 -00:06:58  6′  2025-07-10 to 2025-07-25  136199 Eris
              1 candidate: 136199 Eris (2003 UB313), limit V 20.16
              made on 2026-12-27, made by other software
3 results in /Users/you/.local/share/faintpath/results
```

`faintpath results show CODE` shows one again exactly as it was, and takes the options `--picture`, `--save` and `--limits`.

**Can an old result appear for a new question?** No. A result is stored under its recipe, and it is only used again if every part of the recipe is the same:

- the field, the distances and the number of synthetic planets,
- the images, with a code for the content of each one, and what each one was used for. If NASA exchanges one of them, or adds another, it is another recipe,
- the stars from Gaia, with all their values,
- the software: Python, every library, and a code for all files of faintpath. So a single changed line gives another recipe, also between two versions.

If a part has changed, the search runs again, and you are told what is different. Only the names of known worlds are asked for again after 30 days, because JPL adds new ones every week.

**A result is one ordinary ZIP file** that anybody can open without faintpath: the report as text, all signals and limits as tables, the drawing and the picture, the list of images, and all numbers with every digit as JSON.

**Is it really true?** Send the file to a colleague, or do the search again yourself:

```bash
faintpath results repeat ef0a953bb11c
```

The same images are loaded and searched again, and the candidates and the limits are compared. On the same computer every number is the same in every digit. Another kind of processor rounds the last digits differently, and then the numbers differ a little. We let Linux and a Mac do 17 searches of each other again. The candidates were the same, their signals differed by at most 0.11 σ, and their places by 0.25″. The limits differed by about half of their uncertainty at most in 16 of the searches, and by slightly more than all of it in one ([all numbers](benchmarks/README.md#the-same-result-on-other-computers)).

### Stored files

| What | Where | How long |
|---|---|---|
| Results, about 50 KB each, and the evidence for their candidates | `~/.local/share/faintpath/results` | until you delete them with `faintpath results delete CODE` |
| Pieces of images (about 60 MB for a field of 8′, and 10 MB from ZTF for a candidate) and stars | `~/.cache/faintpath` | the longest unused ones are deleted when they need more than 1 GB, or when the disk has less than 3 GB left |
| Calibration (240 MB), the list of images (14 MB) and the paths of worlds | `~/.cache/faintpath` | they stay |

If the variable `FAINTPATH_DATA` names a folder, everything is there. Because the pieces are kept, another visit or another setting at the same place loads nothing. If the Gaia archive of ESA does not answer, Gaia DR3 from NASA is used, and the command says so.

## How bright would a planet look?

`faintpath planet` calculates the light of a planet that nobody has seen yet, from its mass (or `--radius`) and its distance. Nobody knows what such a planet is made of, so the answer is a range for each of five kinds, from the smallest and darkest planet to the largest and brightest one:

```console
$ faintpath planet --mass 10 --distance 500 --picture planet.svg
A planet of 10 Earth masses, 500 AU from the Sun
                radius      visual   0.75-1.11   1.11-1.64   1.64-2.42   2.42-3.82   3.82-4.42   4.42-5.00
neptune        3.3-5.2   19.0-20.5   20.9-22.5   22.7-25.3   24.1-28.1   24.9-28.2   25.5-28.2   25.6-27.8
clear          3.3-5.2   18.8-19.8   19.5-21.2   21.7-23.3   24.5-26.0   19.0-29.0   19.1-28.9   20.6-29.3
methane-ice    1.7-2.6   19.9-21.6   19.7-21.3   20.0-21.7   20.6-22.7   22.0-23.6   22.9-24.8   23.1-24.4
water-ice      1.7-2.6   20.0-22.5   19.9-22.4   20.2-22.7   20.8-23.3   22.8-25.0   24.2-25.8   24.4-26.7
rock           1.7-2.0   22.5-23.6   21.5-23.6   21.7-23.9   22.0-24.3           -           -           -

For a search, as hard to find as a grey planet of visual magnitude
neptune      22.1-24.0
clear        20.9-22.6
methane-ice  20.2-21.9
water-ice    20.3-22.9
rock         21.8-24.0
…
```

![Five panels, one for each kind of planet, with a band that shows its range of brightness from 0.5 to 5 µm](docs/planet.svg)

The last block matters most for a search. A planet like Neptune is bright for our eyes and almost black in the infrared. At 500 AU it has a visual magnitude of 19.0 to 20.5, but for SPHEREx it is as hard to find as a grey planet of magnitude 22.1 to 24.0.

What is behind it:

- **Real worlds instead of one number.** The reflectivity comes from published spectra of Uranus, Neptune, Pluto, Enceladus, Mercury, Mars, the Moon and Ceres, and from our own measurements in SPHEREx images of Uranus, Neptune, Pluto, Eris, Makemake, Haumea, Triton and four moons of Uranus. The range covers all worlds of a kind and 10 % more. The kind `clear` is only calculated.
- **Size from the mass.** With gas from models of cold planets (3 to 50 Earth masses), without gas from an iron-rich to a pure ice planet (0.1 to 50).
- **Its own heat is an upper limit.** Only a planet with a perfectly clear sky would show it. At 4.7 µm the real Neptune shows 50 times less than this model.

How far you can trust it:

| Test | Result |
|---|---|
| Neptune, Uranus, Pluto and Eris in SPHEREx images that were not used for the table | The average light is inside the range in all 19 cases with at least five images. A few details of the model were changed after a first look at this test |
| Neptune at 0.75 to 1.11 µm | Nearly untested, because it is too bright for the detector |
| Four measured dwarf planets, each compared with the other worlds of its kind | 22 of 24 averages are inside. Pluto is 7 % too dark at 0.75 to 1.11 µm and 50 % too bright at 3.82 to 4.42 µm |
| Quaoar, Gonggong and Sedna, never used for the table | 12 of 13 averages agree with a bare kind, but these worlds are so faint that most of them say little. Sedna is brighter than every range at 2.42 to 3.82 µm (40 ± 15 µJy, at most 5 expected) |
| Visual magnitudes of Neptune, Uranus, Pluto and Eris from JPL | all inside |
| Sizes of Mars, Venus, Earth, Uranus and Neptune from their mass | all inside |

In all averages, inside means within two uncertainties of the average. A planet unlike all worlds that we know can be outside of these ranges.

`--surface` shows only one kind, `--temperature` sets the highest temperature, and `--save FILE.csv` stores the light at every wavelength.

## Data and credits

SPHEREx images are public and are read directly from the [NASA/IPAC Infrared Science Archive](https://irsa.ipac.caltech.edu/Missions/spherex.html). This repository contains none of these images, only small pictures made from them. Work that uses these data should include:

> This publication makes use of data products from the Spectro-Photometer for the History of the Universe, Epoch of Reionization and Ices Explorer (SPHEREx), which is a joint project of the Jet Propulsion Laboratory and the California Institute of Technology, and is funded by the National Aeronautics and Space Administration.

> This research has made use of the NASA/IPAC Infrared Science Archive, which is funded by the National Aeronautics and Space Administration and operated by the California Institute of Technology.

> This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.

The brightness scale rests on the [CALSPEC](https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/) standard stars of the Hubble telescope. `faintpath stars` compares with [2MASS](https://irsa.ipac.caltech.edu/Missions/2mass.html), [WISE](https://irsa.ipac.caltech.edu/Missions/wise.html) and [Gaia DR3](https://www.cosmos.esa.int/web/gaia/data-release-3), with filter curves from the [SVO Filter Profile Service](http://svo2.cab.inta-csic.es/theory/fps/). These pages say how to cite them.

The table of reflectivities ([reflectivity.csv](src/faintpath/reflectivity.csv)) contains data from two collections with the licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), averaged over small steps of wavelength, together with our own measurements: [Payne et al. (2025)](https://doi.org/10.5281/zenodo.17470005) for Uranus, Neptune, Mercury and Mars, and [Madden & Kaltenegger (2018)](https://doi.org/10.5281/zenodo.3930987) for Pluto, Enceladus, the Moon and Ceres. The sunlight is the CALSPEC spectrum of the Sun. Sizes, temperatures and heat follow [Fortney et al. (2016)](https://arxiv.org/abs/1604.07424), [Linder & Mordasini (2016)](https://arxiv.org/abs/1602.07465), [Zeng et al. (2016)](https://arxiv.org/abs/1512.08827) and [Zeng et al. (2019)](https://arxiv.org/abs/1906.04253).

The names of objects ([names.npz](src/faintpath/names.npz)) come from several sources. Cold dwarfs are from the [UltracoolSheet](https://doi.org/10.5281/zenodo.15802304) (Best et al., version 2.1.0, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with their places calculated for the year 2000. The fastest stars are from Gaia DR3, and bright stars that Gaia does not list are from [Hipparcos](https://www.cosmos.esa.int/web/hipparcos) (ESA). Names of stars, galaxies and nebulae are from [Wikidata](https://www.wikidata.org) (public domain), and those of asteroids and comets from JPL. Planets of other stars are from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu), which is operated by the California Institute of Technology under contract with NASA. Some places were corrected with NED. Other names are looked up at Wikidata, in the Exoplanet Archive with its list of candidates of TESS, and in the [NASA/IPAC Extragalactic Database](https://ned.ipac.caltech.edu) (NED), which is funded by NASA and operated by the California Institute of Technology.

`faintpath evidence` uses difference images of the Zwicky Transient Facility. They are based on observations obtained with the Samuel Oschin Telescope 48-inch at the Palomar Observatory. [This page](https://irsa.ipac.caltech.edu/Missions/ztf.html) says how to cite them. Asteroids that pass are looked up with [SkyBoT](https://ssp.imcce.fr/webservices/skybot/) of the IMCCE ([Berthier et al. 2006](https://ui.adsabs.harvard.edu/abs/2006ASPC..351..367B)).

The paths of known worlds come from the [Horizons system](https://ssd.jpl.nasa.gov/horizons/) of the Jet Propulsion Laboratory, and the list of known bodies in a field from its [Small-Body Identification](https://ssd-api.jpl.nasa.gov/doc/sb_ident.html) service.

Please also cite the DOI of the data release you used, and faintpath itself ([CITATION.cff](CITATION.cff)). faintpath is an independent project and is not affiliated with NASA or the SPHEREx team.

## License

[Apache License 2.0](LICENSE)
