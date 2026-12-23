# faintpath

[![Checks](https://github.com/DHBhensdadia/faintpath/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/DHBhensdadia/faintpath/actions/workflows/checks.yml)

Search NASA SPHEREx images for faint, distant and moving objects, and measure how faint the search could really see.

SPHEREx photographs the whole sky again and again in near-infrared light. A distant planet would appear in these images as a very faint point that slowly changes its place. faintpath models everything that stays fixed, removes it, and adds up the remaining light along many possible orbits.

Every search ends with a measured result:

- **a candidate**, together with every test it passed or failed, or
- **a detection limit** for exactly this search. Synthetic planets are added to the same images, the same search runs again, and we count how many it finds. The limit is given as brightness, and as planet size and distance.

## Status

Early development. The search described above is being built and cannot be used yet. The first release will be a science engine for the command line. A web application follows later.

Two things work today. `faintpath images` [loads any place in the sky](#look-at-a-place) from all SPHEREx images, cleaned and ready to use. `faintpath bench` plants synthetic planets into real SPHEREx images and counts how many a search engine finds. [The first scores](benchmarks/README.md) belong to a simple baseline engine. In a quiet field, one visit of the telescope is enough for it to find half of the planets of magnitude 19.5. In a dense part of the Milky Way it is 16.8.

## Install

Needs Python 3.13 or newer.

```bash
pip install git+https://github.com/DHBhensdadia/faintpath
faintpath --version
```

To work on the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Look at a place

Which images show a position (right ascension and declination in degrees), and when were they taken?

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

With `--wavelengths`, two more layers give the exact wavelength and band width of every pixel. `faintpath images --help` shows how to choose dates and detectors.

Three things differ from what you might expect:

- **Pixels with the flag `OUTLIER` are kept.** It marks what is brighter than its surroundings and not a known star, and faint moving objects are exactly that. Without these pixels, 73 % of the light of Eris would be left, 67 % of Makemake and 55 % of Haumea. With our rule it is more than 99 %.
- **The glow of the sky is removed with a smooth curve along the wavelength**, because every row of a detector sees another one. What remains is typically 0.08 of the noise of a pixel, also in the light of helium in the upper atmosphere. Few images have more than 0.3, and the column `UNEVEN` of the table `LIST` gives the value of every image.
- **Exact wavelengths come from the calibration of the detectors.** The table inside the images is made for display and is wrong by up to a third of a band width at some edges.

## Data and credits

SPHEREx images are public and are read directly from the [NASA/IPAC Infrared Science Archive](https://irsa.ipac.caltech.edu/Missions/spherex.html). This repository contains none of them. Work that uses these data should include:

> This publication makes use of data products from the Spectro-Photometer for the History of the Universe, Epoch of Reionization and Ices Explorer (SPHEREx), which is a joint project of the Jet Propulsion Laboratory and the California Institute of Technology, and is funded by the National Aeronautics and Space Administration.

> This research has made use of the NASA/IPAC Infrared Science Archive, which is funded by the National Aeronautics and Space Administration and operated by the California Institute of Technology.

Please also cite the DOI of the data release you used, and faintpath itself ([CITATION.cff](CITATION.cff)). faintpath is an independent project and is not affiliated with NASA or the SPHEREx team.

## License

[Apache License 2.0](LICENSE)
