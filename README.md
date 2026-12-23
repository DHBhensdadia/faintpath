# faintpath

[![Checks](https://github.com/DHBhensdadia/faintpath/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/DHBhensdadia/faintpath/actions/workflows/checks.yml)

Search NASA SPHEREx images for faint, distant and moving objects, and measure how faint the search could really see.

SPHEREx photographs the whole sky again and again in near-infrared light. A distant planet would appear in these images as a very faint point that slowly changes its place. faintpath models everything that stays fixed, removes it, and adds up the remaining light along many possible orbits.

Every search ends with a measured result:

- **a candidate**, together with every test it passed or failed, or
- **a detection limit** for exactly this search. Synthetic planets are added to the same images, the same search runs again, and we count how many it finds. The limit is given as brightness, and as planet size and distance.

## Status

Early development. The search described above is being built and cannot be used yet. The first release will be a science engine for the command line. A web application follows later.

What exists is the measuring instrument for it: `faintpath bench` plants synthetic planets into real SPHEREx images and counts how many a search engine finds. [The first scores](benchmarks/README.md) belong to a simple baseline engine. In a quiet field, one visit of the telescope is enough for it to find half of the planets of magnitude 19.5. In a dense part of the Milky Way it is 16.8.

## Install

Needs Python 3.13 or newer. There is nothing to search with yet, but the package installs:

```bash
pip install git+https://github.com/DHBhensdadia/faintpath
faintpath --version
```

To work on the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Data and credits

SPHEREx images are public and are read directly from the [NASA/IPAC Infrared Science Archive](https://irsa.ipac.caltech.edu/Missions/spherex.html). This repository contains none of them. Work that uses these data should include:

> This publication makes use of data products from the Spectro-Photometer for the History of the Universe, Epoch of Reionization and Ices Explorer (SPHEREx), which is a joint project of the Jet Propulsion Laboratory and the California Institute of Technology, and is funded by the National Aeronautics and Space Administration.

> This research has made use of the NASA/IPAC Infrared Science Archive, which is funded by the National Aeronautics and Space Administration and operated by the California Institute of Technology.

Please also cite the DOI of the data release you used, and faintpath itself ([CITATION.cff](CITATION.cff)). faintpath is an independent project and is not affiliated with NASA or the SPHEREx team.

## License

[Apache License 2.0](LICENSE)
