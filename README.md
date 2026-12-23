# faintpath

Search NASA SPHEREx images for faint, distant and moving objects, and measure how faint the search could really see.

SPHEREx photographs the whole sky again and again in near-infrared light. A distant planet would appear in these images as a very faint point that slowly changes its place. faintpath models everything that stays fixed, removes it, and adds up the remaining light along many possible orbits.

Every search ends with a measured result:

- **a candidate**, together with every test it passed or failed, or
- **a detection limit** for exactly this search. Synthetic planets are added to the same images, the same search runs again, and we count how many it finds. The limit is given as brightness, and as planet size and distance.

## Status

Early development. There is no release yet, and interfaces will change. The first release will be a science engine for the command line. A web application follows later.

## License

[Apache License 2.0](LICENSE)
