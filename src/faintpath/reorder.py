"""Give the images of a visit another order in time, so that no body can be followed.

The visit is cut into four blocks, and the blocks change places. Everything that a search finds then
is false. Inside a block nothing changes: the errors beside a star that stay for days, and the days
of each detector, are the same as in the real visit. If every single image got another time, there
would be too few false signals, by a factor of two.
"""

from itertools import pairwise, permutations

import numpy as np

from faintpath.motion import Viewpoints, moments

BLOCKS = 4
"""Parts of a visit."""
UNEVEN = 0.25
"""How far a cut can be from the even place, as a share of a block. Then every block has a moment."""
ORDERS = [
    order
    for order in permutations(range(BLOCKS))
    if all(after != before + 1 for before, after in pairwise(order))
]
"""New orders of the blocks. No block follows the same one as before."""


def in_other_order(views: Viewpoints, seed: int) -> Viewpoints:
    """Give the images other times, so that no body can be followed through the visit."""
    rng = np.random.default_rng(seed)
    number = moments(views.mjd)
    count = int(number.max()) + 1
    if count < BLOCKS:
        new = np.arange(count)[::-1]
    else:
        even = count / BLOCKS * np.arange(1, BLOCKS)
        uneven = UNEVEN * count / BLOCKS if count >= 2 * BLOCKS else 0
        shift = rng.uniform(-uneven, uneven, BLOCKS - 1)
        blocks = np.split(np.arange(count), np.rint(even + shift).astype(int))
        order = np.concatenate([blocks[k] for k in ORDERS[rng.integers(len(ORDERS))]])
        new = np.argsort(order)
    size = np.bincount(number)
    mjd = np.bincount(number, views.mjd) / size
    place = np.stack([np.bincount(number, axis) / size for axis in views.place.T], axis=-1)
    return Viewpoints(mjd[new[number]], place[new[number]])
