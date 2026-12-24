import numpy as np
from scipy.sparse import csc_matrix, random_array

from faintpath.bench.sharing import load, shared


def test_a_shared_object_is_the_same():
    matrix = csc_matrix(random_array((50, 30), density=0.2, rng=1))
    thing = {"name": "sky", "matrix": matrix, "numbers": [np.arange(7), np.zeros((0, 3))]}

    with shared(thing) as folder:
        copy = load(folder)

        assert copy["name"] == "sky"
        np.testing.assert_array_equal(copy["numbers"][0], np.arange(7))
        assert copy["numbers"][1].shape == (0, 3)
        np.testing.assert_array_equal((copy["matrix"].T @ np.ones(50)), matrix.T @ np.ones(50))
        chosen = np.array([3, 8])
        np.testing.assert_array_equal(
            copy["matrix"][:, chosen].toarray(), matrix[:, chosen].toarray()
        )
        assert not copy["numbers"][0].flags.writeable
        assert not copy["matrix"].data.flags.owndata
    assert not folder.exists()
    assert copy["numbers"][0].sum() == 21  # the memory stays valid


def test_an_object_without_arrays():
    with shared([1, "two"]) as folder:
        assert load(folder) == [1, "two"]
