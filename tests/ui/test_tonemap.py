"""Test the numpy port of three.js's AgX tone mapping and sRGB transfer."""

import numpy as np

from abyss.ui.model import TEST_MODEL_COLOURS_LINEAR
from abyss.ui.tonemap import agx
from abyss.ui.tonemap import lit_to_bgr8
from abyss.ui.tonemap import srgb_decode
from abyss.ui.tonemap import srgb_encode

DISTINCT_BGR = 30
"""Two test colours this far apart, on their largest channel, cannot be confused."""


def test_srgb_round_trips() -> None:
    """Encoding undoes decoding, across the range and both sides of the knee."""
    display = np.linspace(0, 1, 257)
    assert np.allclose(srgb_encode(srgb_decode(display)), display, atol=2e-4)


def test_srgb_known_values() -> None:
    """Linear 0.5 is display 0.735, and the linear segment holds near black."""
    assert np.isclose(srgb_encode(np.array(0.5)), 0.7354, atol=1e-3)
    assert np.isclose(srgb_encode(np.array(0.002)), 0.002 * 12.92)


def test_agx_greys_stay_grey_and_rise() -> None:
    """A grey ramp stays neutral, rises monotonically, and stays in range."""
    greys = np.repeat(np.geomspace(1e-3, 16, 40)[:, None], 3, axis=1)
    mapped = agx(greys)
    assert np.allclose(mapped, mapped[:, :1], atol=2e-3)
    assert (np.diff(mapped[:, 0]) > 0).all()
    assert mapped.min() >= 0
    assert mapped.max() <= 1


def test_agx_rolls_off_a_highlight() -> None:
    """Ten times white is not clipped flat: it still differs from twice white."""
    two, ten = agx(np.array([[2.0, 2, 2], [10.0, 10, 10]]))
    assert ten[0] > two[0]
    assert ten[0] <= 1


def test_test_colours_stay_distinct_through_the_page() -> None:
    """The model test finds each marker by colour, so no two may come out alike."""
    bgr = lit_to_bgr8(TEST_MODEL_COLOURS_LINEAR)
    for i in range(len(bgr)):
        for j in range(i + 1, len(bgr)):
            assert np.abs(bgr[i] - bgr[j]).max() >= DISTINCT_BGR, (bgr[i], bgr[j])
