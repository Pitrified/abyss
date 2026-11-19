"""What three.js does to a lit colour on its way to the canvas, in numpy.

The page draws with sRGB output and AgX tone mapping (``ui/phone_web/js/scene.js``),
so a material's linear colour reaches the canvas as ``srgb_encode(agx(colour))``.
A browser test predicts the pixel it reads back with this module, so a change in
the page's colour pipeline shows as a wrong colour rather than passing unseen.

Each function is a line-for-line port of the GLSL in three.js 0.186.1
(``tonemapping_pars_fragment`` and ``colorspace_pars_fragment`` in
``build/three.module.js``), constants included. GLSL's ``mat3(a, b, c)`` takes
columns, so each matrix here is written as its three column vectors and
transposed.
"""

import numpy as np

LINEAR_SRGB_TO_LINEAR_REC2020 = np.array(
    [
        [0.6274, 0.0691, 0.0164],
        [0.3293, 0.9195, 0.0880],
        [0.0433, 0.0113, 0.8956],
    ]
).T
LINEAR_REC2020_TO_LINEAR_SRGB = np.array(
    [
        [1.6605, -0.1246, -0.0182],
        [-0.5876, 1.1329, -0.1006],
        [-0.0728, -0.0083, 1.1187],
    ]
).T
AGX_INSET = np.array(
    [
        [0.856627153315983, 0.137318972929847, 0.11189821299995],
        [0.0951212405381588, 0.761241990602591, 0.0767994186031903],
        [0.0482516061458583, 0.101439036467562, 0.811302368396859],
    ]
).T
AGX_OUTSET = np.array(
    [
        [1.1271005818144368, -0.1413297634984383, -0.14132976349843826],
        [-0.11060664309660323, 1.157823702216272, -0.11060664309660294],
        [-0.016493938717834573, -0.016493938717834257, 1.2519364065950405],
    ]
).T
SRGB_LINEAR_KNEE = 0.0031308
"""Below this linear value the sRGB curve is a straight line."""
SRGB_DISPLAY_KNEE = 0.04045
"""Below this display value the sRGB curve is a straight line."""

AGX_MIN_EV = -12.47393
AGX_MAX_EV = 4.026069


def agx_contrast(x: np.ndarray) -> np.ndarray:
    """Return three's ``agxDefaultContrastApprox``, a sixth-order polynomial."""
    x2 = x * x
    x4 = x2 * x2
    return (
        15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232
    )


def agx(linear: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Tone map linear sRGB colours the way three's ``AgXToneMapping`` does.

    Args:
        linear: ``(..., 3)`` scene-linear sRGB colours.
        exposure: three's ``toneMappingExposure``.

    Returns:
        Linear sRGB colours in 0 to 1, still to be sRGB encoded.
    """
    colour = np.asarray(linear, dtype=float) * exposure
    colour = colour @ LINEAR_SRGB_TO_LINEAR_REC2020.T
    colour = colour @ AGX_INSET.T
    colour = np.log2(np.maximum(colour, 1e-10))
    colour = np.clip((colour - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV), 0.0, 1.0)
    colour = agx_contrast(colour)
    colour = colour @ AGX_OUTSET.T
    colour = np.maximum(colour, 0.0) ** 2.2
    colour = colour @ LINEAR_REC2020_TO_LINEAR_SRGB.T
    return np.clip(colour, 0.0, 1.0)


def srgb_encode(linear: np.ndarray) -> np.ndarray:
    """Return three's ``sRGBTransferOETF``: linear 0 to 1 to display values."""
    value = np.asarray(linear, dtype=float)
    curved = np.power(np.maximum(value, 0.0), 0.41666) * 1.055 - 0.055
    return np.where(value <= SRGB_LINEAR_KNEE, value * 12.92, curved)


def srgb_decode(display: np.ndarray) -> np.ndarray:
    """Return three's ``sRGBTransferEOTF``: display values 0 to 1 to linear."""
    value = np.asarray(display, dtype=float)
    curved = np.power(value * 0.9478672986 + 0.0521327014, 2.4)
    return np.where(value <= SRGB_DISPLAY_KNEE, value * 0.0773993808, curved)


def lit_to_bgr8(linear_rgb: np.ndarray) -> np.ndarray:
    """Predict the canvas pixel for a lit colour: AgX, sRGB, 8 bits, BGR.

    Args:
        linear_rgb: ``(..., 3)`` scene-linear RGB, as a glTF ``baseColorFactor``.

    Returns:
        ``(..., 3)`` BGR, 0 to 255, as OpenCV reads the canvas back.
    """
    display = srgb_encode(agx(linear_rgb))
    return np.round(display * 255)[..., ::-1]
