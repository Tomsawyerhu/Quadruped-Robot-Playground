"""Pixel evidence for inspection fires whose render has no instance IDs."""


MATCHED_FLAME_MEASURE = "matched_flame_rgb_control_v1"


def count_visible_flame(on_rgb, off_rgb):
    """Count flame-colored pixels attributable to the visible effect."""
    import numpy as np

    shape = (256, 384, 3)
    if any(rgb.shape != shape or rgb.dtype != np.uint8 for rgb in (on_rgb, off_rgb)):
        raise ValueError("Flame visibility requires paired 384×256 RGB frames.")
    red, green, blue = on_rgb.astype(np.int16).transpose(2, 0, 1)
    warm = (red >= 155) & (red - green >= 15) & (red - blue >= 48)
    changed = red - off_rgb[:, :, 0].astype(np.int16) >= 23
    return int(np.count_nonzero(warm & changed))
