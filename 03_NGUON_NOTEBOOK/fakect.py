import numpy as np

def make_fake_ct(shape=(20, 128, 128), center=(10, 60, 70), radius=6.0, seed=0):
    """Khối CT giả lập (Z, Y, X) đơn vị HU: nền phổi, một nốt hình cầu, một mạch máu.

    Trục Z thưa gấp đôi trục Y, X (1 lát = 2 pixel), nên khoảng cách theo Z được nhân 2.
    Trả về (vol float32, mask uint8 của nốt).
    """
    rng = np.random.default_rng(seed)
    z, y, x = np.indices(shape)
    vol = -850.0 + rng.normal(0.0, 30.0, size=shape)
    dist = np.sqrt(((z - center[0]) * 2.0) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2)
    mask = (dist <= radius).astype(np.uint8)
    vol[mask == 1] = 40.0 + rng.normal(0.0, 15.0, size=int(mask.sum()))
    vessel = ((y - 30) ** 2 + ((z - center[0]) * 2.0) ** 2) <= 9
    vol[vessel] = 60.0 + rng.normal(0.0, 15.0, size=int(vessel.sum()))
    return vol.astype(np.float32), mask
