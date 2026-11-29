"""
grid.py
========
calculate the top-left coordinate of every patch
"""


def compute_patch_origins(H: int, W: int, patch_size: int, stride: int):
   
    if H < patch_size or W < patch_size:
        raise ValueError(
            f"Image ({H}x{W}) is smaller than patch_size {patch_size} -- "
            f"cannot tile. Handle undersized images upstream (pad or skip)."
        )
    #The function also handles image edges. If the regular stride positions would leave a gap
    #at the bottom or right edge, it adds a final patch anchored
    ys = list(range(0, H - patch_size + 1, stride))
    if not ys or ys[-1] + patch_size < H:
        ys.append(H - patch_size)

    xs = list(range(0, W - patch_size + 1, stride))
    if not xs or xs[-1] + patch_size < W:
        xs.append(W - patch_size)

    return [(y0, x0) for y0 in ys for x0 in xs]
