import numpy as np


def mov_avg(x, w):
    """Moyenne mobile simple; si la série est plus courte que la fenêtre, retourne la moyenne globale."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return
    if len(x) < w:
        yield float(np.mean(x))
        return
    for m in range(len(x) - (w - 1)):
        yield float(np.mean(x[m : m + w]))