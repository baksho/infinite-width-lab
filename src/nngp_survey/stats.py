import numpy as np


def summarize(values):
    """Mean and sample standard deviation (ddof=1) over seeds, plus the raw values."""
    v = np.asarray(values, float)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=int(len(v)), values=v.tolist())


def fmt(s, digits=3):
    return f"{s['mean']:.{digits}g} ± {s['std']:.{digits}g}"
