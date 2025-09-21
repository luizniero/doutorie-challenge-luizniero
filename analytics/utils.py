import numpy as np

def safe_filename(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s)

def fmt_num(x: float) -> str:
    if not np.isfinite(x):
        return "NaN"
    if abs(x) >= 1e4 or (0 < abs(x) < 1e-3):
        return f"{x:.3e}"
    if float(x).is_integer():
        return f"{int(x)}"
    return f"{x:.3f}".rstrip("0").rstrip(".")

def nice_ticks(vmin: float, vmax: float, k: int = 4):
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return np.array([])
    if vmax == vmin:
        return np.array([vmin])
    return np.linspace(vmin, vmax, num=k + 1)
