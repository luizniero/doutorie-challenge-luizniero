import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Iterable, Tuple
from ..utils import fmt_num, nice_ticks


class ParallelPlotter:

    @staticmethod
    def plot_raw(df_num: pd.DataFrame, sample: Optional[int] = None, alpha: float = 0.08, linewidth: float = 1.0,
                 figsize: Tuple[int, int] = (14, 6), tick_count: int = 4, outdir: Optional[str] = None,
                 filename: str = "parallel_coords_raw.png", show: bool = True, exclude: Optional[Iterable[str]] = None) -> Optional[str]:
        if exclude is None:
            exclude = []
        cols = [c for c in df_num.columns if c not in set(exclude)]
        if not cols:
            raise ValueError("Sem colunas para plotar.")

        X = df_num[cols].copy().apply(pd.to_numeric, errors="coerce").dropna(how="any")
        if sample is not None and len(X) > sample:
            X = X.sample(sample, random_state=42)

        mins, maxs = X.min(), X.max()
        denom = (maxs - mins)
        Y = (X - mins) / denom.replace(0, np.nan)
        const_cols = denom == 0
        if const_cols.any():
            Y.loc[:, const_cols.index[const_cols]] = 0.5

        xs = np.arange(len(cols))
        fig, ax = plt.subplots(figsize=figsize)

        for i, c in enumerate(cols):
            ax.vlines(i, ymin=0, ymax=1)
            ticks = nice_ticks(mins[c], maxs[c], k=tick_count)
            if maxs[c] != mins[c]:
                yticks = (ticks - mins[c]) / (maxs[c] - mins[c])
            else:
                yticks = np.array([0.5]); ticks = np.array([mins[c]])
            for yv, tv in zip(yticks, ticks):
                ax.hlines(y=yv, xmin=i-0.04, xmax=i+0.04, alpha=0.5, linewidth=1.0)
                ax.text(i+0.06, yv, fmt_num(float(tv)), va="center", ha="left", fontsize=8)
            ax.text(i, -0.07, f"min: {fmt_num(float(mins[c]))}", ha="center", va="top", rotation=90)
            ax.text(i,  1.07, f"max: {fmt_num(float(maxs[c]))}", ha="center", va="bottom", rotation=90)

        for _, row in Y.iterrows():
            ax.plot(xs, row.values, alpha=alpha, linewidth=linewidth)

        ax.set_xticks(xs, cols, rotation=45, ha="right")
        ax.set_xlim(-0.5, len(cols)-0.5)
        ax.set_ylim(-0.1, 1.1)
        ax.set_ylabel("escala visual (min→0 • max→1 por eixo)")
        ax.set_title("Coordenadas paralelas (valores originais)")
        ax.yaxis.grid(True, alpha=0.25)
        plt.tight_layout()

        saved_path = None
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            saved_path = os.path.join(outdir, filename)
            plt.savefig(saved_path, dpi=160, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)
        return saved_path
