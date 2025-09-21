import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Iterable, Tuple, List
from ..utils import fmt_num, nice_ticks, safe_filename

class PairParallelPlotter:
    @staticmethod
    def plot_pair(df_num: pd.DataFrame, feature: str, target: str,
                  sample: Optional[int] = None, alpha: float = 0.15, linewidth: float = 1.0,
                  figsize: Tuple[int, int] = (6, 5), tick_count: int = 4,
                  outdir: Optional[str] = None, filename: Optional[str] = None, show: bool = False) -> Optional[str]:
        assert feature in df_num.columns, f"feature '{feature}' não existe no DF."
        assert target in df_num.columns, f"target '{target}' não existe no DF."

        X = df_num[[feature, target]].copy().apply(pd.to_numeric, errors="coerce").dropna(how="any")
        if sample is not None and len(X) > sample:
            X = X.sample(sample, random_state=42)

        fmin, fmax = X[feature].min(), X[feature].max()
        ymin, ymax = X[target].min(),  X[target].max()

        fden = (fmax - fmin) if (fmax != fmin) else np.nan
        yden = (ymax - ymin) if (ymax != ymin) else np.nan
        fy = (X[feature] - fmin) / fden if np.isfinite(fden) else pd.Series(0.5, index=X.index)
        yy = (X[target]  - ymin) / yden if np.isfinite(yden) else pd.Series(0.5, index=X.index)

        fig, ax = plt.subplots(figsize=figsize)
        x0, x1 = 0, 1

        for xi, cmin, cmax, label in [(x0, fmin, fmax, feature), (x1, ymin, ymax, target)]:
            ax.vlines(x=xi, ymin=0, ymax=1)
            ticks = nice_ticks(float(cmin), float(cmax), k=tick_count)
            if cmax != cmin:
                yticks = (ticks - cmin) / (cmax - cmin)
            else:
                yticks = np.array([0.5]); ticks = np.array([cmin])
            for yv, tv in zip(yticks, ticks):
                ax.hlines(y=yv, xmin=xi-0.03, xmax=xi+0.03, alpha=0.6, linewidth=1.0)
                ax.text(xi+0.06, yv, fmt_num(float(tv)), va="center", ha="left", fontsize=8)
            ax.text(xi, -0.08, f"min: {fmt_num(float(cmin))}", ha="center", va="top", rotation=90)
            ax.text(xi,  1.08, f"max: {fmt_num(float(cmax))}", ha="center", va="bottom", rotation=90)

        for v0, v1 in zip(fy.values, yy.values):
            ax.plot([x0, x1], [v0, v1], alpha=alpha, linewidth=linewidth)

        ax.set_xticks([x0, x1], [feature, target], rotation=0)
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(-0.1, 1.1)
        ax.set_ylabel("escala visual por eixo (min→0, max→1)")
        ax.set_title(f"Coordenadas paralelas 2×2 — {feature} | {target}")
        ax.yaxis.grid(True, alpha=0.25)
        plt.tight_layout()

        saved_path = None
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            if filename is None:
                filename = f"{safe_filename(feature)}__PAR__{safe_filename(target)}.png"
            saved_path = os.path.join(outdir, filename)
            plt.savefig(saved_path, dpi=170, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)
        return saved_path

    @staticmethod
    def plot_all_pairs(df_num: pd.DataFrame, target: str, exclude: Optional[Iterable[str]] = None,
                       sample: Optional[int] = None, alpha: float = 0.15, linewidth: float = 1.0,
                       figsize: Tuple[int, int] = (6, 5), tick_count: int = 4,
                       outdir: str = "parcoords_pairs_raw", show_each: bool = False) -> List[str]:
        if target not in df_num.columns:
            raise KeyError(f"Coluna alvo '{target}' não existe no DataFrame.")
        if exclude is None:
            exclude = []
        skip = set(exclude) | {target}
        df_num = df_num.apply(pd.to_numeric, errors="coerce")
        cols = [c for c in df_num.columns if c not in skip]
        if not cols:
            raise ValueError("Não há colunas para plotar (todas excluídas).")

        print(f"[pairs] Gerando {len(cols)} gráficos 2×2 (feature | {target}) em '{outdir}' ...")
        os.makedirs(outdir, exist_ok=True)

        paths, falhas = [], []
        for i, col in enumerate(cols, start=1):
            try:
                print(f"[{i}/{len(cols)}] {col} | {target} ...", end="", flush=True)
                p = PairParallelPlotter.plot_pair(
                    df_num=df_num, feature=col, target=target, sample=sample,
                    alpha=alpha, linewidth=linewidth, figsize=figsize, tick_count=tick_count,
                    outdir=outdir, filename=None, show=show_each
                )
                if p:
                    paths.append(p)
                print(" ok")
            except Exception as e:
                falhas.append((col, str(e))); print(f" ERRO: {e}")

        if falhas:
            print("\n[AVISO] Algumas colunas falharam:")
            for nome, msg in falhas:
                print(f" - {nome}: {msg}")
        print(f"\n[pairs] Concluído: {len(paths)} gráficos salvos em '{outdir}'.")
        return paths
