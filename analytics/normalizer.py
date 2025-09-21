import numpy as np
import pandas as pd
from typing import Dict
from .text_to_numeric import TextToNumeric

class Normalizer:
    def __init__(self, text2num: TextToNumeric, categorical_maps: Dict[str, Dict[str, int]]):
        self.t2n = text2num
        self.categorical_maps = categorical_maps

    def transform(self, df: pd.DataFrame, fator_percentual_dividir_por_100: bool = False, verbose: bool = False) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)

        for col in df.columns:
            s = df[col]

            if pd.api.types.is_numeric_dtype(s):
                out[col] = s
                if verbose: print(f"✅ '{col}': já numérica ({s.dtype})")
                continue

            if col == "Estado do sistema de combustível":
                s_str = s.astype(str)
                fechada = s_str.str.contains(r"^\s*malha\s+fechada", case=False, regex=True, na=False)
                aberta  = s_str.str.contains(r"^\s*malha\s+aberta",  case=False, regex=True, na=False)
                out[col] = np.select([fechada, aberta], [-0.5, 0.5], default=np.nan).astype("float64")
                if verbose: print(f"🔧 '{col}': mapeada por regex (fechada→-0.5, aberta→0.5).")
                continue

            if col in self.categorical_maps:
                mapped = self.t2n.map_categorical(s, self.categorical_maps[col])
                out[col] = mapped
                if verbose:
                    na_cnt = mapped.isna().sum()
                    print(f"🔤 '{col}': mapeada por CATEGORICAL_MAPS" + (f" (não mapeados→NaN: {na_cnt})" if na_cnt else ""))
                continue

            numeric_extracted = s.map(self.t2n.parse_cell)

            if fator_percentual_dividir_por_100:
                has_percent = s.astype(str).str.contains("%", regex=False, na=False)
                numeric_extracted = np.where(has_percent, numeric_extracted / 100.0, numeric_extracted)
                numeric_extracted = pd.to_numeric(numeric_extracted, errors="coerce")

            still_nan_mask = numeric_extracted.isna() & s.notna() & (s.astype(str).str.strip() != "")
            if still_nan_mask.any():
                problematic = s.where(still_nan_mask)
                cats = pd.Categorical(problematic)
                codes = pd.Series(cats.codes, index=s.index, dtype="float64")
                combined = numeric_extracted.copy()
                combined[still_nan_mask] = codes[still_nan_mask]
                out[col] = combined
                if verbose:
                    print(f"🧪 '{col}': números extraídos; rótulos codificados ({problematic.dropna().nunique()}).")
            else:
                out[col] = numeric_extracted
                if verbose: print(f"🔎 '{col}': números extraídos de texto.")

            try:
                col_values = out[col].dropna().values
                if len(col_values) and np.all(np.mod(col_values, 1) == 0):
                    out[col] = out[col].astype("Int64")
                    if verbose: print(f"ℹ️ '{col}': convertido para inteiro (Int64).")
                else:
                    out[col] = out[col].astype("float64")
            except Exception:
                out[col] = pd.to_numeric(out[col], errors="coerce")

        return out
