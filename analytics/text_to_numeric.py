import re
import numpy as np
import pandas as pd
from typing import Any, Dict

class TextToNumeric:
    _NUM_REGEX = re.compile(
        r"""
        (?P<sign>[-+])?
        (?:
            (?P<br>\d{1,3}(?:[\.\s]\d{3})+,\d+)  # 1.234,56
            |
            (?P<simple_br>\d+,\d+)               # 12,34
            |
            (?P<en>\d+(?:\.\d+)?)                # 1234 ou 12.34
        )
        (?:[eE](?P<exp>[-+]?\d+))?               # expoente opcional
        """, re.VERBOSE,
    )

    def parse_cell(self, text: Any) -> float:
        if pd.isna(text):
            return np.nan
        if isinstance(text, (int, float, np.number)):
            return float(text)
        s = str(text).strip()
        if not s:
            return np.nan

        m = self._NUM_REGEX.search(s)
        if not m:
            return np.nan

        sign = m.group("sign") or ""
        exp = m.group("exp")
        raw = m.group("br") or m.group("simple_br") or m.group("en")

        if m.group("br") or m.group("simple_br"):
            cleaned = raw.replace(".", "").replace(" ", "").replace(",", ".")
        else:
            cleaned = raw.replace(",", "")

        num_str = f"{sign}{cleaned}"
        if exp:
            num_str += f"e{exp}"
        try:
            return float(num_str)
        except ValueError:
            return np.nan

    @staticmethod
    def map_categorical(series: pd.Series, mapping: Dict[str, int]) -> pd.Series:
        lowered = {str(k).strip().lower(): v for k, v in mapping.items()}
        def _convert(v):
            if pd.isna(v):
                return np.nan
            key = str(v).strip().lower()
            return lowered.get(key, np.nan)
        return series.map(_convert)
