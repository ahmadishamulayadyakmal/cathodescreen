"""Stage 2: which features drive voltage, from exact tree SHAP values on held-out frameworks.

Usage: python -m cathodescreen.explain
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .evaluate import REPORTS, load_usable, make_model
from .features import voltage_features
from .splits import grouped_folds


def main() -> int:
    df = load_usable()
    x = voltage_features(df, "physics")
    y = df.average_voltage.to_numpy()
    train, test = next(grouped_folds(df.framework_group, 5, seed=0))
    model = make_model("lgbm", threads=8).fit(x.iloc[train], y[train])
    shap = model.predict(x.iloc[test], pred_contrib=True)[:, :-1]
    held = x.iloc[test]
    table = pd.DataFrame({
        "feature": x.columns, "mean_abs_shap_V": np.abs(shap).mean(axis=0),
        # Sign of the monotonic trend between a feature's value and its push on the voltage.
        "direction": [pd.Series(held[c].to_numpy()).corr(pd.Series(shap[:, i]), "spearman")
                      if held[c].nunique() > 1 else np.nan for i, c in enumerate(x.columns)],
    }).sort_values("mean_abs_shap_V", ascending=False)
    table.to_csv(REPORTS / "voltage_shap.csv", index=False)
    print(table.head(18).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
