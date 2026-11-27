"""
シミュレーションデータ生成
"""

# %%
from pathlib import Path
import numpy as np
import polars as pl

DIR: Path = Path(__file__).resolve().parent
print(DIR)


# %%
def gen_mixed_data(
) -> None:
    """
    X1, X2, X3, LOT, NO (ロット内番号 P1~P{n_per_lot}), Y を列に持つデータフレームを返す．
    Y = 2.0 * X1 - 3.0 * X2 + 1.0 * X3 + e_lot + e
        X1, X2, X3 ~ Normal(0, 1)
        e_lot      ~ Normal(0, sigma_lot)  (ロットごとに1つ)
        e          ~ Normal(0, sigma)      (観測ごと)
    """
    save_path: Path = DIR / "data.parquet"
    print(save_path)
    seed: int = 42
    n_lots: int = 10
    n_per_lot: int = 5
    sigma_lot: float = 0.8
    sigma: float = 0.3
    BETA = np.array([2.0, -3.0, 1.0])
    rng = np.random.default_rng(seed)
    n = n_lots * n_per_lot

    x = rng.normal(0.0, 1.0, size=(n, 3))
    lot = np.repeat(np.arange(n_lots), n_per_lot)
    e_lot = rng.normal(0.0, sigma_lot, size=n_lots)
    e = rng.normal(0.0, sigma, size=n)
    y = x @ BETA + e_lot[lot] + e

    df = pl.DataFrame(
        {
            "X1": x[:, 0],
            "X2": x[:, 1],
            "X3": x[:, 2],
            "LOT": [f"lot_{i:02d}" for i in lot],
            "NO": [f"P{j + 1:02d}" for j in np.tile(np.arange(n_per_lot), n_lots)],
            "Y": y,
        }
    ).with_columns(pl.col("LOT").cast(pl.Categorical), pl.col("NO").cast(pl.Categorical))
    print(df.head())
    print(df.group_by("LOT").agg(pl.col("Y").mean()).sort("LOT"))
    df.write_parquet(save_path)

if __name__=="__main__":
    gen_mixed_data()
