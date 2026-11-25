# %%
import numpy as np
import polars as pl
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import japanize_matplotlib # noqa: F402
import pymc as pm
import arviz as az

# %%
df = pl.read_parquet("../data/count_wakayama_2025_03.parquet")

# %%
df.head(n=7)

# %%
df.describe()
# %%
counts = np.asarray(df["N"].to_numpy())
lam = counts.mean()
print(lam)
# %%
k_max = max(counts.max(), int(stats.poisson.ppf(0.999, lam)))
k = np.arange(0, k_max + 1)
fig, ax = plt.subplots()
ax.hist(
    counts, bins=np.arange(-0.5, k_max + 1.5), density=False, alpha=0.5, label="観測"
)
ax.plot(k, stats.poisson.pmf(k, lam) * len(counts), "o-", label=f"Poisson(λ={lam:.2f})")
ax.set_xlabel("1日の事故数")
ax.set_ylabel("度数")
ax.legend()


# %%
counts.var()
counts.std()
counts
df.with_columns(pl.col("DATE").dt.weekday().alias("WEEKDAY")).sort("N", descending=True).group_by("WEEKDAY").agg(pl.col("N").sum()).sort("WEEKDAY")
