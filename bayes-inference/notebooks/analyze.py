# %%
import numpy as np
import polars as pl
import pandas as pd
from pymc.model.transform.conditioning import observe
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import japanize_matplotlib # noqa: F402
import pymc as pm
import arviz as az

# %%
daily = pl.read_parquet("../data/count_wakayama_2025_03.parquet")

# %%
daily.head(n=7)

# %%
daily.describe()
# %%
counts = np.asarray(daily["N"].to_numpy())
lam_hat = counts.mean()
print(lam_hat)
# %%
k_max = max(counts.max(), int(stats.poisson.ppf(0.999, lam_hat)))
k = np.arange(0, k_max + 1)
fig, ax = plt.subplots()
ax.hist(
    counts, bins=np.arange(-0.5, k_max + 1.5), density=False, alpha=0.5, label="観測"
)
ax.plot(k, stats.poisson.pmf(k, lam_hat) * len(counts), "o-", label=f"Poisson(λ={lam_hat:.2f})")
ax.set_xlabel("1日の事故数")
ax.set_ylabel("度数")
ax.legend()


# %%
counts.var()
counts.std()
counts
daily.with_columns(pl.col("DATE").dt.weekday().alias("WEEKDAY")).group_by("WEEKDAY").agg(pl.col("N").mean()).sort("WEEKDAY")
# %% ポアソン分布
# 変数の事前準備
y = daily["N"].to_numpy()

# %% Model
model = pm.Model()
with model:
    # 事前分布: 平均2/0.5 = 4件/日
    # beta は， 0.5 日分の自信しかないため，31日に比べると十分弱いといえる
    lam = pm.Gamma("lam", alpha=2, beta=0.5)
    # 尤度
    y_obs = pm.Poisson("y_obs", mu=lam, observed=y)

# %% 事前分布の確認
with model:
    # 事前分布から λ をサンプリングし， その λ から新しいデータ y (31日分のデータ) を生成する
    prior = pm.sample_prior_predictive(draws=1000, random_seed=0)

# サンプリングした λ を取り出す
lam_prior = prior.prior["lam"].values.ravel()
# 新しいデータ y を取り出す
y_prior = prior.prior_predictive["y_obs"]
print("λ の事前分布(5%, 50%, 95%): ",
    np.quantile(lam_prior, [0.05, 0.5, 0.95]).round(2))
print("y の事前予測(5%, 50%, 95%): ",
    np.quantile(y_prior.values.ravel(), [0.05, 0.5, 0.95]).round(2))
print("1日に15件以上の確率[%]: ", 100 * float((y_prior >= 15).mean()))
# %%
y_prior.shape
# %% 事前分布から生成された λ を使って，
# ポアソン分布に従うサンプルを31個生成しヒストグラムを描く
# これによって，モデルと分布と観測データが合致していそうかをみる
rng = np.random.default_rng(1)
draws = rng.choice(y_prior.sizes["draw"], size=8, replace=False)
# 全パネルで横軸をそろえる
k_max = int(max(y_prior.isel(chain=0, draw=draws).max(), y.max()))
bins = np.arange(-0.5, k_max + 1.5)
# 図を描く
fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharex=True)
axes = axes.ravel()
axes[0].hist(y, bins=bins, color="C1")
axes[0].set_title("観測データ")
for ax, d in zip(axes[1:], draws):
    lam_d = float(prior.prior["lam"].isel(chain=0, draw=d))
    ax.hist(y_prior.isel(chain=0, draw=d).values, bins=bins, alpha=0.7)
    ax.set_title(f"draw {d}（λ={lam_d:.2f}）")
fig.tight_layout()
# %% MCMCによるサンプリング
with model:
    idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=0)

# %% 収束性診断と事後分布の確認
# 簡単に診断する
az.diagnose(idata)
# 数値の指標
az.summary(idata, var_names=["lam"])
# %% 図での確認
az.plot_trace_dist(idata, var_names=["lam"])

# %% 事後分布を確認する
# 事前分布と事後分布を確認する
# prior グループを idata に追加する
idata["prior"] = prior["prior"]
idata["prior_predictive"] = prior["prior_predictive"]
az.plot_prior_posterior(idata, var_names=["lam"])
# 事後予測チェック
with model:
    pm.sample_posterior_predictive(
        idata,
        extend_inferencedata=True,
        random_seed=0
    )
az.plot_ppc_rootogram(idata)
