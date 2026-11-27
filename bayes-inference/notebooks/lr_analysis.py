"""analysis.py
分析

1. データの確認
2. ベイズ線形回帰      Y ~ X1 + X2 + X3
3. ベイズ線形混合回帰  Y ~ X1 + X2 + X3 + (1 | LOT)
4. モデル比較 (PSIS-LOO)

データは gen_data.py で生成した data.parquet を使う．
真値: beta = (2.0, -3.0, 1.0), sigma_lot = 0.5, sigma = 0.1
"""

# 0. ライブラリの準備とデータの読み込み
# %% ライブラリの読み込み
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import seaborn as sns
import statsmodels.formula.api as smf
import xarray as xr

print(f"PyMC: {pm.__version__}")
print(f"ArviZ: {az.__version__}")

# DIR: Path = Path(__file__).resolve().parent
DIR = Path.cwd()
FIG_DIR: Path = DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

SEED: int = 42
FEATURES: list[str] = ["X1", "X2", "X3"]
TRUE_BETA: dict[str, float] = {"X1": 2.0, "X2": -3.0, "X3": 1.0}
TRUE_SIGMA_LOT: float = 0.8
TRUE_SIGMA: float = 0.3
# az.add_lines に渡す真値(coef 次元を持たせて係数ごとのパネルに線を引く)
TRUE_BETA_DS = xr.Dataset(
    {"beta": xr.DataArray(list(TRUE_BETA.values()), dims="coef", coords={"coef": FEATURES})}
)


def save(fig_or_pc, name: str, title: str) -> None:
    """matplotlib の Figure か ArviZ の PlotCollection に図全体のタイトルを付けて figures/ に保存する．

    日本語フォントを設定していないため，タイトルは英語で付ける．
    """
    # PlotCollection の場合は裏の matplotlib Figure を取り出して同じ処理に揃える
    fig = fig_or_pc.viz["figure"].item() if isinstance(fig_or_pc, az.PlotCollection) else fig_or_pc
    if not isinstance(fig_or_pc, az.PlotCollection):
        fig.tight_layout()
    # 描画済み要素全体の外接枠の真上に置き，パネル見出しとの重なりを避ける
    # (constrained layout は seaborn heatmap のカラーバーで落ちるため使わない)
    top = fig.get_tightbbox(fig.canvas.get_renderer()).y1 / fig.get_figheight()
    fig.suptitle(title, fontsize="x-large", y=top + 0.01, va="bottom")
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    # Jupyter カーネル上(Zed REPL など)ならセル出力に表示してから閉じる．
    # 閉じないと図が溜まり，inline 表示で二重に出るため close は常に行う．
    try:
        from IPython import get_ipython
        from IPython.display import display

        if get_ipython() is not None:
            display(fig)
    except ImportError:
        pass
    plt.close("all")
    print(f"saved: {path}")


def plot_pred_vs_obs(
    pred: np.ndarray,
    model: str,
    name: str,
    pred_interval: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """予測値 vs 実測値の散布図を LOT で色分けして保存する．

    モデル間で見比べられるよう，色の割り当て(LOT のソート順)と軸範囲(実測値の範囲)を揃える．
    pred_interval を渡すと予測値の区間を横のエラーバーで描く(ベイズの信用区間用)．
    """
    y = pdf["Y"].to_numpy()
    lots = pdf["LOT"].to_numpy()
    lot_order = sorted(pdf["LOT"].unique())
    colors = sns.color_palette("tab10" if len(lot_order) <= 10 else "husl", len(lot_order))
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for lot, color in zip(lot_order, colors):
        m = lots == lot
        xerr = None
        if pred_interval is not None:
            lo, hi = pred_interval
            xerr = [pred[m] - lo[m], hi[m] - pred[m]]
        ax.errorbar(pred[m], y[m], xerr=xerr, fmt="o", ms=5, color=color, elinewidth=0.8, label=lot)
    pad = 0.05 * (y.max() - y.min())
    lim = [min(y.min(), pred.min()) - pad, max(y.max(), pred.max()) + pad]
    ax.plot(lim, lim, color="k", ls="--", lw=1, label="y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(f"Predicted Y ({model})")
    ax.set_ylabel("Observed Y")
    ax.set_aspect("equal")
    ax.legend(
        title="LOT",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        ncol=1 if len(lot_order) <= 15 else 2,
        fontsize="small",
    )
    save(fig, name, f"{model}: observed vs predicted Y by LOT (R² = {r2:.3f})")


# %% データの読み込み
df = pl.read_parquet(DIR / "data.parquet")

# %% 1. データの確認
# %% 1-1. 基本情報
print(df.shape)
print(df.schema)
# %%
print(df.head())
print(df.describe())
print(df.null_count())

# %% 1-2. ロットごとの要約
lot_summary = (
    df.group_by("LOT")
    .agg(
        pl.len().alias("n"),
        pl.col("Y").mean().alias("Y_mean"),
        pl.col("Y").std().alias("Y_std"),
    )
    .sort("LOT")
)
print(lot_summary)

# %% 1-3. 散布図行列(相関係数・回帰直線つき)
# 下三角: 散布図 + OLS 回帰直線，対角: ヒストグラム + KDE，上三角: ピアソン相関係数
# (相関行列のヒートマップ・説明変数ごとの散布図をこの1枚にまとめている)
corr = df.select([*FEATURES, "Y"]).corr()
print(corr)

# seaborn 用に pandas へ変換(pyarrow を入れないよう dict 経由)
pdf = pd.DataFrame(df.with_columns(pl.col("LOT", "NO").cast(pl.String)).to_dict(as_series=False))

CORR_CMAP = plt.get_cmap("RdBu_r")


def annotate_corr(x, y, **_) -> None:
    """上三角パネルに相関係数を表示し，背景色で符号と強さを示す(青: 負，赤: 正)．"""
    r = np.corrcoef(x, y)[0, 1]
    ax = plt.gca()
    # 透明な点で軸範囲を確保する(1行目は上三角しかなく，共有 y 軸が 0〜1 のままになるため)
    ax.scatter(x, y, alpha=0)
    ax.set_facecolor(CORR_CMAP((r + 1) / 2))
    ax.text(
        0.5,
        0.5,
        f"r = {r:.2f}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14,
        color="white" if abs(r) > 0.6 else "black",
    )


g = sns.PairGrid(pdf[[*FEATURES, "Y"]], height=2.2)
g.map_lower(
    sns.regplot,
    scatter_kws={"s": 8, "alpha": 0.5},
    line_kws={"color": "C3", "lw": 1.5},
)
g.map_diag(sns.histplot, kde=True)
g.map_upper(annotate_corr)
save(g.figure, "eda_pairplot", "Pair plot (lower: scatter with OLS fit, upper: Pearson r)")

# %% 1-4. ロットごとの Y の分布
fig, ax = plt.subplots(figsize=(12, 4))
sns.boxplot(data=pdf, x="LOT", y="Y", ax=ax, color="lightgray")
sns.stripplot(data=pdf, x="LOT", y="Y", ax=ax, size=3, color="C0")
ax.tick_params(axis="x", rotation=90)
save(fig, "eda_box_by_lot", "Distribution of Y by LOT")

# %% 1-5. OLS 残差のロット間ばらつき
# X の効果を除いた残差がロットで系統的にずれていれば，ロットの変量効果を入れる根拠になる．
ols = smf.ols("Y ~ X1 + X2 + X3", data=pdf).fit()
print(ols.summary())
pdf["resid_ols"] = ols.resid

fig, ax = plt.subplots(figsize=(12, 4))
sns.boxplot(data=pdf, x="LOT", y="resid_ols", ax=ax, color="lightgray")
sns.stripplot(data=pdf, x="LOT", y="resid_ols", ax=ax, size=3, color="C1")
ax.axhline(0, color="k", lw=0.8)
ax.tick_params(axis="x", rotation=90)
save(fig, "eda_resid_by_lot", "OLS residuals (Y ~ X1 + X2 + X3) by LOT")

# 予測値 vs 実測値(LOT で色分け)
# 同じロットの点が y = x の片側にまとまっていれば，ロット効果を説明しきれていない証拠になる．
pdf["fitted_ols"] = ols.fittedvalues
plot_pred_vs_obs(pdf["fitted_ols"].to_numpy(), "OLS", "eda_ols_pred_vs_obs")

# %% 1-6. 線形混合モデル(statsmodels MixedLM, REML)
# ベイズ LMM の比較対象として，頻度論の推定値を求めておく．
mixed = smf.mixedlm("Y ~ X1 + X2 + X3", data=pdf, groups="LOT").fit(reml=True)
print(mixed.summary())

sigma_lot_mixed = float(np.sqrt(mixed.cov_re.iloc[0, 0]))  # Group Var の平方根
sigma_mixed = float(np.sqrt(mixed.scale))
print(f"MixedLM: sigma_lot = {sigma_lot_mixed:.3f}, sigma = {sigma_mixed:.3f}")

# ロットごとの変量効果の予測値(BLUP)
blup_lot = pd.Series({lot: re.iloc[0] for lot, re in mixed.random_effects.items()}).sort_index()
print(blup_lot.round(3).to_string())

# %%
# 予測値 vs 実測値(fittedvalues は固定効果 + BLUP を含む)
pdf["fitted_mixed"] = mixed.fittedvalues
plot_pred_vs_obs(pdf["fitted_mixed"].to_numpy(), "MixedLM", "eda_mixed_pred_vs_obs")

# %% Nakagawa の R²(Nakagawa & Schielzeth, 2013)
# 分散成分の比で「固定効果だけ」「固定効果 + ロット効果」が説明する割合を求める．
#   周辺 R²(marginal)     = var_f / (var_f + var_lot + var_e)
#   条件付き R²(conditional) = (var_f + var_lot) / (var_f + var_lot + var_e)
# var_f は固定効果部分 X·β の分散(R の MuMIn::r.squaredGLMM に合わせて不偏分散)．
fe = mixed.fe_params
var_f = float(np.var(pdf[FEATURES].to_numpy() @ fe[FEATURES].to_numpy(), ddof=1))
var_lot = float(mixed.cov_re.iloc[0, 0])
var_e = float(mixed.scale)
var_total = var_f + var_lot + var_e
r2_nakagawa = pd.Series(
    {
        "var_f (fixed)": var_f,
        "var_lot (random)": var_lot,
        "var_e (residual)": var_e,
        "R2_marginal": var_f / var_total,
        "R2_conditional": (var_f + var_lot) / var_total,
    }
)
print(r2_nakagawa.round(4).to_string())

# %% 2. ベイズ線形回帰
# %% 2-1. モデル定義
# 確率モデル:
#   Y_i ~ Normal(mu_i, sigma)
#   mu_i = alpha + beta_1 * X1_i + beta_2 * X2_i + beta_3 * X3_i
#   alpha ~ Normal(0, 5),  beta_k ~ Normal(0, 5),  sigma ~ HalfNormal(2)
# ロットの情報を含まないため，ロット間の差はすべて誤差 sigma に吸収される(→ sigma が過大になる)．

# 説明変数の行列 (n×3) と目的変数のベクトル
X_np = df.select(FEATURES).to_numpy()
y_np = df["Y"].to_numpy()

# ロット名 → 整数番号 (0, 1, 2, ...) の対応．2章では使わず，3章の LMM で
# u_lot[lot_codes] として各観測に自分のロットの効果を割り当てるために用意している．
lot_str = df["LOT"].cast(pl.String)
lot_labels = lot_str.unique().sort().to_list()
lot_codes = lot_str.replace_strict(lot_labels, list(range(len(lot_labels)))).to_numpy()

# 次元に名前を付ける．ArviZ の要約・図で beta[X1] のようなラベルが付き，結果が読みやすくなる．
coords = {
    "obs": np.arange(len(df)),  # 観測番号
    "coef": FEATURES,  # 係数名
    "lot": lot_labels,  # ロット名(3章で使用)
}

with pm.Model(coords=coords) as lm:
    # データをモデルに登録する．pm.set_data で新しい X に差し替えれば予測にも使える．
    X = pm.Data("X", X_np, dims=("obs", "coef"))

    # 事前分布(弱情報事前分布)
    # X は標準正規，Y の標準偏差は数程度なので，係数 ±10 程度まで十分に許容する幅にしている．
    # 推定はほぼデータで決まるため，結果は OLS とほぼ一致する．妥当性は 2-2 の事前予測チェックで確認する．
    alpha = pm.Normal("alpha", mu=0.0, sigma=5.0)  # 切片
    beta = pm.Normal("beta", mu=0.0, sigma=5.0, dims="coef")  # 3 係数をまとめて定義
    sigma = pm.HalfNormal("sigma", sigma=2.0)  # 誤差 SD(正の値に限定)

    # 線形予測子: 行列積で全観測の平均を一度に計算する
    mu = alpha + X @ beta

    # 尤度: observed を渡すと観測データの分布になり，事前分布と合わせて事後分布が求まる
    pm.Normal("Y", mu=mu, sigma=sigma, observed=y_np, dims="obs")

# モデル構造を数式に近い形で表示し，定義が意図どおりか確認する
print(lm.str_repr())

# %% 2-2. 事前予測チェック
with lm:
    idata_lm = pm.sample_prior_predictive(random_seed=SEED)

pc = az.plot_ppc_dist(idata_lm, group="prior_predictive")
save(pc, "lm_prior_predictive", "LM: prior predictive check")

# %% 2-3. サンプリング
with lm:
    idata_lm.update(
        pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            random_seed=SEED,
        )
    )
    pm.compute_log_likelihood(idata_lm, progressbar=False)  # LOO 用
    pm.sample_posterior_predictive(idata_lm, random_seed=SEED, extend_inferencedata=True)

# %% 2-4. 要約と収束診断
var_lm = ["alpha", "beta", "sigma"]
print(az.summary(idata_lm, var_names=var_lm))

pc = az.plot_trace_dist(idata_lm, var_names=var_lm, compact=False)
save(pc, "lm_trace", "LM: trace plot")

pc = az.plot_rank(idata_lm, var_names=var_lm)
save(pc, "lm_rank", "LM: rank plot")

# %% 2-5. 係数の事後分布(真値を破線で表示)
pc = az.plot_dist(idata_lm, var_names=["beta"])
az.add_lines(pc, values=TRUE_BETA_DS)
save(pc, "lm_dist_beta", "LM: posterior of beta (dashed: true value)")

pc = az.plot_pair(idata_lm, var_names=["alpha", "beta"])
save(pc, "lm_pair", "LM: pair plot of alpha and beta")

# %% 2-6. 事後予測チェック
pc = az.plot_ppc_dist(idata_lm)
save(pc, "lm_ppc", "LM: posterior predictive check")

pc = az.plot_ppc_pit(idata_lm)
save(pc, "lm_ppc_pit", "LM: posterior predictive PIT-ECDF")

# %% 3. ベイズ線形混合回帰(LOT を変量切片とする)
# %% 3-1. モデル定義
# u_lot は和ゼロ制約付き(ZeroSumNormal)にする．
# 通常の Normal(0, sigma_lot) だと alpha と u_lot の平均が識別しにくく，alpha の ESS が落ちる．
# 和ゼロ制約により alpha = 全体平均，u_lot = ロット平均からのずれ と解釈が明確になる．
# 各ロット 10 点 & 観測誤差が小さく u_lot がデータで強く決まるため，非中心化ではなく中心化のほうが効率が良い．
with pm.Model(coords=coords) as lmm:
    X = pm.Data("X", X_np, dims=("obs", "coef"))
    lot_idx = pm.Data("lot_idx", lot_codes, dims="obs")

    alpha = pm.Normal("alpha", mu=0.0, sigma=5.0)
    beta = pm.Normal("beta", mu=0.0, sigma=5.0, dims="coef")

    sigma_lot = pm.HalfNormal("sigma_lot", sigma=1.0)
    u_lot = pm.ZeroSumNormal("u_lot", sigma=sigma_lot, dims="lot")

    sigma = pm.HalfNormal("sigma", sigma=2.0)

    mu = alpha + X @ beta + u_lot[lot_idx]
    pm.Normal("Y", mu=mu, sigma=sigma, observed=y_np, dims="obs")

print(lmm.str_repr())

# %% 3-2. 事前予測チェック
with lmm:
    idata_lmm = pm.sample_prior_predictive(random_seed=SEED)

pc = az.plot_ppc_dist(idata_lmm, group="prior_predictive")
save(pc, "lmm_prior_predictive", "LMM: prior predictive check")

# %% 3-3. サンプリング
with lmm:
    idata_lmm.update(
        pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            random_seed=SEED,
        )
    )
    pm.compute_log_likelihood(idata_lmm, progressbar=False)  # LOO 用
    pm.sample_posterior_predictive(idata_lmm, random_seed=SEED, extend_inferencedata=True)

# %% 3-4. 要約と収束診断
var_lmm = ["alpha", "beta", "sigma_lot", "sigma"]
print(az.summary(idata_lmm, var_names=var_lmm))

pc = az.plot_trace_dist(idata_lmm, var_names=var_lmm, compact=False)
save(pc, "lmm_trace", "LMM: trace plot")

pc = az.plot_rank(idata_lmm, var_names=var_lmm)
save(pc, "lmm_rank", "LMM: rank plot")

pc = az.plot_energy(idata_lmm)
save(pc, "lmm_energy", "LMM: energy plot")

# %% 3-5. 係数と分散成分の事後分布(真値を破線で表示)
pc = az.plot_dist(idata_lmm, var_names=["beta"])
az.add_lines(pc, values=TRUE_BETA_DS)
save(pc, "lmm_dist_beta", "LMM: posterior of beta (dashed: true value)")

pc = az.plot_dist(idata_lmm, var_names=["sigma_lot", "sigma"])
az.add_lines(pc, values={"sigma_lot": TRUE_SIGMA_LOT, "sigma": TRUE_SIGMA})
save(pc, "lmm_dist_sigma", "LMM: posterior of variance components (dashed: true value)")

# %% 3-6. ロット効果(変量効果)の事後分布
pc = az.plot_forest(idata_lmm, var_names=["u_lot"], combined=True)
save(pc, "lmm_forest_u_lot", "LMM: random intercept of each LOT (u_lot)")

# %% 3-7. 事後予測チェック
pc = az.plot_ppc_dist(idata_lmm)
save(pc, "lmm_ppc", "LMM: posterior predictive check")

pc = az.plot_ppc_pit(idata_lmm)
save(pc, "lmm_ppc_pit", "LMM: posterior predictive PIT-ECDF")

# %% 3-8. 予測値 vs 実測値(線形予測子 mu の事後平均と 89% 区間)
post = idata_lmm.posterior
X_da = xr.DataArray(X_np, dims=("obs", "coef"), coords={"coef": FEATURES})
lot_da = xr.DataArray(lot_codes, dims="obs")
mu_post = post["alpha"] + (post["beta"] * X_da).sum("coef") + post["u_lot"].isel(lot=lot_da)
mu_mean = mu_post.mean(("chain", "draw")).values
mu_lo, mu_hi = (mu_post.quantile(q, dim=("chain", "draw")).values for q in (0.055, 0.945))
plot_pred_vs_obs(mu_mean, "Bayes LMM", "lmm_pred_vs_obs", pred_interval=(mu_lo, mu_hi))

# %% 4. モデル比較
# %% 4-1. 係数推定の比較
# LM はロット間差を誤差 sigma に押し込むため，sigma が過大になり beta の不確実性も大きくなる．
params = [("beta", c, TRUE_BETA[c]) for c in FEATURES] + [("sigma", None, TRUE_SIGMA)]
fig, axes = plt.subplots(1, len(params), figsize=(4 * len(params), 3.2))
for ax, (var, coef, true) in zip(axes, params):
    for name, idata in {"LM": idata_lm, "LMM": idata_lmm}.items():
        da = idata.posterior[var]
        if coef is not None:
            da = da.sel(coef=coef)
        sns.kdeplot(da.values.ravel(), ax=ax, label=name, fill=True, alpha=0.3)
    ax.axvline(true, color="k", ls="--", lw=1, label="true")
    ax.set_title(var if coef is None else f"{var}[{coef}]")
    ax.set_ylabel("")
axes[0].legend()
save(fig, "compare_posterior", "LM vs LMM: posterior of beta and sigma")

# %% 4-2. PSIS-LOO による予測性能の比較
print(az.loo(idata_lm))
print(az.loo(idata_lmm))

cmp = az.compare({"LM": idata_lm, "LMM": idata_lmm})
print(cmp.to_string())

pc = az.plot_compare(cmp)
save(pc, "compare_loo", "LM vs LMM: PSIS-LOO model comparison")

# %% 4-3. 頻度論(statsmodels)との推定値の比較
# ベイズは事後平均．無情報に近い事前分布なので，OLS / REML とほぼ一致するはず．
post_lm = idata_lm.posterior
post_lmm = idata_lmm.posterior
params = ["Intercept", *FEATURES, "sigma_lot", "sigma"]


def bayes_means(post, has_lot: bool) -> list[float]:
    """事後平均を params の順に並べる(LM には sigma_lot が無いので NaN)．"""
    return [
        float(post["alpha"].mean()),
        *post["beta"].mean(("chain", "draw")).sel(coef=FEATURES).values,
        float(post["sigma_lot"].mean()) if has_lot else np.nan,
        float(post["sigma"].mean()),
    ]


estimates = pd.DataFrame(
    {
        "true": [0.0, *TRUE_BETA.values(), TRUE_SIGMA_LOT, TRUE_SIGMA],
        "OLS": [*ols.params[["Intercept", *FEATURES]], np.nan, np.sqrt(ols.scale)],
        "Bayes LM": bayes_means(post_lm, has_lot=False),
        "MixedLM (REML)": [*mixed.fe_params[["Intercept", *FEATURES]], sigma_lot_mixed, sigma_mixed],
        "Bayes LMM": bayes_means(post_lmm, has_lot=True),
    },
    index=params,
)
print(estimates.round(3).to_string())

# %% 4-4. ロット効果: MixedLM の BLUP vs ベイズ LMM の事後分布
# ベイズ側は和ゼロ制約なので，BLUP も平均を引いて中心化してから比べる．
u_post = post_lmm["u_lot"]
u_mean = u_post.mean(("chain", "draw")).to_series()
u_lo, u_hi = (u_post.quantile(q, dim=("chain", "draw")).to_series() for q in (0.055, 0.945))
blup_c = (blup_lot - blup_lot.mean()).reindex(u_mean.index)

fig, ax = plt.subplots(figsize=(5, 5))
ax.errorbar(
    blup_c, u_mean, yerr=[u_mean - u_lo, u_hi - u_mean], fmt="o", ms=4, capsize=2, label="Bayes LMM (89% ETI)"
)
lim = np.array([min(blup_c.min(), u_lo.min()), max(blup_c.max(), u_hi.max())]) * 1.1
ax.plot(lim, lim, color="k", ls="--", lw=1, label="y = x")
ax.set_xlabel("MixedLM BLUP (centered)")
ax.set_ylabel("Bayes LMM u_lot (posterior mean)")
ax.set_aspect("equal")
ax.legend()
save(fig, "compare_u_lot", "Random intercepts: MixedLM BLUP vs Bayes LMM")

# %%
