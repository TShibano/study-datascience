import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter1 確率分布を理解する

    ## 1.1
    """)
    return


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib_fontja # noqa: F401
    import seaborn as sns
    import pymc as pm
    import arviz as az
    import arviz_plots as azp
    from scipy.special import comb

    return az, azp, np, pd, plt, pm, sns


@app.cell
def _(azp, np, pd, plt):
    # 表示設定用
    np.set_printoptions(precision=3, floatmode="fixed")
    plt.rcParams["font.size"] = 14
    plt.rcParams["figure.figsize"] = (6, 6)
    plt.rcParams["axes.grid"] = True # 方眼表示
    pd.options.display.float_format = "{:.3f}".format
    pd.set_option("display.max_columns", None) # データフレームですべての列を表示
    azp.style.use("arviz-cetrino") # ArviZのテーマを白系にする
    return


@app.cell
def _(az, pm):
    print(f"PyMC: {pm.__version__}")
    print(f"ArviZ: {az.__version__}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.1 ベイズ推論における確率分布の必要性
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.2 確率変数と確率分布
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.3 離散分布と連続分布
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.4 PyMCによる確率モデル定義とサンプリング

    `pm.sample_prior_predictive()`関数は，事前予測分布からサンプルを生成する関数である．
    事前予測分布とは，データ分布のことである．事前分布(prior distribution)からパラメータをサンプリングして，そのパラメータを使って尤度からデータそのものを生成した場合の分布である．(c.f. https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample_prior_predictive.html)

    事前分布: $p(\theta)$

    事前予測分布: $p(y) = \int{p(y|\theta)p(\theta)d\theta}$
    """)
    return


@app.cell
def _(pm):
    model = pm.Model()

    with model:
        x = pm.Binomial("x", p=0.5, n=5)
        prior_samples = pm.sample_prior_predictive(random_seed=42)
    return (prior_samples,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.5 サンプリング結果分析

    - NotebookUIを直接利用
    - NumPy形式データを抽出して分析
    - ArviZによる分析
    """)
    return


@app.cell
def _(prior_samples):
    # 事前予測分のサンプリング結果の表示
    print(f"type: {type(prior_samples)}")
    prior_samples
    return


@app.cell
def _(pd, prior_samples):
    # NumPy形式データを抽出
    x_samples = prior_samples.prior["x"].values
    print(f"type: {type(x_samples)}")
    print(f"shape: {x_samples.shape}")
    print(f"values: {x_samples}\n")

    # 通常のNumPyデータとして頻度分析した例
    value_counts = pd.DataFrame(x_samples.reshape(-1)).value_counts().sort_index()
    print(value_counts)
    return (x_samples,)


@app.cell
def _(az, prior_samples):
    summary = az.summary(prior_samples, group="prior", kind="stats")
    summary
    return


@app.cell
def _(plt, sns, x_samples):
    # https://python.arviz.org/projects/plots/en/stable/tutorials/overview.html
    # 書籍では `az.plot_dist()` を使っていたが，ArviZ1.0では使えなくなったので自前実装する

    fig, ax = plt.subplots()
    sns.histplot(x=x_samples.flatten())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.6 確率分布とPyMCプログラミングの関係
    """)
    return


if __name__ == "__main__":
    app.run()
