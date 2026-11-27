import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ポアソン分布のパラメータ推定を行う

    - PyMCを用いたベイズ推論で，ポアソン分布のパラメータ推定を行う．
    - データセットには，警察庁が公開している交通事故統計情報のオープンデータを用いる
        - 出典：[URL](https://www.npa.go.jp/publications/statistics/koutsuu/opendata/index_opendata.html)
    """)


@app.cell
def _():
    from datetime import date
    import polars as pl
    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib.pyplot as plt
    import seaborn as sns
    import japanize_matplotlib  # noqa: F402
    import pymc as pm
    import arviz as az

    return az, np, pl, plt, pm, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. データの読み込みと前処理

    - 1日の交通事故発生件数のデータセットを作成する
    - 今回は，和歌山県(都道府県コード"65")の2025年3月のデータを用いる
    """)


@app.cell
def _(pl):
    # 読み込みの設定
    # 警察庁のオープンデータを用いる
    URL = "https://www.npa.go.jp/publications/statistics/koutsuu/opendata/2025/honhyo_2025.csv"
    schema = pl.Schema(
        {
            "都道府県コード": pl.String,
            "発生日時　　年": pl.UInt32,
            "発生日時　　月": pl.UInt32,
            "発生日時　　日": pl.UInt32,
        }
    )
    TODOFUKEN_CODE = "65"  # 和歌山県
    YEAR = 2025
    MONTH = 3
    return MONTH, TODOFUKEN_CODE, URL, YEAR, schema


@app.cell
def _(MONTH, TODOFUKEN_CODE, URL, YEAR, pl, schema):
    # CSVデータを読み込む
    # ta: traffic accident
    ta_df = (
        pl.read_csv(
            URL,
            schema_overrides=schema,
            encoding="cp932",
            columns=list(schema.keys()),
        )
        .filter(
            pl.col("都道府県コード") == TODOFUKEN_CODE,
            pl.col("発生日時　　年") == YEAR,
            pl.col("発生日時　　月") == MONTH,
        )
        .with_columns(
            pl.date(
                pl.col("発生日時　　年"),
                pl.col("発生日時　　月"),
                pl.col("発生日時　　日"),
            ).alias("DATE")
        )
    )
    ta_df.head()
    return (ta_df,)


@app.cell
def _(MONTH, YEAR, pl, ta_df):
    # 1日の事故件数事故データにする．
    # 事故件数が 0 の日は行が存在しないため，別のデータフレームで日にちを作り，左結合する
    start_date = pl.date(YEAR, MONTH, 1)
    daily_count_df = (
        pl.DataFrame(
            {
                "DATE": pl.date_range(
                    start_date, start_date.dt.month_end(), eager=True
                )
            }
        )
        .join(
            # 事故データを1日カウントデータにする
            ta_df.group_by("DATE").len().rename({"len": "N"}),
            on="DATE",
            how="left",
        )
        .with_columns(pl.col("N").fill_null(0))
        .sort("DATE")
    )
    daily_count_df
    return (daily_count_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. データの確認

    平均 $3.32$ ，分散 $6.02$ となり，過分散ではある.


    そのままポアソン分布に当てはめてもうまく求められないと思われるが，練習のためまずはポアソン分布を当てはめる．
    """)


@app.cell(hide_code=True)
def _(daily_count_df, np, plt, stats):
    counts = np.asarray(daily_count_df["N"].to_numpy())
    count_mean = counts.mean()
    count_var = counts.var()
    print(f"日平均発生件数: {count_mean:.2f}件")
    print(f"日平均発生件数の分散: {count_var:.2f}")
    # ヒストグラムとポアソン分布を描画
    k_max = max(counts.max(), int(stats.poisson.ppf(0.999, count_mean)))
    k = np.arange(0, k_max + 1)
    fig, ax = plt.subplots()
    ax.hist(
        counts,
        bins=np.arange(-0.5, k_max + 1.5),
        density=False,
        alpha=0.5,
        label="観測",
    )
    # ヒストグラムの縦軸に合わせるため，ポアソン分布の確率密度にデータ数を乗算している
    ax.plot(
        k,
        stats.poisson.pmf(k, count_mean) * len(counts),
        "o-",
        label=f"Poisson(λ={count_mean:.2f})",
    )
    ax.set_xlabel("1日の事故件数")
    ax.set_ylabel("度数")
    ax.legend()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. ベイズ推論によるパラメータ推定を行う

    ベイズ推論の手順．
    1. モデル(事前分布，尤度)の定義
    2. 事前予測チェック
    3. MCMCによるサンプリング
    4. 事後予測チェック
    5. 考察
    """)


@app.cell
def _(daily_count_df, pm):
    # 変数の事前準備
    y = daily_count_df["N"].to_numpy()

    # 1. モデルの定義
    model = pm.Model()
    with model:
        # 事前分布: 平均2/0.5 = 4件/日
        # beta は， 0.5 日分の自信しかないため，31日に比べると十分弱いといえる
        lam = pm.Gamma("lam", alpha=2, beta=0.5)
        # 尤度
        y_obs = pm.Poisson("y_obs", mu=lam, observed=y)
    return model, y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3-2. 事前予測チェック
    """)


@app.cell
def _(model, np, plt, pm, y):
    # 事前分布の確認
    with model:
        # 事前分布から λ をサンプリングし， その λ から新しいデータ y (31日分のデータ) を生成する
        prior = pm.sample_prior_predictive(draws=1000, random_seed=0)

    # サンプリングした λ を取り出す
    lam_prior = prior.prior["lam"].values.ravel()
    # 新しいデータ y を取り出す
    y_prior = prior.prior_predictive["y_obs"]
    print(
        "λ の事前分布(5%, 50%, 95%): ",
        np.quantile(lam_prior, [0.05, 0.5, 0.95]).round(2),
    )
    print(
        "y の事前予測(5%, 50%, 95%): ",
        np.quantile(y_prior.values.ravel(), [0.05, 0.5, 0.95]).round(2),
    )
    print(f"1日に15件以上の確率[%]: {100 * float((y_prior >= 15).mean()):.2f}")
    # 事前分布から生成された λ を使って，
    # ポアソン分布に従うサンプルを31個生成しヒストグラムを描く
    # これによって，モデルと分布と観測データが合致していそうかをみる
    rng = np.random.default_rng(1)
    draws = rng.choice(y_prior.sizes["draw"], size=8, replace=False)
    # 全パネルで横軸をそろえる
    k_max1 = int(max(y_prior.isel(chain=0, draw=draws).max(), y.max()))
    bins = np.arange(-0.5, k_max1 + 1.5)
    # 図を描く
    fig1, axes1 = plt.subplots(2, 3, figsize=(10, 6), sharex=True)
    axes1 = axes1.ravel()
    axes1[0].hist(y, bins=bins, color="C1")
    axes1[0].set_title("観測データ")
    for ax1, d in zip(axes1[1:], draws):
        lam_d = float(prior.prior["lam"].isel(chain=0, draw=d))
        ax1.hist(y_prior.isel(chain=0, draw=d).values, bins=bins, alpha=0.7)
        ax1.set_title(f"draw {d}（λ={lam_d:.2f}）")
    fig1.tight_layout()
    plt.show()
    return (prior,)


@app.cell
def _(az, model, pm):
    # %% MCMCによるサンプリング
    with model:
        idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=0)

    # %% 収束性診断
    # 簡単に診断する
    az.diagnose(idata)
    # 数値の指標
    az.summary(idata, var_names=["lam"])
    # %% 図での確認
    az.plot_trace_dist(idata, var_names=["lam"])


    return (idata,)


@app.cell
def _(az, idata, model, pm, prior):
    # 事後予測チェック
    # 事前分布と事後分布を確認する
    # prior グループを idata に追加する
    idata["prior"] = prior["prior"]
    idata["prior_predictive"] = prior["prior_predictive"]
    az.plot_prior_posterior(idata, var_names=["lam"])
    # 事後予測チェック
    with model:
        pm.sample_posterior_predictive(
            idata, extend_inferencedata=True, random_seed=0
        )
    az.plot_ppc_rootogram(idata)# %% 事後分布を確認する


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
