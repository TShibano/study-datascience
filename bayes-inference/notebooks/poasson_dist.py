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
    import polars as pl
    import numpy as np
    from scipy import stats
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa: F402
    import pymc as pm
    import arviz as az

    return az, np, pl, plt, pm, stats


@app.cell
def _(az, pm):
    print(pm.__version__)
    print(az.__version__)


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
def _(MONTH, YEAR, mo, pl, ta_df):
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
    mo.output.append(daily_count_df.head(n=3))
    mo.output.append(daily_count_df.describe())
    return (daily_count_df,)


@app.cell(hide_code=True)
def _(count_mean, count_var, mo):
    mo.md(rf"""
    ## 2. データの確認

    平均 {count_mean:.2f} ，分散 {count_var:.2f} となり，過分散ではある.


    そのままポアソン分布に当てはめてもうまく求められないと思われるが，練習のためまずはポアソン分布を当てはめる．
    """)


@app.cell
def _(daily_count_df, np, plt, stats):
    counts = np.asarray(daily_count_df["N"].to_numpy())
    count_mean = counts.mean()
    count_var = counts.var()
    print(f"日平均発生件数: {count_mean:.2f}件")
    print(f"日平均発生件数の分散: {count_var:.2f}")
    # ヒストグラムとポアソン分布を描画
    _k_max = max(counts.max(), int(stats.poisson.ppf(0.999, count_mean)))
    _k = np.arange(0, _k_max + 1)
    _fig, _ax = plt.subplots()
    _ax.hist(
        counts,
        bins=np.arange(-0.5, _k_max + 1.5),
        density=False,
        alpha=0.5,
        label="観測",
    )
    # ヒストグラムの縦軸に合わせるため，ポアソン分布の確率密度にデータ数を乗算している
    _ax.plot(
        _k,
        stats.poisson.pmf(_k, count_mean) * len(counts),
        "o-",
        label=f"Poisson(λ={count_mean:.2f})",
    )
    _ax.set_xlabel("1日の事故件数")
    _ax.set_ylabel("度数")
    _ax.legend()
    return count_mean, count_var


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. ベイズ推論によるパラメータ推定

    ベイズ推論の手順．
    1. モデル(事前分布，尤度)の定義
    2. 事前予測チェック
    3. モデル推定
    4. 事後予測チェック
    5. 考察
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3-1. モデルの定義

    交通事故の発生件数は，発生頻度が小さく，独立に発生しているとして，ポアソン分布 $\mathrm{Poisson}(\lambda)$ に従っていると仮定する．
    パラメータ $\lambda$ は正の実数である必要があり，共役事前分布に当たるとして，ガンマ分布 $\mathrm{Gamma}(\alpha, \beta)$ を設定する．
    事前分布は1日4件とするが，自信がないため $\beta = 0.5$ としておく．
    """)


@app.cell
def _(daily_count_df, pm):
    # 変数の事前準備
    y = daily_count_df["N"].to_numpy()

    # 3-1. モデルの定義
    model = pm.Model()
    alpha = 2
    beta = 0.5
    with model:
        # 事前分布: 平均2/0.5 = 4件/日
        # beta は， 0.5 日分の自信しかないため，31日に比べると十分弱いといえる
        lam = pm.Gamma("lam", alpha=alpha, beta=beta)
        # 尤度
        y_obs = pm.Poisson("y_obs", mu=lam, observed=y)
    return alpha, beta, model, y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3-2. 事前予測チェック

    事前分布からランダムにパラメータ $\lambda$ をサンプリングし，その $\lambda$ と尤度を利用して，1ヶ月分の交通事故件数データを生成する．
    データを1000回生成し，その結果を確認する．

    ありえないような事故件数(1日に数十件)が出ていないため，事前分布と尤度は問題ないと言える．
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
    print(f"1日に12件以上の確率[%]: {100 * float((y_prior >= 12).mean()):.2f}")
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3-3. モデル推定

    - 各chainでは，パラメータの事後分布もトレースプロットも似たような傾向を示していることから収束性は問題ないと判断できる．
    - arvizによる簡易診断でも問題ないという結果になっている
    - パラメータの事前分布と事後分布を確認すると，更新がされていることがわかる
    """)


@app.cell
def _(model, pm):
    # MCMCによるサンプリング
    with model:
        idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=0)
    return (idata,)


@app.cell
def _(az, idata, mo):
    # 収束性診断
    # 簡単に診断する
    mo.output.append(az.diagnose(idata))
    # 数値の指標
    mo.output.append(az.summary(idata, var_names=["lam"]))
    # 図での確認
    mo.output.append(az.plot_trace_dist(idata, var_names=["lam"]))


@app.cell
def _(az, idata, prior):
    # 事前分布と事後分布を確認する
    # marimo notebookのため(ミューテーションを追跡できず，実行順を保証できない)，tmp変数に新しく入れている
    # 通常は，idata["prior"] = prior["prior"] として，そのまま追加してよい．
    tmp = idata.copy(deep=True)
    tmp["prior"] = prior["prior"]
    tmp["prior_predictive"] = prior["prior_predictive"]
    az.plot_prior_posterior(tmp, var_names=["lam"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3-4. 事後予測チェック
    """)


@app.cell
def _(az, idata, model, pm):
    # 事後予測チェック
    with model:
        # marimo notebookのため，ppc変数に新しく入れている
        ppc = pm.sample_posterior_predictive(idata, random_seed=0)
    az.plot_ppc_rootogram(ppc)
    return (ppc,)


@app.cell
def _(ppc):
    # 事後サンプリングにおいて，12件以上が1回でも出る月の割合を算出する
    ratio_over12 = 100 * float(
        (ppc["posterior_predictive"]["y_obs"].max(axis=2) >= 12).mean()
    )
    print(f"1日でも12件以上の事故件数が出る月の割合[%]: {ratio_over12:.4f}")
    return (ratio_over12,)


@app.cell
def _(ppc, y):
    real_var = float(y.var())
    post_var = float(ppc["posterior_predictive"]["y_obs"].var())
    print(f"実データの分散: {real_var:.4f}")
    print(f"事後サンプリングの分散: {post_var:.4f}")
    return post_var, real_var


@app.cell(hide_code=True)
def _(mo, post_var, ratio_over12, real_var):
    mo.md(rf"""
    ### 3-5. 考察

    - 事後予測チェックを行うと，1日12件の事故はほとんど起こらないと見える
    - 1ヶ月内で1日の事故件数が12件以上となる月が存在する割合は，{ratio_over12:.4f} となる．
    - よって，3月に12件出た日があるのは，偶然出たとも考えられなくはないが，その確率は非常に小さいので，件数が多い予測が難しい
    - また，実データの分散を見ると {real_var:.4f} となり，事後サンプリングの分散は {post_var:.4f} と実データの方が分散が大きい．

    次に行う解析
    - ばらつきが大きいということなので，過分散を考慮できるモデル(負の二項分布等)に変更する
    - 今後は曜日・祝日や天気情報といった変数を加えて，モデルを作る
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 補足: 最尤推定値，事後分布の解析解，ベイズ推論

    最尤推定値は $mean(\bm{y})$ で求められる．

    尤度をポアソン分布 $\mathrm{Poisson}(D \mid \lambda)$ ，事前分布をガンマ分布 $\mathrm{Gamma}(\lambda \mid \alpha, \beta)$ とし，得られたデータ $D = \bm{y} \in \mathbb{Z}_{\ge 0}^n$とした時，事後分布は以下のガンマ分布になる．

    $$
    \mathrm{Gamma}(\alpha + sum(\bm{y}), \beta + n)
    $$
    """)


@app.cell
def _(alpha, beta, idata, np, plt, stats, y):
    # 解析的に求めた事後分布とベイズ推論によって求めた事後分布を比較する
    # 最尤推定値
    lam_mle = float(y.mean())
    # 解析解
    alpha_post = float(alpha + y.sum())
    beta_post = beta + len(y)
    # 解析解の事後平均値
    post_mean = (alpha_post) / beta_post
    # 解析解のMAP
    post_map = (alpha_post - 1) / beta_post

    # ベイズ推論
    lam_post = idata["posterior"][
        "lam"
    ].values.ravel()  # 事後分布のlamを取り出す

    # 描画
    _x = np.linspace(lam_post.min(), lam_post.max(), 300)
    _fig, _ax = plt.subplots()
    # ベイズ推論
    _ax.hist(lam_post, bins=50, density=True, alpha=0.5, label="Bayes")
    # 解析解
    _ax.plot(
        _x,
        stats.gamma.pdf(_x, a=alpha_post, scale=1 / beta_post),
        label=f"Analytical solution Gamma({alpha_post:.0f}, {beta_post})",
    )
    # 解析解の事後平均
    _ax.axvline(
        post_mean,
        color="red",
        linestyle="--",
        label=f"EAP: {post_mean:.2f}",
    )
    # 解析解のMAP
    _ax.axvline(
        post_map, color="blue", linestyle="--", label=f"MAP: {post_map:.2f}"
    )
    # 最尤推定
    _ax.axvline(
        lam_mle, color="green", linestyle="--", label=f"MLE: {lam_mle:.2f}"
    )

    # 可視化
    _ax.set(xlabel="λ", ylabel="pdf")
    _ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    _fig


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
