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
    # PyMCとArviZのチュートリアル

    このMarimoノートブックは，PyMC6とArviZ1のチュートリアルを記載する．
    書籍では，PyMC5とArviZ0.15を使われていたが，それぞれメジャーアップデートに伴い，
    APIや内部データ構造が大きく変わっている．そのため，最新バージョンを利用した場合，書籍通りにコードを書いても多くの場面でエラーが出る．
    ここでは差分を整理しつつ，最新バージョンでの書き方をチュートリアルを参考に掲載する．
    変更に関する概要は [`README.md`](../README.md) を参照することもできる．
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## PyMC 5 -> 6の変更点

    - バックエンド: PyTensor 3.0系に依存し，デフォルトでNumbaになった．
        - Cに戻すには， `pytensor.config.linker = "cvm"` の設定が必要である．
    - サンプラーが，NUTSからnutpieに変更
        - nutpieがインストールされていない場合，PyMC自前のNUTSを使う．
        - nutpieとは，Rustで実装された，NUTSよりも高速なサンプラーである．
    - ArivZ1.x依存
        - `arviz.InferenceData`が廃止され，`xarray.DataTree`になった．
        - `xarray.DataTree`については，本ノートブックの後半に記載している．
    - `sample_posterior_prediction`
        - `sample_vars`と`freeze_vars`引数が導入され，volatileと判定された変数は警告で扱われるようになった
        - `var_names`はサンプリングでの挙動には影響せず，`trace`に保存する変数の指定のみに使われる
    - 新機能
        - `Model.table()`メソッドの追加，リッチなテキスト表現(Dataの表示，定数畳み込みなど)

    ## ArviZ 0.15 -> 1.2の変更点

    - データ構造
        - `arviz.InferenceData`が廃止され，`xarray.DataTree`になった
    - グループアクセスの挙動変化
        - `DataTree`は任意の階層のネストをサポートするため，一貫性維持のためグループへのアクセスは常に`DataTree`を返す．
        - `Dataset`が必要な場合，`.dataset` (ビュー) / `to_dataset()` (コピー) を使う
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PyTensorとは

    PyTensorとは，多次元配列を含むす数式を定義し，最適化し，効率的に評価するためのPythonライブラリである．
    Pythonコードで数式を与えると，数式をシンボルとしてグラフ構造で記述し，そのグラフを最適化(書き換え，簡約)した上で，指定した高速なコード(Numba，C等)に変換されて実行される．

    元々は，モントリオール大学のMILAが開発したTheanoが2018年に開発停止となり，それをPyMCチームが引き継ぎ，Aesaraとして開発をしていたが，2022年からAesarをフォークしてPyTensorという名前で開発を行っている．

    - Ref
        - https://pytensor.readthedocs.io/en/latest/index.html
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### `xarray.DataTree` とは

    `xarray.DataTree` は，複数の `xarray.Dataset` を**階層構造（ツリー）にまとめたクラス**．
    Unixのファイルシステムのように，`/` 区切りのパスを持つ「グループ」の中に
    さらにグループやDatasetをネストできる．

    特徴は次のとおりである．

    - 各ノード（グループ）は，通常の `Dataset` と同じく変数・次元・座標・属性を持つ．
      ノード自体が「1つのDataset」として振る舞う．
    - 座標や次元は親ノードから子ノードへ**継承**される．
      共通の座標をルートで1回持てば，子ノードすべてで使い回せる．
    - `dt["/posterior"]` のようにパスでノードへアクセスできる．
      `dt.groups` / `dt.children` / `dt.parent` / `dt.is_root` / `dt.is_leaf`
      などツリー操作用のAPIを備える．
    - netCDF/HDF5の「グループ」概念とほぼ1対1に対応しており，
      `to_netcdf` / `from_netcdf` でそのまま入出力できる．
    - 用途としては，解像度違いの複数シミュレーション結果，複数種類のセンサー観測データなど，
      **1つのDatasetにまとめにくい，性質の異なる複数のDatasetをひとまとめに扱いたい場合**に向く．

    ArviZ/PyMCの文脈では，`posterior`（事後分布）・`sample_stats`（サンプリング統計）・
    `observed_data`（観測データ）などのグループが，まさにこの「性質の異なる複数のDataset」にあたる．
    ArviZ 1.0はこれを独自クラス `InferenceData` で包む代わりに，
    `xarray.DataTree` にそのまま乗せる設計に変えた，と理解すると分かりやすい．
    """)
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pymc as pm
    import arviz as az

    return az, np, plt, pm


@app.cell(hide_code=True)
def _(az, mo, pm):
    mo.md(f"""
    ## インストールされているバージョン
    - PyMC: `{pm.__version__}`
    - ArviZ: `{az.__version__}`
    """)
    return


@app.cell
def _(mo):
    try:
        import nutpie

        nutpie_status = f"nutpie はインストール済み（`{nutpie.__version__}`）．既定でnutpieが使われる．"
    except ImportError:
        nutpie_status = "nutpie は未インストール．`pm.sample()` はPyMC自前のNUTSにフォールバックする．"

    mo.md(nutpie_status)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 例: PyMCチュートリアル-線形回帰

    PyMCのチュートリアルである[Introductory Overview of PyMC A Motivating Example: Linear Regression](https://www.pymc.io/projects/docs/en/latest/learn/core_notebooks/pymc_overview.html)を元に，実際にコードを書いて実行する，

    正規分布の $Y$ の平均 $\mu$ は2つの説明変数 $X_1, X_2$ の線形関数であるとする．

    $$
    Y \sim N(\mu, \sigma^2) \\
    \mu = \alpha + \beta_1 X_1 + \beta_2 X_2
    $$

    ここで， $\alpha, \beta_i, \sigma$ について，事前分布を設定する．

    $$
    \alpha \sim N(0, 100) \\
    \beta_i \sim N(0, 100) \\
    \sigma \sim |N(0, 1)|
    $$

    真のパラメータは，以下とする．

    $$
    \alpha = 1 \\
    \bold{\beta} = [1, 2.5] \\
    \sigma = 1
    $$
    """)
    return


@app.cell
def _(az, np):
    # 乱数と可視化の設定
    RANDOM_SEED = 8927
    rng = np.random.default_rng(RANDOM_SEED)
    az.style.use("arviz-variat")
    return (rng,)


@app.cell
def _(np, rng):
    # データの生成
    # 真のパラメータ
    alpha_t, sigma_t = 1, 1
    beta_t = [1, 2.5]
    # サンプルサイズ
    size = 100
    # 説明変数X
    x1 = np.random.randn(size)
    x2 = np.random.randn(size) * 0.2

    # 目的変数y
    y = alpha_t + beta_t[0] * x1 + beta_t[1] * x2 + rng.normal(size=size) * sigma_t
    return x1, x2, y


@app.cell
def _(plt, x1, x2, y):
    # データの可視化
    fig, axs = plt.subplots(1, 2, sharex=True, figsize=(10, 4))
    axs[0].scatter(x1, y, alpha=0.5)
    axs[1].scatter(x2, y, alpha=0.5)
    axs[0].set(ylabel="Y", xlabel="x1")
    axs[1].set(ylabel="x2")
    return


@app.cell
def _(pm, x1, x2, y):
    # モデルの定義
    basic_model = pm.Model()

    with basic_model: 
        # パラメータの事前分布
        alpha = pm.Normal("alpha", mu=0, sigma=10)
        beta = pm.Normal("beta", mu=0, sigma=10, shape=2)
        sigma = pm.HalfNormal("sigma", sigma=1)
        # 平均
        mu = alpha + beta[0] * x1 + beta[1] * x2
        # 尤度
        Y_obs = pm.Normal("Y_obs", mu=mu, sigma=sigma, observed=y)
    return (basic_model,)


@app.cell
def _(basic_model, pm):
    with basic_model:
        # 事後サンプリング
        idata = pm.sample()
    return (idata,)


@app.cell
def _(idata):
    idata
    return


@app.cell
def _(basic_model, pm):
    with basic_model:
        step = pm.Slice()

        slice_idata = pm.sample(5000, step=step)
    return


@app.cell
def _(az, idata):
    az.plot_trace_dist(idata, combined=True)
    return


@app.cell
def _(az, idata):
    az.summary(idata, kind="stats")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ArviZ 0.15 → 1.0: 3つのサブパッケージへの分割

    ArviZ 1.0からは内部が3つのサブパッケージに分割され，`arviz` 名前空間に統合されている．

    - `arviz-base`: `from_dict` / `from_netcdf` などのデータ変換・I/O
    - `arviz-stats`: `az.summary` などの診断指標・モデル比較
    - `arviz-plots`: `az.plot_*` の可視化（matplotlib / bokeh / plotly など複数バックエンド対応）

    書籍のコードで `import arviz as az` だけで完結していた部分は，
    現行バージョンでも `arviz` 名前空間からそのまま呼べるため，import文自体の書き換えは不要．
    ただし `az.plot_trace` の戻り値の型など，内部の挙動は変わっている（次のセルで確認）．
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `az.plot_trace` の戻り値は，書籍の頃（matplotlibの `Axes` 配列）とは異なり，
    `arviz_plots.PlotCollection` になっている．
    matplotlibバックエンドの場合，従来どおり `plt.gcf()` でFigureを取得できる．
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## まとめ

    | 項目 | 書籍（PyMC 5.7.2 / ArviZ 0.15.1） | 本リポジトリ（PyMC 6.2.0 / ArviZ 1.2.0） |
    | --- | --- | --- |
    | 既定NUTSサンプラー | PyMC自前実装 | nutpie（本リポジトリでは依存関係に追加済み） |
    | `pm.sample()` の戻り値 | `arviz.InferenceData` | `xarray.DataTree`（`InferenceData`のエイリアス） |
    | ArviZの内部構成 | 単一パッケージ | `arviz-base` / `arviz-stats` / `arviz-plots` の3分割 |
    | `az.plot_trace` の戻り値 | matplotlibの `Axes` 配列 | `arviz_plots.PlotCollection` |
    | 対応Pythonバージョン | 3.9以降 | 3.11以降 |

    詳細は [`README.md`](../README.md) を参照．
    """)
    return


if __name__ == "__main__":
    app.run()
