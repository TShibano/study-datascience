import marimo

__generated_with = "0.23.16"
app = marimo.App(width="columns")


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
    APIや内部データ構造がいくつか変わっている．

    以下では，実際にコードを動かしながら書籍執筆時点との差分を確認する．
    まとめは [`README.md`](../README.md) も参照．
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

    書籍（PyMC 5.7.2 / ArviZ 0.15.1）とはメジャーバージョンが異なるため，
    以降のセルでは実際に動かしながら差分を確認する．
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## PyMC 5 → 6: 既定サンプラーが nutpie に変更

    `pm.sample()` の `nuts_sampler` 引数は既定で `None` になっており，
    **nutpie（Rust実装のNUTS）がインストールされていればそちらが自動的に使われる．**
    書籍執筆時点（PyMC 5系）は，PyMCが自前で実装したPython/CのNUTSが既定だった．

    本リポジトリは `pymc` のみをインストールしており nutpie を追加していないため，
    以下のセルで確認すると結局PyMC自前のNUTSにフォールバックする．
    nutpieを使いたい場合は `uv add "pymc[nutpie]"` を実行する．
    自前実装を明示したい場合は `pm.sample(nuts_sampler="pymc")` のように指定する．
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
    ## 実際にモデルを組んでサンプリングしてみる

    書籍の序盤で扱われるコイン投げ（ベルヌーイ試行）と同じ構造の，
    最小構成のモデルで確認する．
    """)
    return


@app.cell
def _(np, pm):
    rng = np.random.default_rng(0)
    coin_data = rng.binomial(n=1, p=0.7, size=50)

    with pm.Model() as coin_model:
        p = pm.Beta("p", alpha=1, beta=1)
        pm.Bernoulli("obs", p=p, observed=coin_data)
        idata = pm.sample(500, tune=500, chains=2, random_seed=0, progressbar=False)
    return (idata,)


@app.cell(hide_code=True)
def _(idata, mo):
    mo.md(f"""
    ## PyMC 5 → 6 / ArviZ 0.15 → 1.0: `InferenceData` が `xarray.DataTree` に統一

    `pm.sample()` の戻り値の型は `{type(idata)}`．

    書籍（PyMC5 + ArviZ0.15）の頃は `arviz.InferenceData` という独自クラスだったが，
    ArviZ 1.0で `InferenceData` は `xarray.DataTree` そのものになった
    （`arviz.InferenceData is xarray.DataTree` が成立する設計）．
    `idata.posterior["p"]` のようなグループアクセスの書き方自体は変わっていない．
    """)
    return


@app.cell
def _(idata):
    idata.posterior["p"]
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
    ## 診断・可視化の例
    """)
    return


@app.cell
def _(az, idata):
    az.summary(idata)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `az.plot_trace` の戻り値は，書籍の頃（matplotlibの `Axes` 配列）とは異なり，
    `arviz_plots.PlotCollection` になっている．
    matplotlibバックエンドの場合，従来どおり `plt.gcf()` でFigureを取得できる．
    """)
    return


@app.cell
def _(az, idata, plt):
    az.plot_trace(idata)
    fig = plt.gcf()
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## まとめ

    | 項目 | 書籍（PyMC 5.7.2 / ArviZ 0.15.1） | 本リポジトリ（PyMC 6.2.0 / ArviZ 1.2.0） |
    | --- | --- | --- |
    | 既定NUTSサンプラー | PyMC自前実装 | nutpie（未インストール時はPyMC自前実装にフォールバック） |
    | `pm.sample()` の戻り値 | `arviz.InferenceData` | `xarray.DataTree`（`InferenceData`のエイリアス） |
    | ArviZの内部構成 | 単一パッケージ | `arviz-base` / `arviz-stats` / `arviz-plots` の3分割 |
    | `az.plot_trace` の戻り値 | matplotlibの `Axes` 配列 | `arviz_plots.PlotCollection` |
    | 対応Pythonバージョン | 3.9以降 | 3.11以降 |

    詳細は [`README.md`](../README.md) を参照．
    """)
    return


if __name__ == "__main__":
    app.run()
