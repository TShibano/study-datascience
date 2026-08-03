# Pythonでスラスラわかるベイズ推論「超」入門

## 書籍情報

- タイトル: Pythonでスラスラわかるベイズ推論「超」入門
- 著者: 赤石雅典
- 出版社: 講談社
- GitHub: https://github.com/makaishi2/python_bayes_intro/tree/main

書籍中のサンプルコードは PyMC 5.7.2 / ArviZ 0.15.1 を前提に書かれている．
本リポジトリでは，そのまま動かすのではなく，現行バージョン（PyMC 6.2.0 / ArviZ 1.2.0）に読み替えながら実装する．

## バージョン差異まとめ（PyMC 5.7.2 → 6.2.0，ArviZ 0.15.1 → 1.2.0）

### PyMC 5 → 6

- **既定サンプラーが nutpie（Rust実装）に変更．**
  従来の Python/C 実装の NUTS ではなく，`pip install "pymc[nutpie]"` で入る nutpie が既定で使われるようになった．
  自前実装のサンプラーを明示したい場合は `pm.sample(nuts_sampler="pymc")` のように明示指定する．
- **`pm.sample()` の戻り値が `xarray.DataTree` ベースの `InferenceData` に統一．**
  ArviZ 1.0 の内部データ構造刷新（後述）と合わせて，PyMC 側もこれに追従した．
- **対応 Python バージョンの引き上げ**（3.11 以降が前提）．
- 5.x で `DeprecationWarning` が出ていた古いAPI（旧パラメータ化・旧引数名など）が削除された．
  書籍のコードで警告が出ている場合，v6 では単純にエラーになることがある．

### ArviZ 0.15 → 1.0

- **最大の変更点: `InferenceData` が `xarray.DataTree` そのものになった．**
  旧来の `arviz.InferenceData` にアクセスすると `MigrationWarning` が出て `xarray.DataTree` が返る（`InferenceData is DataTree` が成立する設計）．
  `idata.posterior` のようなグループアクセスの基本的な使い勝手は保たれているが，内部実装が大きく変わっている．
- **パッケージが3つのサブパッケージに分割され，`arviz` 名前空間に統合された．**
  - `arviz-base`: `from_dict` / `from_netcdf` などのデータ変換・I/O
  - `arviz-stats`: 診断指標・モデル比較などの統計処理
  - `arviz-plots`: 可視化（matplotlib / bokeh / plotly 等，複数バックエンド対応）
- **`from_netcdf` / `from_zarr` が xarray の `open_datatree` の薄いラッパーに変更．**
- プロット関数群が `arviz-plots` の設計に合わせて刷新されており，書籍中の `az.plot_*` の呼び出し方・引数が一部変わっている場合がある．

### 実装時の方針

- 書籍のコードは「PyMC 5 系 + 旧 ArviZ」の作法で書かれているため，本リポジトリの notebook では都度 v6 系の書き方に置き換える．
- サンプリング結果は `xarray.DataTree` 前提で扱い，`idata.posterior["変数名"]` のようなアクセスを基本とする．
- 可視化まわりで書籍の記述通りに動かない場合は，ArviZ 公式の migration guide を参照する．
