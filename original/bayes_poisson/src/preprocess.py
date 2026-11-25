"""preprocess.py
警察庁が公開しているデータをダウンロードして利用する．
URL: https://www.npa.go.jp/publications/statistics/koutsuu/opendata/2025/opendata_2025.html
本票データから，以下に該当する列・行を抽出し，日ごとの事故数データを得る
“都道府県コード” == “65” (和歌山)
“発生日時　　年” == “2025”
“発生日時　　月” == “03”
“発生日時　　日”
"""

# %%
from datetime import date
import polars as pl

# %%
schema = pl.Schema(
    {
        "都道府県コード": pl.String,
        "発生日時　　年": pl.UInt32,
        "発生日時　　月": pl.UInt32,
        "発生日時　　日": pl.UInt32,
    }
)
todofuken_code = "65"
year = 2025
month = 3
df = pl.read_csv(
    "../data/honhyo_2025.csv",
    # "https://www.npa.go.jp/publications/statistics/koutsuu/opendata/2025/honhyo_2025.csv", 直接取得する場合
    schema_overrides=schema,
    encoding="cp932",
    columns=list(schema.keys()),
).filter(
    pl.col("都道府県コード") == todofuken_code,
    pl.col("発生日時　　年") == year,
    pl.col("発生日時　　月") == month,
)
# %%
df.head()

# %% 日付データを作成する
df = df.with_columns(
    pl.date(
        pl.col("発生日時　　年"), pl.col("発生日時　　月"), pl.col("発生日時　　日")
    ).alias("DATE")
)
counts = df.group_by("DATE").len().rename({"len": "N"})
counts
# %%
# 事故が0の日も行として残すため，3月の日付を作る
all_days = pl.DataFrame(
    {"DATE": pl.date_range(date(2025, 3, 1), date(2025, 3, 31), eager=True)}
)
daily = (
    all_days.join(counts, on="DATE", how="left")
    .with_columns(pl.col("N").fill_null(0))
    .sort("DATE")
)

# %%
daily
# %%
daily.write_parquet("../data/count_wakayama_2025_03.parquet")
