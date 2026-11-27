"""preprocess.py
警察庁が公開しているデータをダウンロードして前処理を行う
出典: 警察庁Webページ(2025年 https://www.npa.go.jp/publications/statistics/koutsuu/opendata/2025/opendata_2025.html)
本票データから，以下に該当する列・行を抽出し，日ごとの事故数データを得る
"""

# %%
from datetime import date
import polars as pl

def fetch_trafic_accident_data(year: int) -> pl.DataFrame:
    """警察庁のウェブページから年を指定して，全国の交通事故発生件数を取得する"""
    if year <= 2018 and 2026 <= year:
        raise (
            ValueError("取得可能なデータは2019年から2025年までです(2026年11月27日現在)")
        )
    # スキーマ定義
    schema = pl.Schema(
        {
            "都道府県コード": pl.String,
            "発生日時　　年": pl.UInt32,
            "発生日時　　月": pl.UInt32,
            "発生日時　　日": pl.UInt32,
        }
    )
    url: str = f"https://www.npa.go.jp/publications/statistics/koutsuu/opendata/{year}/honhyo_{year}.csv"
    df: pl.DataFrame = pl.read_csv(
        url, schema=schema, encoding="cp932", columns=list(schema.keys())
    )
    return df


def preprocess_daily_count_data(
    df: pl.DataFrame,
    start_date: date,
    end_date: date,
    *,
    code: str | None,
) -> pl.DataFrame:
    """必要な日付の区間のデータを絞って，1日単位の発生件数のデータに前処理する
    都道府県コードを指定しない場合，全国の1日の件数になる
    """
    df = df.with_columns(
        pl.date(
            pl.col("発生日時　　年"), pl.col("発生日時　　月"), pl.col("発生日時　　日")
        ).alias("DATE")
    ).drop(["発生日時　　年", "発生日時　　月", "発生日時　　日"])
    if not code:
        df = df.filter(pl.col("都道府県コード") == code)
    count_df = df.group_by("DATE").len().rename({"len": "N"})
    daily: pl.DataFrame = pl.DataFrame(
        {"DATE": pl.date_range(start_date, end_date)}
    )
    daily_count_df = (
        daily.join(count_df, on="DATE", how="left")
        .with_columns(pl.col("N").fill_null())
        .sort("DATE")
    )
    return daily_count_df



