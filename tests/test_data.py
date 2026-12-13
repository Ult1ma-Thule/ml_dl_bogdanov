from io import StringIO

import pandas as pd

from pipeline import frequent_types, prepare_data, read_listings


def test_read_and_prepare_data():
    csv = StringIO(
        "snapshot_date,listing_id,property_type,price\n"
        + "2026-03-21,1,House,100\n" * 50
        + "2026-03-21,2,Boat,90\n" * 49
        + "2026-06-19,3,House,120\n"
        + "2026-06-19,4,Boat,200\n"
        + "2026-06-19,5,Castle,23000\n"
        + "2026-06-19,6,,15\n"
        + "2026-09-17,7,Castle,300\n"
    )
    df = read_listings(csv)
    freq = frequent_types(df)
    X, y = prepare_data("2026-06", df, freq)

    assert freq.tolist() == ["House"]
    assert X.columns.tolist() == ["property_type"]
    assert pd.isna(X["property_type"].iloc[3])
    assert y.tolist() == [120, 200, 23000, 15]
