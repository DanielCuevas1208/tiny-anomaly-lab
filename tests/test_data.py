from tiny_anomaly_lab.data import REQUIRED_COLUMNS, load_bundled, value_columns


def test_bundled_loads_expected_schema():
    df = load_bundled()
    assert REQUIRED_COLUMNS <= set(df.columns)
    assert df.height == 336
    assert int(df["is_anomaly"].sum()) == 17


def test_value_columns_subset_of_schema():
    df = load_bundled()
    vc = value_columns(df)
    assert vc == ["temperature", "pressure"]


def test_bundled_is_sorted_by_timestamp():
    df = load_bundled()
    ts = df["timestamp"].to_list()
    assert ts == sorted(ts)
