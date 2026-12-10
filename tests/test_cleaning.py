import pandas as pd
import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from datatriage.cleaning import ACTION_INFO, clean
from datatriage.models import Action, FingerprintRule


def test_ordered_plan_copy_and_net_counts():
    df = pd.DataFrame({"name": [" a ", "a", None], "n": [1, 1, None]})
    untouched = df.copy(deep=True)
    result = clean(df, [Action("trim", "name"), Action("remove_duplicates"), Action("remove_empty_rows")])
    assert_frame_equal(df, untouched)
    assert result.frame.iloc[0].tolist() == ["a", 1]
    assert result.rows_removed == 2
    assert result.cells_modified == 1
    assert [x["rows_removed"] for x in result.log] == [0, 1, 1]


@pytest.mark.parametrize("kind,expected", [("fill_median", 2), ("fill_mean", 4)])
def test_numeric_filling(kind, expected):
    df = pd.DataFrame({"n": [1, 2, 9, None]})
    result = clean(df, [Action(kind, "n")])
    assert result.frame.iloc[-1, 0] == expected
    assert result.cells_modified == 1


def test_mode_tie_uses_first_appearance():
    result = clean(pd.DataFrame({"s": ["b", "a", None]}), [Action("fill_mode", "s")])
    assert result.frame.iloc[-1, 0] == "b"


def test_custom_fill_and_blank_conversion():
    df = pd.DataFrame({"s": [" ", "", None, "a"]})
    result = clean(df, [Action("blank_to_null", "s"), Action("fill_custom", "s", "Unknown")])
    assert result.frame["s"].tolist() == ["Unknown", "Unknown", "Unknown", "a"]
    assert result.log[0]["new_missing_cells"] == 2
    assert result.cells_modified == 3


def test_column_and_empty_removal():
    df = pd.DataFrame({"a": [None], "b": [1], "c": [2]})
    result = clean(df, [Action("remove_empty_columns"), Action("drop_column", "c")])
    assert result.frame.columns.tolist() == ["b"]
    assert result.columns_removed == 2


def test_conversions_and_information_loss_count():
    df = pd.DataFrame({"n": ["001", "bad"], "d": ["31/12/2024", "invalid"]})
    result = clean(df, [Action("to_numeric", "n"), Action("to_datetime", "d", "%d/%m/%Y")])
    assert result.frame.loc[0, "n"] == 1
    assert result.frame.loc[0, "d"] == pd.Timestamp("2024-12-31")
    assert result.frame.iloc[1].isna().all()
    assert [x["new_missing_cells"] for x in result.log] == [1, 1]


def test_lowercase_and_outlier_removal():
    df = pd.DataFrame({"n": [1, 1, 1, 1, 100], "s": ["A"] * 5})
    result = clean(df, [Action("lowercase", "s"), Action("remove_outliers", "n", 1.5)])
    assert len(result.frame) == 4
    assert result.frame["s"].tolist() == ["a"] * 4


@pytest.mark.parametrize("action", [Action("nope"), Action("trim", "missing"), Action("fill_median", "a"),
                                    Action("fill_custom", "a", ""), Action("remove_outliers", "a", 20)])
def test_invalid_plans_do_not_mutate(action):
    df = pd.DataFrame({"a": ["x", None]})
    before = df.copy(deep=True)
    with pytest.raises(ValueError):
        clean(df, [Action("trim", "a"), action])
    assert_frame_equal(df, before)


@pytest.mark.parametrize("kind", ["fill_mean", "fill_median", "fill_mode"])
def test_all_missing_cannot_invent_statistics(kind):
    with pytest.raises(ValueError):
        clean(pd.DataFrame({"a": [None, None]}), [Action(kind, "a")])


def test_empty_and_duplicate_index_inputs():
    df = pd.DataFrame({"a": [1, 1]}, index=[4, 4])
    result = clean(df, [Action("remove_duplicates")])
    assert result.rows_removed == 1
    assert clean(df.iloc[:0], []).cells_modified == 0


def test_dtype_only_not_counted_as_value_change():
    result = clean(pd.DataFrame({"a": [1, 2]}), [Action("to_numeric", "a")])
    assert result.cells_modified == 0


def test_actions_after_dropped_column_fail():
    with pytest.raises(ValueError, match="removed"):
        clean(pd.DataFrame({"a": [1]}), [Action("drop_column", "a"), Action("trim", "a")])


def test_remove_column_duplicates_keeps_first_per_column_value():
    df = pd.DataFrame({
        "customer_id": ["C1", "C1", "C2", "C3", "C2"],
        "name": ["Alice", "Alice B", "Bob", "Cara", "Bob Two"],
    })
    untouched = df.copy(deep=True)
    result = clean(df, [Action("remove_column_duplicates", "customer_id")])
    assert_frame_equal(df, untouched)
    assert result.frame["customer_id"].tolist() == ["C1", "C2", "C3"]
    assert result.frame["name"].tolist() == ["Alice", "Bob", "Cara"]
    assert result.rows_removed == 2
    assert result.cells_modified == 0
    assert result.log[0]["action"] == "remove_column_duplicates"
    assert result.log[0]["column"] == "customer_id"
    assert result.log[0]["rows_removed"] == 2

    exact = clean(df, [Action("remove_duplicates")])
    assert exact.rows_removed == 0


def test_remove_column_duplicates_requires_existing_column():
    df = pd.DataFrame({"a": [1, 1]})
    with pytest.raises(ValueError, match="missing or previously removed"):
        clean(df, [Action("remove_column_duplicates", "missing")])
    with pytest.raises(ValueError, match="missing or previously removed"):
        clean(df, [Action("remove_column_duplicates")])


def test_trim_whitespace_strips_and_converts_blank_to_missing():
    df = pd.DataFrame({"a": ["  hello ", "   ", "\t\n", None, "world"], "b": [" ", "  ", "", None, "\t"]})
    untouched = df.copy(deep=True)
    result = clean(df, [
        Action("trim_whitespace", "a"),
        Action("trim_whitespace", "b"),
        Action("remove_empty_columns"),
    ])
    assert_frame_equal(df, untouched)
    assert result.frame.columns.tolist() == ["a"]
    assert result.frame["a"].iloc[0] == "hello"
    assert pd.isna(result.frame["a"].iloc[1])
    assert pd.isna(result.frame["a"].iloc[2])
    assert pd.isna(result.frame["a"].iloc[3])
    assert result.frame["a"].iloc[4] == "world"
    assert result.columns_removed == 1


def test_duplicate_action_order_in_action_info():
    keys = list(ACTION_INFO)
    assert keys[:3] == ["remove_duplicates", "remove_near_duplicates", "remove_column_duplicates"]
    assert [ACTION_INFO[k][0] for k in keys[:3]] == [
        "Remove exact duplicate rows",
        "Remove near-duplicate rows (fingerprint rule)",
        "Remove duplicate rows by key column",
    ]


def test_remove_near_duplicates_minutes_numeric_and_fingerprint_only():
    df = pd.DataFrame({
        "email": ["a@x.com", "a@x.com", "a@x.com", "b@x.com", "b@x.com"],
        "ts": ["2025-01-01 10:00:00", "2025-01-01 10:15:00", "2025-01-01 14:00:00", "2025-01-01 09:00:00", "2025-01-01 09:05:00"],
        "amount": [100.0, 100.5, 105.0, 20.0, 25.0],
    })
    untouched = df.copy(deep=True)

    # Minutes window keeps first occurrence within 30 min and keeps 14:00 row intact.
    res_min = clean(df, [Action("remove_near_duplicates", value=FingerprintRule(("email",), "ts", "minutes", 30.0))])
    assert_frame_equal(df, untouched)
    assert res_min.rows_removed == 2
    assert res_min.frame["ts"].tolist() == ["2025-01-01 10:00:00", "2025-01-01 14:00:00", "2025-01-01 09:00:00"]

    # Numeric tolerance keeps row within 1.0 of first occurrence and keeps 105.0 & 25.0 intact.
    res_num = clean(df, [Action("remove_near_duplicates", value=FingerprintRule(("email",), "amount", "numeric", 1.0))])
    assert_frame_equal(df, untouched)
    assert res_num.rows_removed == 1
    assert res_num.frame["amount"].tolist() == [100.0, 105.0, 20.0, 25.0]

    # Fingerprint-only keeps first occurrence per fingerprint.
    res_fp = clean(df, [Action("remove_near_duplicates", value=FingerprintRule(("email",)))])
    assert res_fp.rows_removed == 3
    assert res_fp.frame["email"].tolist() == ["a@x.com", "b@x.com"]


def test_remove_near_duplicates_requires_configured_rule():
    with pytest.raises(ValueError, match="Configure a fingerprint duplicate rule"):
        clean(pd.DataFrame({"a": [1, 1]}), [Action("remove_near_duplicates")])


def test_placeholders_to_nan_defaults_custom_whitespace_and_scope():
    df = pd.DataFrame({
        "a": [" N/A ", "na", "null", "NONE", "", "-", "--", "?", "valid", 0],
        "b": ["TBD", "missing\n"[:7], "keep", "n/a", "NULL", "None", "  --  ", " ? ", "ok", 42],
    })
    untouched = df.copy(deep=True)

    # Single-column default placeholders
    single = clean(df, [Action("placeholders_to_nan", "a")])
    assert_frame_equal(df, untouched)
    assert single.frame["a"].iloc[:8].isna().all()
    assert single.frame["a"].iloc[8] == "valid"
    assert single.frame["a"].iloc[9] == 0
    assert single.frame["b"].iloc[0] == "TBD"
    assert single.frame["b"].iloc[3] == "n/a"

    # All-columns (column=None) with comma/newline custom placeholders + case/whitespace matching
    all_cols = clean(df, [Action("placeholders_to_nan", None, "  tbd , MISSING\nCUSTOM ")])
    assert_frame_equal(df, untouched)
    assert all_cols.frame["a"].iloc[:8].isna().all()
    assert all_cols.frame["b"].iloc[0] is np.nan or pd.isna(all_cols.frame["b"].iloc[0])
    assert pd.isna(all_cols.frame["b"].iloc[1])
    assert all_cols.frame["b"].iloc[2] == "keep"
    assert all_cols.frame["b"].iloc[3:8].isna().all()
    assert all_cols.frame["b"].iloc[8] == "ok"
    assert all_cols.frame["b"].iloc[9] == 42


def test_placeholders_to_nan_rejects_missing_column():
    with pytest.raises(ValueError, match="missing or previously removed"):
        clean(pd.DataFrame({"a": ["N/A"]}), [Action("placeholders_to_nan", "nope")])
