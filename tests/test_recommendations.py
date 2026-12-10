import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from datatriage.cleaning import clean
from datatriage.detectors import _is_identifier_like, generate_recommendations


def test_identifier_protection_and_notices():
    df = pd.DataFrame({
        "customer_id": [f"C{i:03d}" for i in range(25)],
        "zip": ["00123"] * 25,
        "account_ref": ["12345678"] * 25,
        "serial_num": [str(1000 + i) for i in range(25)],
        "batch": ["B01", "B01", None] + [f"B{i:02d}" for i in range(3, 25)],
        "measurement": [round(10.123 + i * 0.37, 3) for i in range(25)],
        "valid": [10.0 + (i % 5) * 0.5 for i in range(25)],
    })
    assert _is_identifier_like(df["customer_id"], "customer_id")
    assert _is_identifier_like(df["zip"], "zip")
    assert _is_identifier_like(df["account_ref"], "account_ref")
    assert _is_identifier_like(df["serial_num"], "serial_num")
    assert _is_identifier_like(df["batch"], "batch")
    assert not _is_identifier_like(df["measurement"], "measurement")
    assert not _is_identifier_like(df["valid"], "valid")

    recs = generate_recommendations(df)
    protected_cols = {"customer_id", "zip", "account_ref", "serial_num", "batch"}
    forbidden = {"to_numeric", "to_datetime", "fill_mean", "fill_median", "lowercase", "remove_outliers"}
    for r in recs:
        if r.target_column in protected_cols:
            assert r.action_kind not in forbidden
    batch_notice = [r for r in recs if r.target_column == "batch"]
    assert len(batch_notice) == 1
    assert batch_notice[0].action_kind == "review_only"
    assert batch_notice[0].action_risk == "review"
    assert "missing" in batch_notice[0].reason and "duplicate" in batch_notice[0].reason


def test_trim_whitespace_unlocks_empty_column_and_missingness():
    df = pd.DataFrame({
        "blank_ws": ["   ", " ", "\t", "  ", "   "],
        "notes": [" ok ", "   ", "ok", "ok", "ok"],
    })
    untouched = df.copy(deep=True)
    recs_before = generate_recommendations(df)
    assert_frame_equal(df, untouched)
    assert [r.action_kind for r in recs_before if r.target_column == "blank_ws"] == ["trim_whitespace"]
    assert all(r.action_kind != "remove_empty_columns" for r in recs_before)

    trimmed = clean(df, [
        next(
            __import__("datatriage.models", fromlist=["Action"]).Action(r.action_kind, r.target_column, r.parameter)
            for r in recs_before if r.target_column == "blank_ws"
        ),
        next(
            __import__("datatriage.models", fromlist=["Action"]).Action(r.action_kind, r.target_column, r.parameter)
            for r in recs_before if r.target_column == "notes"
        ),
    ]).frame
    recs_after = generate_recommendations(trimmed)
    assert any(r.action_kind == "remove_empty_columns" and r.action_risk == "low" for r in recs_after)
    notes_fill = [r for r in recs_after if r.target_column == "notes"]
    assert any(r.action_kind == "fill_mode" and r.action_risk == "review" for r in notes_fill)


def test_constant_and_exact_duplicate_recommendations():
    df = pd.DataFrame({
        "status": ["active", "active", "active", "active"],
        "item": ["a", "a", "b", "c"],
    })
    recs = generate_recommendations(df)
    dup_rec = next(r for r in recs if r.action_kind == "remove_duplicates")
    assert dup_rec.target_column is None
    assert dup_rec.action_risk == "review"
    assert "1 exact duplicate" in dup_rec.reason

    const_rec = next(r for r in recs if r.target_column == "status")
    assert const_rec.action_kind == "review_only"
    assert const_rec.action_risk == "review"
    assert "'active'" in const_rec.reason


def test_numeric_and_datetime_risk_levels():
    df = pd.DataFrame({
        "clean_num": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
        "dirty_num": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "bad"],
        "iso_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"] * 2,
        "ambiguous_date": ["03/04/2025", "05/06/2025", "01/02/2025", "07/08/2025", "09/10/2025"] * 2,
        "mixed_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
                       "2024-01-06", "2024-01-07", "2024-01-08", "2024-01-09", "03/04/2025"],
        "plain_nums": ["100", "200", "300", "400", "500"] * 2,
    })
    recs = {(r.action_kind, r.target_column): r for r in generate_recommendations(df)}
    assert recs["to_numeric", "clean_num"].action_risk == "low"
    assert recs["to_numeric", "dirty_num"].action_risk == "review"
    assert "1 value(s) would become missing" in recs["to_numeric", "dirty_num"].reason

    assert recs["to_datetime", "iso_date"].action_risk == "low"
    assert recs["to_datetime", "iso_date"].parameter == "%Y-%m-%d"
    assert recs["to_datetime", "ambiguous_date"].action_risk == "review"
    assert recs["to_datetime", "mixed_date"].action_risk == "review"
    assert ("to_datetime", "plain_nums") not in recs


def test_missing_fills_skew_tie_breaking_and_high_missingness():
    df = pd.DataFrame({
        "mostly_missing": [1.0, 2.0] + [None] * 10,
        "symmetric_num": [10.0, 11.0, 12.0, 10.0, 11.0, 12.0, 10.0, 11.0, 12.0, 11.0, 10.0, None],
        "skewed_num": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 100.0, None],
        "tied_cat": ["a", "a", "b", "b", "c", None, "a", "b", "d", "e", "f", "g"],
        "dominant_cat": ["x", "x", "x", "x", "x", "y", "z", "w", "v", "u", "t", None],
        "low_share_cat": ["a", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", None],
        "date_with_null": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
                           "2024-01-06", "2024-01-07", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", None],
    })
    recs = generate_recommendations(df)
    by_col = {r.target_column: r for r in recs if r.action_kind != "to_datetime"}
    assert by_col["mostly_missing"].action_kind == "review_only"
    assert by_col["mostly_missing"].action_risk == "review"
    assert by_col["symmetric_num"].action_kind == "fill_mean"
    assert by_col["symmetric_num"].action_risk == "review"
    assert by_col["skewed_num"].action_kind == "fill_median"
    assert by_col["skewed_num"].action_risk == "review"
    assert by_col["tied_cat"].action_kind == "fill_custom"
    assert by_col["tied_cat"].parameter == "Unknown"
    assert by_col["dominant_cat"].action_kind == "fill_mode"
    assert by_col["low_share_cat"].action_kind == "fill_custom"
    # Never fill datetime columns with fill_mode or fill_custom
    assert all(r.action_kind not in {"fill_mode", "fill_custom"} for r in recs if r.target_column == "date_with_null")


def test_lowercase_outliers_iqr_zero_and_pipeline_ordering():
    df = pd.DataFrame({
        "city": ["Almaty", "almaty", " Astana ", "Astana"] + ["Shymkent"] * 22,
        "spend": [10.0, 12.0, 11.0, 13.0, 10.0, 12.0, 11.0, 13.0, 10.0, 12.0,
                  11.0, 13.0, 10.0, 12.0, 11.0, 13.0, 10.0, 12.0, 11.0, 13.0,
                  10.0, 12.0, 11.0, 13.0, 999.0, 10.0],
        "zero_iqr": [1.0] * 25 + [50.0],
        "empty": [None] * 26,
    })
    df.loc[23] = df.loc[22]  # introduce an exact duplicate row without altering city variants or 50.0
    recs = generate_recommendations(df)
    priorities = [r.priority for r in recs]
    assert priorities == sorted(priorities)
    assert any(r.action_kind == "trim_whitespace" and r.target_column == "city" for r in recs)
    assert any(r.action_kind == "lowercase" and r.target_column == "city" and r.action_risk == "review" for r in recs)
    assert any(r.action_kind == "remove_outliers" and r.target_column == "spend" and r.action_risk == "review" for r in recs)
    assert any(r.action_kind == "remove_outliers" and r.target_column == "zero_iqr" and r.action_risk == "review" for r in recs)
    assert any(r.action_kind == "remove_empty_columns" and r.action_risk == "low" for r in recs)
    assert any(r.action_kind == "remove_duplicates" and r.action_risk == "review" for r in recs)


def test_clean_dataset_returns_no_recommendations():
    df = pd.DataFrame({
        "item": ["apple", "banana", "cherry", "date", "elderberry"],
        "qty": [1, 2, 3, 4, 5],
        "price": [1.5, 2.0, 2.5, 3.0, 3.5],
    })
    assert generate_recommendations(df) == []
