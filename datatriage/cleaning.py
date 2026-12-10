"""Ordered cleaning on a deep copy. Failed plans return no partially changed data."""
import re
import numpy as np
import pandas as pd
from .models import Action, CleaningResult, FingerprintRule
from .profiling import numeric_values, outlier_mask
from .detectors import date_values, find_near_duplicates, format_fingerprint_rule
from .validation import validate_frame

ACTION_INFO = {
    "remove_duplicates": ("Remove exact duplicate rows", "LOW", "Keep the first occurrence; order matters after other actions."),
    "remove_near_duplicates": ("Remove near-duplicate rows (fingerprint rule)", "HIGH", "Keep the first occurrence per fingerprint and proximity tolerance; leaves rows outside tolerance intact."),
    "remove_column_duplicates": ("Remove duplicate rows by key column", "HIGH", "Keep the first row for each value in the selected column; discards later rows with differing values."),
    "trim": ("Trim whitespace", "LOW", "Trim only leading/trailing whitespace in text cells."),
    "trim_whitespace": ("Trim whitespace & blank strings", "LOW", "Trim leading/trailing whitespace and convert empty strings to missing."),
    "blank_to_null": ("Blank strings → missing", "LOW", "Replace empty or whitespace-only text with missing."),
    "placeholders_to_nan": ("Convert placeholders to missing (NaN)", "MEDIUM", "Replace common or custom placeholder strings (case-insensitive, trimmed) with missing."),
    "remove_empty_rows": ("Remove completely empty rows", "MEDIUM", "Only rows whose values are all missing are removed."),
    "remove_empty_columns": ("Remove completely empty columns", "MEDIUM", "Only columns whose values are all missing are removed."),
    "drop_column": ("Drop selected column", "HIGH", "Remove all values in this column."),
    "fill_median": ("Fill missing with median", "MEDIUM", "Use finite numeric values; reject mixed non-numeric data."),
    "fill_mean": ("Fill missing with mean", "MEDIUM", "Use finite numeric values; reject mixed non-numeric data."),
    "fill_mode": ("Fill missing with mode", "MEDIUM", "Use the most common value; ties use first appearance."),
    "fill_custom": ("Fill missing with custom text", "MEDIUM", "Insert the exact supplied text into missing cells."),
    "to_numeric": ("Convert to numeric", "HIGH", "Invalid values become missing; identifiers can lose leading zeros."),
    "to_datetime": ("Convert to datetime", "HIGH", "Use the explicit format; invalid values become missing."),
    "lowercase": ("Normalize text to lowercase", "MEDIUM", "Changes capitalization; can merge distinct categories."),
    "remove_outliers": ("Remove outlier rows", "HIGH", "Remove complete rows outside IQR bounds in the selected column."),
}
GLOBAL_ACTIONS = {"remove_duplicates", "remove_near_duplicates", "remove_empty_rows", "remove_empty_columns"}
DEFAULT_PLACEHOLDERS = ("N/A", "n/a", "NA", "na", "null", "NULL", "none", "None", "NONE", "", "-", "--", "?")
DEFAULT_PLACEHOLDERS_INPUT = "N/A, null, none, -, --, ?"


def parse_placeholders(custom_value=None) -> set[str]:
    """Return normalized (stripped, lowercased) default placeholders plus optional custom tokens."""
    normalized = {p.strip().lower() for p in DEFAULT_PLACEHOLDERS}
    if isinstance(custom_value, str):
        for token in re.split(r"[,\n]+", custom_value):
            stripped = token.strip().lower()
            if stripped:
                normalized.add(stripped)
    elif isinstance(custom_value, (list, tuple, set)):
        for token in custom_value:
            if isinstance(token, str):
                normalized.add(token.strip().lower())
    return normalized


def changed_cells(before: pd.DataFrame, after: pd.DataFrame) -> int:
    rows = before.index.intersection(after.index)
    cols = before.columns.intersection(after.columns)
    left, right = before.loc[rows, cols], after.loc[rows, cols]
    same = left.eq(right).fillna(False) | (left.isna() & right.isna())
    return int((~same).sum().sum())


def clean(df: pd.DataFrame, actions: list[Action]) -> CleaningResult:
    validate_frame(df)
    original = df.copy(deep=True).reset_index(drop=True)
    result = original.copy(deep=True)
    log = []
    for action in actions:
        if action.kind not in ACTION_INFO:
            raise ValueError("Unknown cleaning action.")
        if action.kind not in GLOBAL_ACTIONS and not (action.kind == "placeholders_to_nan" and action.column is None) and action.column not in result:
            raise ValueError(f"Action refers to a missing or previously removed column: {action.column}")
        before = result.copy(deep=True)
        col, kind = action.column, action.kind
        if kind == "remove_duplicates":
            result = result.drop_duplicates()
        elif kind == "remove_near_duplicates":
            fp = action.value
            if not isinstance(fp, FingerprintRule):
                raise ValueError("Configure a fingerprint duplicate rule before removing near-duplicates.")
            if not fp.columns or any(c not in result for c in fp.columns):
                raise ValueError("Fingerprint rule refers to a missing or previously removed column.")
            if fp.proximity_column is not None and fp.proximity_column not in result:
                raise ValueError(f"Fingerprint proximity column is missing or previously removed: {fp.proximity_column}")
            _, to_remove = find_near_duplicates(result, fp)
            if to_remove:
                keep_mask = np.ones(len(result), dtype=bool)
                keep_mask[to_remove] = False
                result = result.loc[keep_mask].copy()
        elif kind == "remove_column_duplicates":
            result = result.drop_duplicates(subset=[col], keep="first")
        elif kind == "remove_empty_rows":
            result = result.dropna(how="all")
        elif kind == "remove_empty_columns":
            result = result.dropna(axis=1, how="all")
        elif kind == "drop_column":
            result = result.drop(columns=[col])
        elif kind in {"trim", "trim_whitespace", "blank_to_null", "lowercase"}:
            def transform(value):
                if not isinstance(value, str):
                    return value
                if kind == "trim":
                    return value.strip()
                if kind == "trim_whitespace":
                    stripped = value.strip()
                    return pd.NA if stripped == "" else stripped
                if kind == "lowercase":
                    return value.lower()
                return pd.NA if not value.strip() else value
            result[col] = result[col].map(transform)
        elif kind == "placeholders_to_nan":
            targets = parse_placeholders(action.value)
            target_cols = list(result.columns) if col is None else [col]
            for target_col in target_cols:
                result[target_col] = result[target_col].map(
                    lambda value: np.nan if isinstance(value, str) and value.strip().lower() in targets else value
                )
        elif kind in {"fill_median", "fill_mean"}:
            nums = numeric_values(result[col])
            if (result[col].notna() & nums.isna()).any():
                raise ValueError("Numeric filling requires every existing value to parse as a number.")
            finite = nums[np.isfinite(nums)]
            if finite.empty:
                raise ValueError("No finite numeric values are available for filling.")
            replacement = float(finite.median() if kind == "fill_median" else finite.mean())
            result[col] = result[col].astype(object).where(result[col].notna(), replacement)
        elif kind in {"fill_mode", "fill_custom"}:
            if kind == "fill_mode":
                values = result[col].dropna()
                if values.empty:
                    raise ValueError("No non-missing value is available for mode filling.")
                counts = values.value_counts(sort=False)
                candidates = counts[counts == counts.max()].index
                replacement = values[values.isin(candidates)].iloc[0]
            else:
                if not isinstance(action.value, str) or not action.value.strip():
                    raise ValueError("Enter a non-blank custom replacement value.")
                replacement = action.value
            result[col] = result[col].astype(object).where(result[col].notna(), replacement)
        elif kind == "to_numeric":
            result[col] = numeric_values(result[col])
        elif kind == "to_datetime":
            if not isinstance(action.value, str) or not action.value:
                raise ValueError("Select an explicit date format.")
            result[col] = date_values(result[col], action.value)
        elif kind == "remove_outliers":
            multiplier = float(action.value if action.value is not None else 1.5)
            if not np.isfinite(multiplier) or not .5 <= multiplier <= 5:
                raise ValueError("IQR multiplier must be between 0.5 and 5.")
            nums = numeric_values(result[col])
            if (result[col].notna() & nums.isna()).any():
                raise ValueError("Outlier removal requires numeric data.")
            result = result.loc[~outlier_mask(result[col], multiplier)].copy()
        removed_rows = len(before) - len(result)
        removed_columns = len(before.columns) - len(result.columns)
        modified = changed_cells(before, result)
        logged_param = format_fingerprint_rule(action.value) if isinstance(action.value, FingerprintRule) else action.value
        log.append({"action": kind, "column": col, "parameter": logged_param,
                    "risk": ACTION_INFO[kind][1], "rows_removed": removed_rows,
                    "columns_removed": removed_columns, "cells_modified": modified,
                    "new_missing_cells": int((before.loc[result.index, result.columns].notna() & result.isna()).sum().sum())})
    return CleaningResult(result, log, len(original) - len(result),
                          len(original.columns) - len(result.columns), changed_cells(original, result))
