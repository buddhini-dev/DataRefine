"""Explicit heuristics with affected row positions and human-readable reasons."""
from bisect import bisect_left
import re
import numpy as np
import pandas as pd
from .models import FingerprintRule, Issue, Settings
from .profiling import inferred_type, numeric_values, outlier_mask
from .validation import validate_frame, validate_settings

DATE_FORMATS = {"ISO (2024-12-31)": "%Y-%m-%d", "Day first (31/12/2024)": "%d/%m/%Y", "Month first (12/31/2024)": "%m/%d/%Y"}


def date_values(series: pd.Series, date_format: str) -> pd.Series:
    # exact parsing; explicit format resolves ambiguous day/month ordering.
    return pd.to_datetime(series, format=date_format, errors="coerce", exact=True)


def proximity_column_kind(series: pd.Series) -> str:
    """Return 'datetime', 'numeric', or 'unsupported' for a candidate proximity column."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "unsupported"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    nonnull = series.dropna()
    if nonnull.empty or nonnull.map(lambda v: isinstance(v, (bool, np.bool_))).all():
        return "unsupported"
    nums = numeric_values(nonnull)
    if float(nums.notna().mean()) >= 0.5 and np.isfinite(nums.dropna()).any():
        return "numeric"
    str_vals = nonnull[nonnull.map(lambda v: isinstance(v, str))].map(lambda v: v.strip())
    if not str_vals.empty:
        date_like = str_vals.map(lambda v: bool(re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T\s].*)?$|^\d{1,2}/\d{1,2}/\d{4}(?:\s.*)?$", v)))
        if float(date_like.mean()) >= 0.5:
            return "datetime"
        parsed = pd.to_datetime(str_vals, format="mixed", errors="coerce")
        if float(parsed.notna().mean()) >= 0.5:
            return "datetime"
    return "unsupported"


def format_fingerprint_rule(fp: FingerprintRule) -> str:
    cols = ", ".join(fp.columns)
    if fp.proximity_column is None:
        return f"Fingerprint [{cols}] (exact key match)"
    unit = "min" if fp.proximity_mode == "minutes" else "max diff"
    tol = f"{fp.tolerance:g}" if fp.tolerance is not None else "0"
    return f"Fingerprint [{cols}] · Proximity `{fp.proximity_column}` (≤ {tol} {unit})"


def _proximity_numeric_values(series: pd.Series, mode: str) -> pd.Series:
    if mode == "minutes":
        dt = series if pd.api.types.is_datetime64_any_dtype(series) else pd.to_datetime(series, format="mixed", errors="coerce")
        vals = pd.Series(np.nan, index=series.index, dtype=float)
        valid = dt.notna()
        if valid.any():
            vals.loc[valid] = dt.loc[valid].astype("int64") / 60_000_000_000.0
        return vals
    vals = numeric_values(series)
    return vals.where(np.isfinite(vals), np.nan)


def find_near_duplicates(df: pd.DataFrame, fp: FingerprintRule) -> tuple[list[int], list[int]]:
    """Return sorted 0-based (matched_positions, duplicate_positions_to_remove) without mutating df."""
    if df.empty or not fp.columns:
        return [], []
    fp_cols = list(fp.columns)
    has_any_key = df[fp_cols].notna().any(axis=1)
    if not has_any_key.any():
        return [], []

    # Map original positional index 0..len(df)-1 safely regardless of DataFrame index labels.
    work = df[fp_cols].copy()
    work["__pos__"] = np.arange(len(df), dtype=int)
    valid_work = work.loc[has_any_key]
    prox_vals = None
    if fp.proximity_column is not None and fp.proximity_mode in {"minutes", "numeric"} and fp.tolerance is not None:
        prox_vals = _proximity_numeric_values(df[fp.proximity_column], fp.proximity_mode).to_numpy()

    matched: set[int] = set()
    to_remove: list[int] = []
    tol = float(fp.tolerance) if fp.tolerance is not None else 0.0

    for _, group in valid_work.groupby(fp_cols, dropna=False, sort=False):
        positions = group["__pos__"].tolist()
        if len(positions) < 2:
            continue
        if prox_vals is None:
            matched.update(positions)
            to_remove.extend(positions[1:])
            continue

        # Keep first occurrence within tolerance in row order; leave rows outside tolerance intact.
        kept_vals: list[float] = []
        kept_rows: list[int] = []
        for pos in positions:
            val = prox_vals[pos]
            if np.isnan(val):
                continue
            insert_at = bisect_left(kept_vals, val)
            anchor_candidates: list[int] = []
            for neighbor in (insert_at - 1, insert_at):
                if 0 <= neighbor < len(kept_vals) and abs(val - kept_vals[neighbor]) <= tol:
                    anchor_candidates.append(kept_rows[neighbor])
            if anchor_candidates:
                matched.add(min(anchor_candidates))
                matched.add(pos)
                to_remove.append(pos)
            else:
                kept_vals.insert(insert_at, float(val))
                kept_rows.insert(insert_at, pos)

    return sorted(matched), sorted(to_remove)


def detect_issues(df: pd.DataFrame, settings: Settings = Settings(), notes: list[str] | None = None) -> list[Issue]:
    validate_frame(df)
    validate_settings(df, settings)
    issues: list[Issue] = []

    def add(kind, col, severity, mask, explanation, action, unit="cells"):
        mask = np.asarray(mask, dtype=bool)
        count = int(mask.sum())
        if count:
            issues.append(Issue(kind, col, severity, count, count / len(mask) * 100 if len(mask) else 0,
                                explanation, action, tuple(int(x) for x in np.flatnonzero(mask)), unit))

    if len(df.columns):
        add("duplicate_rows", None, "MEDIUM", df.duplicated(), "Exact duplicate rows after the first occurrence.", "Review and optionally remove exact duplicate rows.", "rows")
    for col in df:
        s = df[col]
        missing = s.isna()
        if len(s):
            add("missing", col, "HIGH" if missing.mean() >= .2 else "LOW", missing, "Null cells; empty CSV fields are null, whitespace is not.", "Inspect missingness before selecting a fill operation.")
            if missing.all():
                add("empty_column", col, "MEDIUM", missing, "Every cell in this column is missing.", "Optionally remove the empty column.")
            elif missing.mean() >= settings.almost_empty:
                add("almost_empty", col, "MEDIUM", missing, f"At least {settings.almost_empty:.0%} of this column is missing.", "Review whether the column is still useful.")
            if s.nunique() == 1:
                add("constant", col, "INFO", ~missing, "All non-missing values are identical.", "Inspect; a constant can be legitimate.")
        add("whitespace", col, "LOW", s.map(lambda v: isinstance(v, str) and v != v.strip()), "Leading or trailing whitespace in text.", "Optionally trim whitespace.")
        add("blank_text", col, "LOW", s.map(lambda v: isinstance(v, str) and not v.strip()), "Empty or whitespace-only text is not yet a null value.", "Optionally convert blank strings to missing.")
        values = s.dropna()
        types = set(values.map(lambda v: type(v).__name__))
        nums = numeric_values(s) if inferred_type(s) != "datetime" else pd.Series(np.nan, index=s.index)
        numeric_mask = nums.notna()
        if len(types) > 1:
            add("mixed_types", col, "MEDIUM", ~missing, "Multiple stored Python types: " + ", ".join(sorted(types)), "Review before explicit type conversion.")
        elif numeric_mask.any() and (~numeric_mask & ~missing).any():
            add("mixed_numeric_text", col, "MEDIUM", ~numeric_mask & ~missing, "Some non-missing values parse as numbers and others do not.", "Inspect values; they may be valid identifiers or categories.")
        add("infinite", col, "HIGH", np.isinf(nums), "Positive or negative infinity cannot be used in finite summaries.", "Review the source; numeric conversion does not repair infinity.")
        if inferred_type(s) == "numeric":
            add("outlier", col, "INFO", outlier_mask(s, settings.iqr_multiplier),
                f"Outside Q1 − {settings.iqr_multiplier:g} × IQR or Q3 + {settings.iqr_multiplier:g} × IQR (finite values; at least 4). Outlier does not necessarily mean incorrect data.",
                "Inspect; optional row removal is high risk.")
        text = values[values.map(lambda v: isinstance(v, str))]
        variants: dict[str, set[str]] = {}
        for value in text.unique():
            variants.setdefault(value.strip().casefold(), set()).add(value)
        inconsistent = {value for group in variants.values() if len(group) > 1 for value in group}
        add("category_variants", col, "LOW", s.isin(inconsistent), "Values differ only in capitalization or surrounding whitespace.", "Review optional trim / capitalization normalization.")
        shapes = text.map(lambda v: "ISO" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v.strip()) else "slash" if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", v.strip()) else "")
        if shapes.ne("").any():
            if shapes[shapes.ne("")].nunique() > 1:
                add("mixed_date_formats", col, "LOW", s.isin(text[shapes.ne("")]), "Both ISO and slash-separated date-like strings are present. No date meaning is assumed.", "Set an explicit date validation format; review before conversion.")
            if not any(r.kind == "date" and r.column == col for r in settings.rules):
                add("date_like", col, "INFO", s.isin(text[shapes.ne("")]), "Date-shaped text detected; ambiguous dates require an explicit format.", "Configure a date rule in the sidebar to count invalid dates.")
        if col.startswith("Unnamed:"):
            add("index_like", col, "INFO", np.ones(len(s), dtype=bool), "Unnamed header may be an exported index; it could still be useful data.", "Inspect before explicitly dropping the column.")
    # Equal-value columns can be meaningful; flag without removing.
    fingerprints: dict[tuple, list[str]] = {}
    for col in df:
        key = (str(df[col].dtype), int(pd.util.hash_pandas_object(df[col], index=False).sum()))
        for other in fingerprints.get(key, []):
            if df[col].equals(df[other]):
                add("duplicate_column", col, "INFO", np.ones(len(df), dtype=bool), f'Values match column "{other}" exactly.', "Review whether both columns are needed.")
                break
        fingerprints.setdefault(key, []).append(col)
    for rule in settings.rules:
        s = df[rule.column]
        if rule.kind == "date":
            add("invalid_date", rule.column, "HIGH", s.notna() & date_values(s, rule.date_format).isna(), f"Non-null values fail the configured date format {rule.date_format}.", "Correct the source or explicitly convert; invalid values become missing.")
        elif rule.kind == "numeric":
            add("invalid_numeric", rule.column, "HIGH", s.notna() & numeric_values(s).isna(), "Non-null values cannot be parsed as numbers under the configured rule.", "Correct values or explicitly convert; invalid values become missing.")
        elif rule.kind == "identifier":
            add("duplicate_identifier", rule.column, "HIGH", s.notna() & s.duplicated(keep=False), "All occurrences of repeated, non-null identifiers under the configured rule.", "Review repeated identifiers; no automatic deletion.")
        elif rule.kind == "range":
            nums = numeric_values(s)
            bad = s.notna() & (nums.isna() | ~np.isfinite(nums))
            if rule.minimum is not None:
                bad |= nums < rule.minimum
            if rule.maximum is not None:
                bad |= nums > rule.maximum
            add("range_violation", rule.column, "HIGH", bad, f"Configured numeric range: {rule.minimum} to {rule.maximum}; non-numeric/infinite values also fail.", "Correct the source; no automatic clipping.")
    for note in notes or []:
        if note.startswith("Duplicate column name"):
            issues.append(Issue("duplicate_header", None, "MEDIUM", 1, 100 / max(len(df.columns), 1), note, "Import names were made unique to preserve every column.", (), "columns"))
    if settings.fingerprint_rule is not None and len(df.columns):
        fp = settings.fingerprint_rule
        matched, duplicate_rows = find_near_duplicates(df, fp)
        if matched:
            add(
                "near_duplicate_rows",
                None,
                "MEDIUM",
                np.isin(np.arange(len(df)), matched),
                f"{len(matched):,} row(s) involved in near-duplicate groups ({len(duplicate_rows):,} extra row(s) beyond first occurrences) under {format_fingerprint_rule(fp)}.",
                "Review sample rows and optionally remove near-duplicate rows in Cleaning.",
                "rows",
            )
    return issues


from .recommendations import _is_identifier_like, generate_recommendations  # noqa: E402, F401
