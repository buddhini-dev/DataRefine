"""Pure, context-aware cleaning recommendation engine."""
import re
import numpy as np
import pandas as pd
from .detectors import find_near_duplicates, format_fingerprint_rule
from .models import Recommendation, Settings
from .profiling import numeric_values, outlier_mask
from .validation import validate_frame

_IDENTIFIER_EXACT = {"_id", "id", "code", "batch", "lot", "sku", "key", "phone", "zip"}
_IDENTIFIER_SEP_SUFFIXES = ("_id", "_code", "_batch", "_lot", "_sku", "_key", "_phone", "_zip",
                            "-id", "-code", "-batch", "-lot", "-sku", "-key", "-phone", "-zip",
                            " id", " code", " batch", " lot", " sku", " key", " phone", " zip")
_IDENTIFIER_JOINED_SUFFIXES = ("code", "batch", "lot", "sku", "key", "phone", "zip",
                               "userid", "custid", "orderid", "clientid", "productid", "itemid", "uuid", "guid")
_DATE_SHAPE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?)?$|^\d{1,2}/\d{1,2}/\d{4}$")
_DATE_CANDIDATE_FORMATS = (
    ("%Y-%m-%d", True),
    ("%Y/%m/%d", True),
    ("%d/%m/%Y", False),
    ("%m/%d/%Y", False),
)
_PRIORITY = {
    "trim_whitespace": 1,
    "remove_empty_columns": 2,
    "remove_duplicates": 3,
    "to_numeric": 4,
    "to_datetime": 4,
    "fill_median": 5,
    "fill_mean": 5,
    "fill_mode": 5,
    "fill_custom": 5,
    "lowercase": 6,
    "remove_outliers": 7,
    "review_only": 8,
}


def _is_identifier_name(name: str) -> bool:
    lowered = name.strip().lower()
    if lowered in _IDENTIFIER_EXACT or lowered.endswith(_IDENTIFIER_SEP_SUFFIXES) or lowered.endswith(_IDENTIFIER_JOINED_SUFFIXES):
        return True
    return bool(re.search(r"[a-z0-9](?:Id|ID)$", name.strip()))


def _looks_like_date_series(nonnull: pd.Series) -> bool:
    str_vals = nonnull[nonnull.map(lambda v: isinstance(v, str))]
    if str_vals.empty:
        return False
    return float(str_vals.map(lambda v: bool(_DATE_SHAPE_RE.match(v.strip()))).mean()) >= 0.5


def _is_identifier_like(series: pd.Series, name: str) -> bool:
    """Return True if column name or values indicate an identifier/key rather than a measurement."""
    if _is_identifier_name(name):
        return True
    nonnull = series.dropna()
    if nonnull.empty:
        return False
    str_vals = nonnull[nonnull.map(lambda v: isinstance(v, str))].map(lambda v: v.strip())
    if not str_vals.empty:
        has_leading_zero = str_vals.map(lambda v: bool(re.fullmatch(r"0\d+", v))).any()
        has_long_digits = str_vals.map(lambda v: bool(re.fullmatch(r"\d{8,}", v))).any()
        if has_leading_zero or has_long_digits:
            return True
    if len(nonnull) < 20:
        return False
    if nonnull.nunique() / len(nonnull) < 0.98:
        return False
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    if _looks_like_date_series(nonnull):
        return False
    if pd.api.types.is_numeric_dtype(series):
        finite = pd.to_numeric(nonnull, errors="coerce")
        if finite.isna().any() or not np.isfinite(finite).all():
            return False
        if (finite < 0).any():
            return False
        return bool((finite == np.floor(finite)).all())
    if not str_vals.empty and len(str_vals) == len(nonnull):
        if str_vals.map(lambda v: bool(re.fullmatch(r"\d+", v))).all():
            return True
        # Compact alphanumeric codes without whitespace (and not decimal numbers)
        is_compact_code = str_vals.map(lambda v: bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", v))).all()
        has_code_markers = str_vals.map(lambda v: bool(re.search(r"[\d_-]", v))).all()
        return bool(is_compact_code and has_code_markers)
    return False


def _evaluate_datetime(nonnull: pd.Series) -> dict | None:
    """Detect whether a string/object series is datetime-convertible and whether format is unambiguous."""
    if len(nonnull) < 5 or pd.api.types.is_numeric_dtype(nonnull) or pd.api.types.is_bool_dtype(nonnull) or pd.api.types.is_datetime64_any_dtype(nonnull):
        return None
    str_vals = nonnull[nonnull.map(lambda v: isinstance(v, str))]
    if len(str_vals) < 5:
        return None
    stripped = str_vals.map(lambda v: v.strip())
    # Exclude columns that are primarily plain numbers.
    if float(pd.to_numeric(stripped, errors="coerce").notna().mean()) >= 0.5:
        return None

    total = len(nonnull)
    matches = []
    for fmt, is_unambiguous_shape in _DATE_CANDIDATE_FORMATS:
        parsed = pd.to_datetime(stripped, format=fmt, errors="coerce", exact=True)
        ok_count = int(parsed.notna().sum())
        if ok_count / total >= 0.90:
            matches.append((fmt, is_unambiguous_shape, ok_count, total - ok_count))

    if matches:
        matches.sort(key=lambda item: (-item[2], not item[1]))
        fmt, is_unambiguous_shape, ok_count, fail_count = matches[0]
        ambiguous_slash = len([m for m in matches if m[0] in {"%d/%m/%Y", "%m/%d/%Y"}]) > 1
        return {
            "format": fmt,
            "fail_count": fail_count,
            "ok_count": ok_count,
            "total": total,
            "ambiguous": ambiguous_slash,
            "mixed": fail_count > 0 and _looks_like_date_series(nonnull),
        }

    # Check mixed date shapes (e.g., ISO + slash) where no single format hits 90% alone.
    if _looks_like_date_series(nonnull):
        mixed_parsed = pd.to_datetime(stripped, format="mixed", errors="coerce")
        ok_count = int(mixed_parsed.notna().sum())
        if ok_count / total >= 0.90:
            best_fmt = max(
                _DATE_CANDIDATE_FORMATS,
                key=lambda item: int(pd.to_datetime(stripped, format=item[0], errors="coerce", exact=True).notna().sum()),
            )[0]
            best_ok = int(pd.to_datetime(stripped, format=best_fmt, errors="coerce", exact=True).notna().sum())
            return {
                "format": best_fmt,
                "fail_count": total - best_ok,
                "ok_count": best_ok,
                "total": total,
                "ambiguous": True,
                "mixed": True,
            }
    return None


def generate_recommendations(df: pd.DataFrame, settings: Settings | None = None) -> list[Recommendation]:
    """Generate prioritized, non-mutating cleaning recommendations for df."""
    validate_frame(df)
    if len(df) == 0 or len(df.columns) == 0:
        return []

    recommendations: list[Recommendation] = []
    n_rows = len(df)
    col_order = {col: idx for idx, col in enumerate(df.columns)}

    # 1. Completely empty columns (dataset-wide action)
    empty_cols = [col for col in df.columns if bool(df[col].isna().all())]
    if empty_cols:
        recommendations.append(Recommendation(
            action_kind="remove_empty_columns",
            target_column=None,
            confidence="high",
            action_risk="low",
            reason=f"{len(empty_cols)} column(s) ({', '.join(empty_cols)}) are 100% missing across all {n_rows:,} rows.",
            priority=_PRIORITY["remove_empty_columns"],
        ))

    # 2. Exact duplicate rows (dataset-wide action)
    dup_rows = int(df.duplicated().sum())
    if dup_rows > 0:
        recommendations.append(Recommendation(
            action_kind="remove_duplicates",
            target_column=None,
            confidence="high",
            action_risk="review",
            reason=f"{dup_rows:,} exact duplicate row(s) ({dup_rows / n_rows * 100:.1f}%) detected; review before removing because repeated rows can be legitimate records.",
            priority=_PRIORITY["remove_duplicates"],
        ))

    # 2b. Near-duplicate rows (when a fingerprint rule is active in settings)
    if settings is not None and settings.fingerprint_rule is not None:
        fp = settings.fingerprint_rule
        if all(c in df for c in fp.columns) and (fp.proximity_column is None or fp.proximity_column in df):
            matched, extra = find_near_duplicates(df, fp)
            if extra:
                recommendations.append(Recommendation(
                    action_kind="remove_near_duplicates",
                    target_column=None,
                    confidence="medium",
                    action_risk="review",
                    reason=f"{len(extra):,} near-duplicate row(s) across {len(matched):,} matched row(s) under {format_fingerprint_rule(fp)}; review before removing.",
                    priority=_PRIORITY["remove_duplicates"],
                    parameter=fp,
                ))

    # 3. Per-column recommendations
    for col in df.columns:
        if col in empty_cols:
            continue
        s = df[col]
        nonnull = s.dropna()
        missing_count = int(s.isna().sum())
        is_identifier = _is_identifier_like(s, col)

        if is_identifier:
            dup_ids = int(nonnull.duplicated().sum())
            if missing_count > 0 or dup_ids > 0:
                parts = []
                if missing_count > 0:
                    parts.append(f"{missing_count:,} missing value(s) ({missing_count / n_rows * 100:.1f}%)")
                if dup_ids > 0:
                    parts.append(f"{dup_ids:,} duplicate non-null value(s)")
                recommendations.append(Recommendation(
                    action_kind="review_only",
                    target_column=col,
                    confidence="high",
                    action_risk="review",
                    reason=f"Identifier column '{col}' has {' and '.join(parts)}; review keys manually rather than auto-imputing or converting.",
                    priority=_PRIORITY["review_only"],
                ))
            continue

        # Constant column notice (skip whitespace-only strings handled by trim_whitespace)
        if nonnull.nunique() == 1:
            const_value = nonnull.iloc[0]
            if not (isinstance(const_value, str) and not const_value.strip()):
                recommendations.append(Recommendation(
                    action_kind="review_only",
                    target_column=col,
                    confidence="high",
                    action_risk="review",
                    reason=f"Column '{col}' has a single constant non-null value ({const_value!r}) across {len(nonnull):,} row(s); review whether it should be kept.",
                    priority=_PRIORITY["review_only"],
                ))

        is_bool = pd.api.types.is_bool_dtype(s) or (not nonnull.empty and nonnull.map(lambda v: isinstance(v, (bool, np.bool_))).all())
        is_native_num = pd.api.types.is_numeric_dtype(s) and not is_bool
        is_native_dt = pd.api.types.is_datetime64_any_dtype(s)
        has_strings = not nonnull.empty and nonnull.map(lambda v: isinstance(v, str)).any()

        # Trim whitespace on non-identifier string columns
        if not is_native_num and not is_native_dt and not is_bool and has_strings:
            ws_affected = int(nonnull.map(lambda v: isinstance(v, str) and v != v.strip()).sum())
            if ws_affected > 0:
                recommendations.append(Recommendation(
                    action_kind="trim_whitespace",
                    target_column=col,
                    confidence="high",
                    action_risk="low",
                    reason=f"{ws_affected:,} cell(s) ({ws_affected / n_rows * 100:.1f}%) in '{col}' have leading or trailing whitespace; trimming also turns blank-only strings into missing.",
                    priority=_PRIORITY["trim_whitespace"],
                ))

        # Convert to numeric (non-identifier string/object columns with >= 5 non-null and >= 90% numeric)
        numeric_convertible = False
        nums_all = numeric_values(s)
        if not is_native_num and not is_native_dt and not is_bool and has_strings and len(nonnull) >= 5:
            nonnull_nums = nums_all.loc[nonnull.index]
            ok_count = int(nonnull_nums.notna().sum())
            fail_count = len(nonnull) - ok_count
            if ok_count / len(nonnull) >= 0.90:
                numeric_convertible = True
                if fail_count == 0:
                    recommendations.append(Recommendation(
                        action_kind="to_numeric",
                        target_column=col,
                        confidence="high",
                        action_risk="low",
                        reason=f"All {ok_count:,} non-null text value(s) (100.0%) in '{col}' parse cleanly as numbers.",
                        priority=_PRIORITY["to_numeric"],
                    ))
                else:
                    recommendations.append(Recommendation(
                        action_kind="to_numeric",
                        target_column=col,
                        confidence="medium",
                        action_risk="review",
                        reason=f"{ok_count:,}/{len(nonnull):,} non-null values ({ok_count / len(nonnull) * 100:.1f}%) in '{col}' parse as numbers, but {fail_count:,} value(s) would become missing.",
                        priority=_PRIORITY["to_numeric"],
                    ))

        # Convert to datetime (non-identifier string/object columns, not plain numbers)
        dt_info = None if (numeric_convertible or is_native_num or is_native_dt or is_bool) else _evaluate_datetime(nonnull)
        if dt_info is not None:
            if dt_info["fail_count"] == 0 and not dt_info["ambiguous"] and not dt_info["mixed"]:
                recommendations.append(Recommendation(
                    action_kind="to_datetime",
                    target_column=col,
                    confidence="high",
                    action_risk="low",
                    reason=f"All {dt_info['ok_count']:,} non-null value(s) (100.0%) in '{col}' match unambiguous format {dt_info['format']}.",
                    priority=_PRIORITY["to_datetime"],
                    parameter=dt_info["format"],
                ))
            else:
                details = []
                if dt_info["ambiguous"]:
                    details.append("day/month order is ambiguous or formats are mixed")
                if dt_info["fail_count"] > 0:
                    details.append(f"{dt_info['fail_count']:,} value(s) fail format {dt_info['format']} and would become missing")
                recommendations.append(Recommendation(
                    action_kind="to_datetime",
                    target_column=col,
                    confidence="medium",
                    action_risk="review",
                    reason=f"'{col}' looks date-like ({dt_info['ok_count']:,}/{dt_info['total']:,} match {dt_info['format']}), but {' and '.join(details)}.",
                    priority=_PRIORITY["to_datetime"],
                    parameter=dt_info["format"],
                ))

        # Determine clean numeric eligibility for fills and outlier detection
        all_nonnull_parse_numeric = not is_bool and not is_native_dt and not nonnull.empty and not (s.notna() & nums_all.isna()).any()
        finite_nums = nums_all.replace([np.inf, -np.inf], np.nan).dropna() if all_nonnull_parse_numeric else pd.Series(dtype=float)

        # Missing value fills (0 < missing < len(df))
        if 0 < missing_count < n_rows:
            missing_pct = missing_count / n_rows
            if missing_pct >= 0.40:
                recommendations.append(Recommendation(
                    action_kind="review_only",
                    target_column=col,
                    confidence="high",
                    action_risk="review",
                    reason=f"'{col}' is missing {missing_count:,} value(s) ({missing_pct * 100:.1f}%, >= 40%); review business meaning before filling.",
                    priority=_PRIORITY["review_only"],
                ))
            elif all_nonnull_parse_numeric:
                if len(finite_nums) >= 10:
                    skew = float(finite_nums.skew()) if len(finite_nums) >= 3 else 0.0
                    skew = 0.0 if pd.isna(skew) else skew
                    if abs(skew) > 1.0:
                        recommendations.append(Recommendation(
                            action_kind="fill_median",
                            target_column=col,
                            confidence="medium",
                            action_risk="review",
                            reason=f"'{col}' has {missing_count:,} missing value(s) ({missing_pct * 100:.1f}%) and skewed numeric distribution (|skew|={abs(skew):.2f} > 1.0); review filling with median.",
                            priority=_PRIORITY["fill_median"],
                        ))
                    else:
                        recommendations.append(Recommendation(
                            action_kind="fill_mean",
                            target_column=col,
                            confidence="medium",
                            action_risk="review",
                            reason=f"'{col}' has {missing_count:,} missing value(s) ({missing_pct * 100:.1f}%) and approximately symmetric numeric distribution (|skew|={abs(skew):.2f}); review filling with mean.",
                            priority=_PRIORITY["fill_mean"],
                        ))
            elif not is_native_dt and dt_info is None and not is_bool and not numeric_convertible:
                counts = nonnull.value_counts(dropna=True)
                top_val = counts.index[0]
                top_count = int(counts.iloc[0])
                is_unique_top = int((counts == top_count).sum()) == 1
                top_share = top_count / len(nonnull)
                if is_unique_top and top_share >= 0.35:
                    recommendations.append(Recommendation(
                        action_kind="fill_mode",
                        target_column=col,
                        confidence="medium",
                        action_risk="review",
                        reason=f"'{col}' is missing {missing_count:,} value(s) ({missing_pct * 100:.1f}%); most common value {top_val!r} covers {top_share * 100:.1f}% (>= 35%) with no tie.",
                        priority=_PRIORITY["fill_mode"],
                    ))
                else:
                    recommendations.append(Recommendation(
                        action_kind="fill_custom",
                        target_column=col,
                        confidence="medium",
                        action_risk="review",
                        reason=f"'{col}' is missing {missing_count:,} value(s) ({missing_pct * 100:.1f}%) with no single dominant mode (>= 35%); review filling with custom text ('Unknown').",
                        priority=_PRIORITY["fill_custom"],
                        parameter="Unknown",
                    ))

        # Normalize text to lowercase (non-identifier, non-date, non-numeric string columns with case collisions)
        if not is_native_num and not is_native_dt and not is_bool and not numeric_convertible and not all_nonnull_parse_numeric and dt_info is None and has_strings:
            text_vals = nonnull[nonnull.map(lambda v: isinstance(v, str))]
            before_distinct = int(text_vals.nunique())
            after_distinct = int(text_vals.str.lower().nunique())
            if before_distinct > after_distinct:
                recommendations.append(Recommendation(
                    action_kind="lowercase",
                    target_column=col,
                    confidence="medium",
                    action_risk="review",
                    reason=f"Case variants detected in '{col}': lowercasing merges {before_distinct:,} distinct values into {after_distinct:,}.",
                    priority=_PRIORITY["lowercase"],
                ))

        # Outlier rows (non-identifier numeric columns with >= 25 non-null finite values)
        if all_nonnull_parse_numeric and len(finite_nums) >= 25:
            q1, q3 = float(finite_nums.quantile(0.25)), float(finite_nums.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask = outlier_mask(s, 1.5)
            outlier_count = int(mask.sum())
            if outlier_count > 0:
                recommendations.append(Recommendation(
                    action_kind="remove_outliers",
                    target_column=col,
                    confidence="medium",
                    action_risk="review",
                    reason=f"{outlier_count:,} row(s) ({outlier_count / n_rows * 100:.1f}%) in '{col}' fall outside 1.5x IQR bounds [{lower:g}, {upper:g}]; verify before removing.",
                    priority=_PRIORITY["remove_outliers"],
                    parameter=1.5,
                ))

    recommendations.sort(key=lambda r: (r.priority, -1 if r.target_column is None else col_order.get(r.target_column, 9999), r.action_kind))
    return recommendations
