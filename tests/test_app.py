import pandas as pd
from streamlit.testing.v1 import AppTest


def app():
    return AppTest.from_file("app.py", default_timeout=30).run()


def test_default_demo_and_all_views():
    at = app()
    assert not at.exception
    assert at.metric[0].value == "62"
    for page in ["Issues", "Column Explorer", "Cleaning", "Report", "Methodology", "Overview"]:
        at.radio[0].set_value(page).run()
        assert not at.exception, page


def test_clean_demo_score():
    at = app()
    at.selectbox[0].select("Clean inventory demo").run()
    assert not at.exception
    assert at.metric[-1].value == "100.0"


def test_preview_apply_and_settings_invalidate():
    at = app()
    at.radio[0].set_value("Cleaning").run()
    # Forms are selected by their visible labels to avoid sidebar ordering.
    next(s for s in at.selectbox if s.label == "Action").set_value("remove_duplicates")
    next(b for b in at.button if b.label == "Add action").click().run()
    next(b for b in at.button if b.label == "Preview changes").click().run()
    assert not at.exception
    assert at.session_state["preview"][0].rows_removed == 2
    accept = next(c for c in at.checkbox if c.label.startswith("I reviewed"))
    accept.check().run()
    next(b for b in at.button if b.label == "Apply previewed plan").click().run()
    assert len(at.session_state["applied"].frame) == 60
    next(s for s in at.slider if s.label.startswith("Outlier sensitivity")).set_value(2.0).run()
    assert "applied" not in at.session_state
    assert "preview" not in at.session_state
    assert not at.exception


def test_excel_sheets_and_source_reset():
    at = app()
    at.selectbox[0].select("Excel workbook demo").run()
    assert not at.exception
    next(s for s in at.selectbox if s.label == "Excel sheet").select("Inventory").run()
    assert not at.exception
    assert at.metric[0].value == "20"


def test_new_preview_requires_new_acknowledgement():
    at = app()
    at.radio[0].set_value("Cleaning").run()
    next(b for b in at.button if b.label == "Add action").click().run()
    next(b for b in at.button if b.label == "Preview changes").click().run()
    next(c for c in at.checkbox if c.label.startswith("I reviewed")).check().run()
    assert not next(b for b in at.button if b.label == "Apply previewed plan").disabled
    next(b for b in at.button if b.label == "Preview changes").click().run()
    assert next(b for b in at.button if b.label == "Apply previewed plan").disabled
    assert not at.exception


def test_cleaning_form_shows_only_relevant_inputs():
    at = app()
    at.radio[0].set_value("Cleaning").run()

    def labels():
        return {
            "selectbox": {s.label for s in at.selectbox},
            "text_input": {t.label for t in at.text_input},
            "slider": {s.label for s in at.slider},
        }

    # Default action is remove_duplicates (dataset-wide): no Target column or parameter inputs.
    shown = labels()
    assert "Target column" not in shown["selectbox"]
    assert "Date format" not in shown["selectbox"]
    assert "Custom text" not in shown["text_input"]
    assert "IQR multiplier" not in shown["slider"]

    # Column action without extra parameters: shows Target column only.
    next(s for s in at.selectbox if s.label == "Action").set_value("trim").run()
    shown = labels()
    assert "Target column" in shown["selectbox"]
    assert "Date format" not in shown["selectbox"]
    assert "Custom text" not in shown["text_input"]
    assert "IQR multiplier" not in shown["slider"]

    # Custom missing-value fill: shows Target column and Custom text.
    next(s for s in at.selectbox if s.label == "Action").set_value("fill_custom").run()
    shown = labels()
    assert "Target column" in shown["selectbox"]
    assert "Custom text" in shown["text_input"]
    assert "Date format" not in shown["selectbox"]
    assert "IQR multiplier" not in shown["slider"]
    next(t for t in at.text_input if t.label == "Custom text").set_value("Missing").run()
    next(b for b in at.button if b.label == "Add action").click().run()

    # Datetime conversion: shows Target column and Date format.
    next(s for s in at.selectbox if s.label == "Action").set_value("to_datetime").run()
    shown = labels()
    assert "Target column" in shown["selectbox"]
    assert "Date format" in shown["selectbox"]
    assert "Custom text" not in shown["text_input"]
    assert "IQR multiplier" not in shown["slider"]

    # Outlier removal: shows Target column and IQR multiplier.
    next(s for s in at.selectbox if s.label == "Action").set_value("remove_outliers").run()
    shown = labels()
    assert "Target column" in shown["selectbox"]
    assert "IQR multiplier" in shown["slider"]
    assert "Date format" not in shown["selectbox"]
    assert "Custom text" not in shown["text_input"]

    # Other global actions also hide Target column.
    for global_action in ("remove_empty_rows", "remove_empty_columns"):
        next(s for s in at.selectbox if s.label == "Action").set_value(global_action).run()
        assert "Target column" not in labels()["selectbox"]

    assert len(at.session_state["plan"]) == 1
    assert at.session_state["plan"][0].kind == "fill_custom"
    assert at.session_state["plan"][0].value == "Missing"
    assert not at.exception


def test_remove_column_duplicates_ui_and_apply():
    at = app()
    at.radio[0].set_value("Cleaning").run()

    # Exact duplicate rows keeps Target column hidden.
    assert "Target column" not in {s.label for s in at.selectbox}

    # Column-based duplicate removal shows Target column without extra parameters.
    next(s for s in at.selectbox if s.label == "Action").set_value("remove_column_duplicates").run()
    selectbox_labels = {s.label for s in at.selectbox}
    assert "Target column" in selectbox_labels
    assert "Date format" not in selectbox_labels
    assert "Custom text" not in {t.label for t in at.text_input}
    assert "IQR multiplier" not in {s.label for s in at.slider}

    next(s for s in at.selectbox if s.label == "Target column").set_value("customer_id").run()
    next(b for b in at.button if b.label == "Add action").click().run()
    assert len(at.session_state["plan"]) == 1
    assert at.session_state["plan"][0].kind == "remove_column_duplicates"
    assert at.session_state["plan"][0].column == "customer_id"

    next(b for b in at.button if b.label == "Preview changes").click().run()
    assert not at.exception
    assert at.session_state["preview"][0].rows_removed == 2
    next(c for c in at.checkbox if c.label.startswith("I reviewed")).check().run()
    next(b for b in at.button if b.label == "Apply previewed plan").click().run()
    assert len(at.session_state["applied"].frame) == 60
    assert not at.exception


def test_recommendations_ui_dynamic_and_low_risk_batch():
    at = app()
    original_snapshot = at.session_state["loaded"].frame.copy(deep=True)
    at.radio[0].set_value("Cleaning").run()

    rec_expander = next(e for e in at.expander if e.label.startswith("Recommended cleaning suggestions ("))
    assert rec_expander.proto.expanded is False
    add_buttons = [b for b in at.button if b.label == "+ Add"]
    assert len(add_buttons) > 0

    # Clicking + Add queues one recommendation without altering source data or duplicating.
    add_buttons[0].click().run()
    assert len(at.session_state["plan"]) == 1
    assert at.session_state["loaded"].frame.equals(original_snapshot)

    # Batch-add low-risk suggestions sequentially with re-validation.
    next(b for b in at.button if b.label == "Add low-risk suggestions").click().run()
    plan_after_batch = list(at.session_state["plan"])
    assert len(plan_after_batch) > 1
    assert len(plan_after_batch) == len(set(plan_after_batch))
    assert at.session_state["loaded"].frame.equals(original_snapshot)
    assert next(b for b in at.button if b.label == "Add low-risk suggestions").disabled
    assert not at.exception

    # Clean inventory demo has only low-risk numeric conversion; after adding low-risk suggestions, none remain.
    next(s for s in at.selectbox if s.label == "Data source").select("Clean inventory demo").run()
    at.radio[0].set_value("Cleaning").run()
    assert not any("Review carefully" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Add low-risk suggestions").click().run()
    assert any("No cleaning recommendations" in s.value for s in at.success)
    assert not at.exception


def test_fingerprint_rule_dynamic_controls_issues_and_cleaning():
    at = app()

    # Unconfigured near-duplicate action shows guidance and disables Add action.
    at.radio[0].set_value("Cleaning").run()
    action_box = next(s for s in at.selectbox if s.label == "Action")
    assert list(action_box.options)[:3] == [
        "Remove exact duplicate rows",
        "Remove near-duplicate rows (fingerprint rule)",
        "Remove duplicate rows by key column",
    ]
    action_box.set_value("remove_near_duplicates").run()
    assert any("No fingerprint duplicate rule is configured" in i.value for i in at.info)
    assert next(b for b in at.button if b.label == "Add action").disabled

    # Configure fingerprint-only (Proximity = None): no tolerance input shown.
    next(m for m in at.multiselect if m.label == "Fingerprint columns").select(["city"]).run()
    assert "Time window (minutes)" not in {n.label for n in at.number_input}
    assert "Max numeric difference" not in {n.label for n in at.number_input}

    # Numeric proximity column shows Max numeric difference.
    next(s for s in at.selectbox if s.label == "Proximity column").select("spend").run()
    assert "Max numeric difference" in {n.label for n in at.number_input}
    assert "Time window (minutes)" not in {n.label for n in at.number_input}

    # Datetime/date-like proximity column shows Time window (minutes).
    next(s for s in at.selectbox if s.label == "Proximity column").select("joined").run()
    assert "Time window (minutes)" in {n.label for n in at.number_input}
    assert "Max numeric difference" not in {n.label for n in at.number_input}

    # Test fingerprint rule with city + age (numeric tolerance) -> surfaces Issues card without inflating exact Duplicate rows.
    next(m for m in at.multiselect if m.label == "Fingerprint columns").set_value(["city"]).run()
    next(s for s in at.selectbox if s.label == "Proximity column").select("age").run()
    next(n for n in at.number_input if n.label == "Max numeric difference").set_value(0.0).run()

    at.radio[0].set_value("Overview").run()
    assert next(m for m in at.metric if m.label == "Duplicate rows").value == "2"

    at.radio[0].set_value("Issues").run()
    near_exp = next(e for e in at.expander if "near duplicate rows" in e.label)
    assert len(near_exp.dataframe) == 1
    assert len(near_exp.dataframe[0].value) <= 4
    assert len(near_exp.dataframe[0].value) >= 2

    # Switch back to Cleaning, verify active rule summary, add/preview/apply without mutating source data.
    original_snapshot = at.session_state["loaded"].frame.copy(deep=True)
    at.radio[0].set_value("Cleaning").run()
    next(s for s in at.selectbox if s.label == "Action").set_value("remove_near_duplicates").run()
    assert any("Active rule:" in c.value for c in at.caption)
    assert not next(b for b in at.button if b.label == "Add action").disabled
    next(b for b in at.button if b.label == "Add action").click().run()
    next(b for b in at.button if b.label == "Preview changes").click().run()
    assert at.session_state["preview"][0].rows_removed > 0
    next(c for c in at.checkbox if c.label.startswith("I reviewed")).check().run()
    next(b for b in at.button if b.label == "Apply previewed plan").click().run()
    assert "applied" in at.session_state
    assert at.session_state["loaded"].frame.equals(original_snapshot)

    # Switching dataset auto-cleans stale fingerprint columns without crashing.
    next(s for s in at.selectbox if s.label == "Data source").select("Clean inventory demo").run()
    assert not at.exception


def test_placeholders_to_nan_ui_preview_and_apply():
    at = app()
    original_snapshot = at.session_state["loaded"].frame.copy(deep=True)
    at.radio[0].set_value("Cleaning").run()

    # Placeholder values input is hidden for other actions.
    assert "Placeholder values" not in {t.label for t in at.text_input}

    action_box = next(s for s in at.selectbox if s.label == "Action")
    assert "Convert placeholders to missing (NaN)" in action_box.options
    action_box.set_value("placeholders_to_nan").run()

    assert "Target column" in {s.label for s in at.selectbox}
    assert "Placeholder values" in {t.label for t in at.text_input}
    assert "Custom text" not in {t.label for t in at.text_input}
    assert "Date format" not in {s.label for s in at.selectbox}
    assert "IQR multiplier" not in {s.label for s in at.slider}

    target_box = next(s for s in at.selectbox if s.label == "Target column")
    assert "All columns" in target_box.options
    target_box.select("joined").run()
    next(t for t in at.text_input if t.label == "Placeholder values").set_value("N/A, null, none, -, --, ?, not-a-date").run()
    next(b for b in at.button if b.label == "Add action").click().run()

    assert len(at.session_state["plan"]) == 1
    assert at.session_state["plan"][0].kind == "placeholders_to_nan"
    assert at.session_state["plan"][0].column == "joined"

    next(b for b in at.button if b.label == "Preview changes").click().run()
    assert not at.exception
    assert at.session_state["preview"][0].cells_modified == 1
    next(c for c in at.checkbox if c.label.startswith("I reviewed")).check().run()
    next(b for b in at.button if b.label == "Apply previewed plan").click().run()
    assert pd.isna(at.session_state["applied"].frame.loc[16, "joined"])
    assert at.session_state["loaded"].frame.equals(original_snapshot)
    assert not at.exception
