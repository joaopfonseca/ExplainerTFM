"""Tests for the dataset display names and ``datasets_summary.tex``."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "results"))

from _common import pretty_name  # noqa: E402
import make_datasets_table as mdt  # noqa: E402


def test_pretty_name_normalises_the_registry_styles():
    assert pretty_name("Bank_Customer_Churn") == "Bank Customer Churn"
    assert pretty_name("bank-marketing") == "Bank marketing"
    assert pretty_name("THORACIC SURGERY DATA") == "Thoracic Surgery Data"
    assert pretty_name("Htru2") == "HTRU2"
    assert pretty_name("HCV_data") == "HCV data"


def test_summary_marks_excluded_and_imputed_and_groups_by_bucket():
    df = pd.DataFrame([
        {"dataset": "A_set", "n": 1500, "d": 4, "bucket": "[3,7)", "n_classes": 2, "maj": 1000,
         "min": 500, "n_test": 450, "imputed": True, "excluded": False},
        {"dataset": "B SET", "n": 300, "d": 12, "bucket": "[11,15)", "n_classes": 3, "maj": 200,
         "min": 100, "n_test": 90, "imputed": False, "excluded": True},
    ])
    text = mdt.summary_tex(df)
    assert "A set$^*$ & 1{,}500 & 4 & 2 & 1{,}000/500 & 2.00 & 450" in text
    assert "B Set$^\\dagger$ & 300 & 12 & 3 & 200/100 & 2.00 & 90" in text
    assert text.index("[3,7)") < text.index("[11,15)")
    assert "(0 datasets)" in text  # empty bucket kept so the layout is stable
