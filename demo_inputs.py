"""Shared synthetic examples and CSV loading for the demo and notebook."""

import csv
from io import BytesIO, TextIOWrapper

import pandas as pd

from fraud_model import INPUT_COLUMNS

EXAMPLES = pd.DataFrame(
    [
        [
            132000, 1.05, -0.2, 0.55, 0.3, -0.3, 0.1, 0.15, -0.1, 0.04, -0.2,
            0.3, 0.4, -0.1, 0.35, 0.05, 0.15, 0.2, -0.05, 0.1, 0.0, -0.1,
            0.2, -0.1, 0.27, 0.1, 0.24, -0.05, 0.02, 42.50,
        ],
        [
            153000, -2.1, 3.0, -5.5, 4.1, -1.2, -1.5, -3.9, 1.0, -4.2, -12.0,
            6.0, -13.0, 0.2, -12.5, 0.5, -7.0, -16.0, -4.0, 0.7, 0.1, 0.3,
            -0.4, -0.3, -0.1, 0.2, 0.15, 1.2, 0.3, 125.00,
        ],
    ],
    columns=INPUT_COLUMNS,
    index=["Routine purchase", "Unusual component pattern"],
)


def read_batch(contents):
    """Read a UTF-8 CSV and preserve the text in any extra columns."""
    with TextIOWrapper(BytesIO(contents), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader, [])
        if not columns:
            raise ValueError("The CSV needs a header row.")
        if len(set(columns)) != len(columns):
            raise ValueError("CSV column names must be unique.")
        records = []
        for record_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"CSV record {record_number} has the wrong number of columns.")
            records.append(row)
    return pd.DataFrame(records, columns=columns)
