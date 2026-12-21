"""Utility functions for pretty printing DataFrames, for logging and debugging purposes."""

import pandas as pd


def _pretty_print_state(state: pd.DataFrame) -> None:
    """Pretty print an entire state DataFrame, for debugging purposes."""
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(state)


def _pretty_print_state_str(state: pd.DataFrame) -> str:
    """Pretty print an entire state DataFrame, for debugging purposes, to a string."""
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        return state.to_string()
