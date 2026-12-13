"""Read the columns and methods needed by an analysis of prediction exports."""

import pandas as pd


def read_predictions(path, *, columns, methods, cap=None):
    frames = []
    # An all-numeric mask can start with significant zeroes.
    types = {name: str for name in ("pass_masks", "fail_masks") if name in columns}
    with pd.read_csv(path, usecols=columns, dtype=types, chunksize=32768) as chunks:
        for chunk in chunks:
            keep = chunk["method"].isin(methods)
            if cap is not None:
                keep &= chunk["cap"].eq(cap)
            frames.append(chunk.loc[keep])
    return pd.concat(frames, ignore_index=True)
