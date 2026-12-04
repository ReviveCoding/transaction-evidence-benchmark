"""Read the columns and methods needed by an analysis of prediction exports."""

import pandas as pd


def read_predictions(path, *, columns, methods, cap=None):
    frames = []
    with pd.read_csv(path, usecols=columns, chunksize=32768) as chunks:
        for chunk in chunks:
            keep = chunk["method"].isin(methods)
            if cap is not None:
                keep &= chunk["cap"].eq(cap)
            frames.append(chunk.loc[keep])
    return pd.concat(frames, ignore_index=True)
