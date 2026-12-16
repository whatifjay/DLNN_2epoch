"""Daily rainfall categories and UTC end-of-hour timestamps."""
import numpy as np
import pandas as pd

DAILY_BINS = [-np.inf, 1.0, 10.0, 20.0, np.inf]
DAILY_LABELS = ['dry', 'light', 'heavy', 'very_heavy']


def rain_class(mm):
    """Daily categories in mm/day with closed lower bounds."""
    return pd.cut(pd.Series(mm), DAILY_BINS, labels=DAILY_LABELS, right=False)


def rain_day(ts):
    """The UTC day an end-of-hour value belongs to. Midnight closes the preceding day."""
    return (pd.to_datetime(ts) - pd.Timedelta('1h')).dt.floor('D')
