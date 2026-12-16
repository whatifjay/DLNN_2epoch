"""Rain-intensity categories and dummy (one-hot) variables, plus time helpers
that respect how ECMWF accumulates rain.

Categories follow standard definitions:

* Hourly rate (mm/h), AMS Glossary / UK Met Office intensity classes:
    dry 0 | light < 2.5 | moderate 2.5–7.6 | heavy 7.6–50 | violent >= 50
* 3-hour total (mm/3h), for ECMWF's 3-hour blocks:
    dry < 0.5 | light 0.5–2.5 | moderate 2.5–7.5 | heavy >= 7.5
  The 0.5 mm floor treats one or two gauge tips (0.1–0.4 mm) as dry, because at
  that level the gauge can't tell drizzle from noise; 2.5 and 7.5 mm mean at least one
  hour's worth of rain at the AMS light/moderate boundary (2.5 mm/h) and a 3-hour
  mean rate at that boundary. Classes are ~94 / 4 / 1.7 / 0.4 % of observed blocks.
  (The hourly classes applied to total / 3 leave 'heavy' and 'violent' almost empty.)
* Daily total (mm/day), ETCCDI climate-index thresholds (R1mm, R10mm, R20mm):
    dry < 1 | light 1–10 | heavy 10–20 | very_heavy >= 20

ECMWF rain on Open-Meteo is a 3-hour total spread evenly over its three hours,
stamped at the END of each hour (01, 02, 03 UTC = the 00–03 block). So:
* use `block_3h(ts)` to group hours into ECMWF's 3-hour blocks, and
* use `rain_day(ts)` instead of ts.floor('D') so the 22–00 block isn't split.
"""
import numpy as np
import pandas as pd

HOURLY_LABELS = ['dry', 'light', 'moderate', 'heavy', 'violent']
BLOCK_3H_BINS = [-np.inf, 0.5, 2.5, 7.5, np.inf]              # left-closed: [a, b)
BLOCK_3H_LABELS = ['dry', 'light', 'moderate', 'heavy']
DAILY_BINS = [-np.inf, 1.0, 10.0, 20.0, np.inf]               # left-closed: [a, b)
DAILY_LABELS = ['dry', 'light', 'heavy', 'very_heavy']


def rain_class(mm, scale='hourly'):
    """Ordered categorical rain class.
    `scale` is 'hourly' (mm in one hour), '3h' (mm in an ECMWF 3-hour block) or 'daily' (mm/day)."""
    mm = pd.Series(mm)
    if scale == 'hourly':
        # 0 -> dry; (0, 2.5) light; [2.5, 7.6) moderate; [7.6, 50) heavy; >= 50 violent
        cut = pd.cut(mm, [-np.inf, 0.0, 2.5 - 1e-9, 7.6 - 1e-9, 50.0 - 1e-9, np.inf], labels=HOURLY_LABELS)
    elif scale == '3h':
        cut = pd.cut(mm, BLOCK_3H_BINS, labels=BLOCK_3H_LABELS, right=False)
    elif scale == 'daily':
        cut = pd.cut(mm, DAILY_BINS, labels=DAILY_LABELS, right=False)
    else:
        raise ValueError("scale must be 'hourly', '3h' or 'daily'")
    return cut


def rain_dummies(mm, scale='hourly', prefix='rain'):
    """One-hot (0/1) columns, one per category, always all categories in the same order.
    Missing input -> all zeros in that row (check with the original column if needed)."""
    cls = rain_class(mm, scale)
    return pd.get_dummies(cls, prefix=prefix, dtype='int8')


def block_3h(ts):
    """Start of the ECMWF 3-hour block each timestamp belongs to (hours 01-03 -> 00:00)."""
    return (pd.to_datetime(ts) - pd.Timedelta('1h')).dt.floor('3h')


def rain_day(ts):
    """UTC day that an end-of-hour rain value belongs to (00:00 counts for the previous day)."""
    return (pd.to_datetime(ts) - pd.Timedelta('1h')).dt.floor('D')
