
"""Figure and data helpers for the dataset exploration in Chapter 3."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch, Rectangle

from dlnn.features import rain_day
from dlnn.snirh import parse_file


def plot_forecast_calendar(cell_counts, n_cells):
    """Show regional rainfall coverage by target date and forecast lead."""
    days = cell_counts.index
    assert cell_counts.notna().all().all(), 'An audit calendar date is missing'
    assert cell_counts.ge(0).all().all() and cell_counts.le(n_cells).all().all()
    states = np.where(cell_counts.eq(n_cells), 2, np.where(cell_counts.gt(0), 1, 0))

    # Use the same colours and date-strip layout as the training protocol plots.
    colours = ['#d3d9df', '#f0d7b4', '#95b3d1', '#147e74']
    calendar_strip = np.full((1, len(days)), 3)
    image = np.vstack([calendar_strip, states.T])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True,
                             width_ratios=(2.2, 1), layout='constrained')
    zoom = min(12, len(days))
    for ax, length in zip(axes, (len(days), zoom), strict=True):
        ax.imshow(image[:, :length], aspect='auto', interpolation='nearest',
                  cmap=ListedColormap(colours), vmin=0, vmax=3)
    months = np.linspace(0, len(days) - 1, 7).astype(int)
    axes[0].set_xticks(months, days[months].strftime('%b %Y'))
    axes[0].set_yticks(range(len(image)), ['Audit', *[f'Lead {k}' for k in cell_counts]])
    axes[0].set_title(f'{days[0]:%d %b %Y} to {days[-1]:%d %b %Y} UTC · {len(days)} calendar days')
    tick = np.r_[np.arange(0, zoom - 2, 2), zoom - 1]
    axes[1].set_xticks(tick, days[tick].strftime('%d %b'), rotation=30, ha='right')
    axes[1].set_title(f'First {zoom} dates')
    labels = ['No complete cells', 'Some complete cells', f'All {n_cells} cells complete', 'Shared audit calendar']
    fig.legend(handles=[Patch(color=c, label=label) for c, label in zip(colours, labels, strict=True)],
               loc='outside upper center', ncol=4, frameon=False, fontsize=9)
    plt.show()


def plot_rain_hexagons(data, rain_leads):
    """Compare observed and forecast amounts, using colour density only for observed wet days."""
    x = np.log1p(data.obs_mm)
    rain_columns = [f'rain_lead{k}' for k in rain_leads]
    maximum = max(data.obs_mm.max(), data[rain_columns].to_numpy().max())
    limit = np.log1p(maximum)
    wet = data.obs_mm.gt(0)
    first_wet = x[wet].min()
    split, left = first_wet / 2, -limit / 45
    dry_colour = '#ba4545'
    fig, axes = plt.subplots(1, len(rain_leads), figsize=(10.5, 4.5),
                             sharex=True, sharey=True, layout='constrained')
    wet_bins = []
    for lead, column, ax in zip(rain_leads, rain_columns, axes, strict=True):
        predicted = data[column]
        y = np.log1p(predicted)
        for is_wet, mask, bounds, x_start, cmap in [
            (False, ~wet, (left, split), 0, ListedColormap([dry_colour])),
            (True, wet, (split, limit), first_wet, 'viridis'),
        ]:
            bins = ax.hexbin(x[mask], y[mask], gridsize=30, extent=[x_start, limit, 0, limit],
                             mincnt=1, cmap=cmap, linewidths=0)
            # A hexagon at the threshold can straddle it. Clip each layer to its class.
            bins.set_clip_path(Rectangle((bounds[0], 0), bounds[1] - bounds[0], limit,
                                         transform=ax.transData))
            if is_wet:
                wet_bins.append(bins)
        ax.plot([0, limit], [0, limit], ':', color='0.5', linewidth=1)
        ax.axvline(split, linestyle='--', color='0.4', linewidth=0.8)
        r_all = data.obs_mm.corr(predicted)
        r_wet = data.loc[wet, 'obs_mm'].corr(predicted[wet])
        ax.set(title=f'Lead {lead}  ·  {sum(~wet):,} dry and {sum(wet):,} wet station-days\n'
                     f'Pearson r  ·  all {r_all:.2f}  ·  wet only {r_wet:.2f}',
               xlabel='Observed SNIRH rain (mm/day)',
               xlim=(left, limit), ylim=(0, limit))
        ticks = [value for value in (0, 1, 2, 5, 10, 20, 40, 80) if value <= maximum]
        ax.set_xticks(np.log1p(ticks), ticks)
        ax.set_yticks(np.log1p(ticks), ticks)
    norm = LogNorm(vmin=1, vmax=max(2, *(bins.get_array().max() for bins in wet_bins)))
    for bins in wet_bins:
        bins.set_norm(norm)
    axes[0].set_ylabel('ECMWF forecast rain (mm/day)')
    bar = fig.colorbar(wet_bins[0], ax=axes, label='Wet station-days per hexagon')
    count_ticks = [count for count in (1, 2, 5, 10, 20, 50, 100) if count <= norm.vmax]
    bar.set_ticks(count_ticks, labels=[str(count) for count in count_ticks])
    fig.legend(handles=[Patch(color=dry_colour, label='Observed dry = 0 mm/day')],
               loc='outside lower center', frameon=False)
    plt.show()


def observed_weather(raw_dir, station_codes, days):
    """Summarise the selected gauges' raw hourly records. Keep only complete means."""
    columns = {'Temperatura do ar horária (°C)': 'temperature_c',
               'Velocidade do vento horária (m/s)': 'wind_ms',
               'Humidade relativa horária (%)': 'humidity_pct'}
    files = sorted(raw_dir.glob('*/*/*.csv'))
    parts = []
    for code in station_codes:
        station_files = [path for path in files if path.stem.endswith('_' + code.replace('/', '_'))]
        assert station_files, f'Missing SNIRH exports for {code}'
        for path in station_files:
            block = parse_file(path, columns=columns)
            assert block.station_code.eq(code).all(), path
            parts.append(block.assign(export=path.parent.parent.name))
    hourly = pd.concat(parts, ignore_index=True)
    hourly['day'] = rain_day(hourly.timestamp_utc)
    hourly = hourly.loc[hourly.day.isin(days)]
    long = hourly.melt(id_vars=['station_code', 'timestamp_utc', 'day', 'export'],
                      value_vars=list(columns.values()), var_name='Variable', value_name='value')
    long = long.loc[np.isfinite(long.value)].sort_values('export', kind='stable')
    long = long.drop_duplicates(['station_code', 'timestamp_utc', 'Variable'], keep='last')
    valid = (long.Variable.ne('humidity_pct') | long.value.between(0, 100)) & (
        long.Variable.ne('wind_ms') | long.value.ge(0))
    long = long.loc[valid]
    coverage = long.groupby(['Variable', 'station_code']).size() / (24 * len(days))
    means = long.groupby(['Variable', 'station_code', 'day']).value.agg(['mean', 'count'])
    return coverage, means.loc[means['count'].eq(24), 'mean']


def plot_wet_rates(samples):
    """Compare wet-day rates by input quantile, including conditional on a wet forecast."""
    fig, axes = plt.subplots(1, len(samples), figsize=(11, 3.7), sharey=True, layout='constrained')
    summaries = []
    for ax, (title, values, rain, forecast) in zip(axes, samples, strict=True):
        sample = pd.concat([values.rename('input'), rain.rename('observed'),
                            forecast.rename('forecast')], axis=1).dropna()
        sample['wet'] = sample.observed.gt(0)
        sample['bin'] = pd.qcut(sample.input, 5, duplicates='drop')
        groups = sample.groupby('bin', observed=True)
        forecast_wet = sample[sample.forecast.gt(0)]
        rates = groups.wet.mean().to_frame('All days')
        conditioned = forecast_wet.groupby('bin', observed=True).wet
        rates['ECMWF forecasts rain'] = conditioned.mean()
        n_forecast_wet = conditioned.size().reindex(rates.index, fill_value=0)
        positions = np.arange(len(rates))
        for column, colour in zip(rates, ('#4a74a7', '#147e74'), strict=True):
            ax.plot(positions, 100 * rates[column], marker='o', color=colour, label=column)
        for pos, rate, count in zip(positions, rates['ECMWF forecasts rain'], n_forecast_wet, strict=True):
            if 0 < count < 10:
                offset = -13 if rate > .85 else 7
                ax.annotate(f'n={count}', (pos, 100 * rate), xytext=(0, offset),
                            textcoords='offset points', ha='center', fontsize=8)
        ax.set_xticks(positions, [f'{b.left:.1f}–{b.right:.1f}' for b in rates.index],
                      rotation=35, ha='right', fontsize=8)
        ax.set(title=f'{title}\n{len(sample):,} station-days', ylim=(0, 100))
        summaries.append({
            'Variable': title,
            'Station-days': len(sample),
            'Observed dry median': sample.loc[~sample.wet, 'input'].median(),
            'Observed wet median': sample.loc[sample.wet, 'input'].median(),
            'Rank r with rainfall': sample.input.rank().corr(sample.observed.rank()),
            'Rank r with rain error': sample.input.rank().corr((sample.observed - sample.forecast).rank()),
        })
    axes[0].set_ylabel('Observed wet station-days (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False)
    plt.show()
    return pd.DataFrame(summaries).set_index('Variable')

