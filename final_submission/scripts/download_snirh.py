"""Download original SNIRH CSVs, one per station and calendar year.
Default: all stations matching STATION_FILTER in the local inventory.
--test: Alandroal -> Fronteira -> Albernoa, with fresh test downloads.
Requires requests; no preprocessing or separate station-list file.
Records skipped stations and saves rejected export responses for manual review.
"""
import argparse
import csv
import io
import random
import re
import sys
import time
import unicodedata
from datetime import date, datetime
from html import unescape

import requests

from dlnn.paths import SNIRH_RAW, STATIONS_ALL

START = date(2024, 1, 1)
END = date(2026, 11, 27)
MIN_DELAY = 2
MAX_DELAY = 4
TIMEOUT = (30, 180)
INVENTORY = STATIONS_ALL   # national catalogue at the repository root
OUTPUT = SNIRH_RAW         # data/raw/snirh
# SNIRH Entidade -> Alentejo, matched to the local inventory metadata.
STATION_FILTER = ('entidade_responsavel_convencional', 'CCDR-ALENTEJO')
TEST_CODES = ['21M/02UG', '19L/02UG', '26J/04UG']  # Alandroal, Fronteira, Albernoa
HOME = 'https://snirh.apambiente.pt/index.php?idMain=2&idItem=1'
BASE = 'https://snirh.apambiente.pt/snirh/_dadosbase/site/'
# Both stations have observations in the supplied manual exports.
KNOWN_DATA = {'21M/02UG': date(2024, 1, 1), '26J/04UG': date(2024, 4, 1)}


def test_stations(stations):
    """Select the three pilot stations in the required order, regardless of filter."""
    selected = []
    for code in TEST_CODES:
        matches = [station for station in stations if station['code'] == code]
        if len(matches) != 1:
            raise ValueError(f'Test station {code} must appear exactly once in the inventory.')
        selected.append(matches[0])
    return selected


def select_stations(inventory, test=False):
    with inventory.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'uid', 'code', 'name'}
        if not test:
            required.add(STATION_FILTER[0])
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Inventory missing columns: {", ".join(sorted(missing))}')
        stations = list(reader)

    if test:
        selected = test_stations(stations)
    else:
        column, value = STATION_FILTER
        selected = [station for station in stations
                    if station[column].strip().casefold() == value.strip().casefold()]

    if not selected:
        raise ValueError('No stations selected. Check STATION_FILTER and inventory.')
    if any(not station['uid'].isdigit() or not station['code'].strip()
           or not station['name'].strip() for station in selected):
        raise ValueError('Selected stations must have valid UIDs, codes and names.')
    for field in ('uid', 'code'):
        if len({station[field] for station in selected}) != len(selected):
            raise ValueError(f'Duplicate station {field} in selected inventory.')
    return selected


def yearly_ranges(start, end):
    """Yield inclusive date ranges split at calendar-year boundaries."""
    for year in range(start.year, end.year + 1):
        yield max(start, date(year, 1, 1)), min(end, date(year, 12, 31))


def meteorological_uid(payload):
    try:
        html = payload.decode('utf-8-sig')
    except UnicodeDecodeError:
        html = payload.decode('latin-1')
    select = re.search(r'<select\b[^>]*\bname\s*=\s*["\']f_redes_todas\[\]["\'][^>]*>(.*?)</select\s*>',
                       html, re.I | re.S)
    if select:
        for attrs, label in re.findall(r'<option\b([^>]*)>(.*?)</option\s*>', select[1], re.I | re.S):
            name = unescape(re.sub(r'<[^>]+>', '', label)).strip().lstrip('*').strip()
            name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode().casefold().strip()
            value = re.search(r'\bvalue\s*=\s*["\'](\d+)["\']', attrs, re.I)
            if name == 'meteorologica' and value:
                return value[1]
    raise ValueError('Meteorológica network not found on the SNIRH home page.')


def parameter_ids(html):
    # Match the specific select captured in the browser, not arbitrary options.
    select = re.search(r'<select\b[^>]*\bid\s*=\s*["\']f_estacoes_parametros\[\]["\'][^>]*>(.*?)</select\s*>',
                       html, re.I | re.S)
    no_data = r'\b(?:sem dados|não (?:existem|há|foram encontrados) (?:parâmetros|dados)|nenhum parâmetro)\b'
    if select:
        options = re.findall(r'<option\b([^>]*)>(.*?)</option\s*>', select[1], re.I | re.S)
        ids = []
        for attrs, label in options:
            value = re.search(r'\bvalue\s*=\s*["\'](\d+)["\']', attrs, re.I)
            if re.search(no_data, unescape(label).casefold()):
                continue
            if not value:
                raise ValueError(f'Unexpected parameter option: {unescape(label).strip()!r}')
            ids.append(value[1])
        if not options and re.search(r'<option\b', select[1], re.I):
            raise ValueError('Unrecognized parameter option format.')
        return list(dict.fromkeys(ids))
    # Accept explicit no-data messages only in the expected response container.
    if re.search(r'\bid\s*=\s*["\']select_parametros["\']', html, re.I):
        message = ' '.join(unescape(re.sub(r'<[^>]+>', ' ', html)).casefold().split())
        if re.search(no_data, message):
            return []
    raise ValueError('Parameter list not found. Response starts: ' + repr(html[:600]))


def validate_csv(payload, code, parameter_count, start, end):
    """Check the native export without changing any bytes; return timestamp count."""
    try:
        text = payload.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = payload.decode('latin-1')
    rows = csv.reader(io.StringIO(text))
    title = next(rows, [])
    if not title or not title[0].startswith('SNIRH - SISTEMA NACIONAL'):
        raise ValueError('Response is not a native SNIRH CSV.')
    stations = next((r for r in rows if r and r[0].strip() == 'DATA'), [])
    headers = next(rows, [])
    labels = [i for i in range(1, len(headers)) if headers[i].strip() and headers[i].strip() != 'FLAG']
    if not stations or len(labels) != parameter_count:
        raise ValueError(f'Expected {parameter_count} parameter columns; received {len(labels)}.')
    for i in labels:
        if i + 1 >= len(headers) or headers[i + 1].strip() != 'FLAG':
            raise ValueError('Missing quality flag column.')
        if i < len(stations) and stations[i].strip() and f'({code})' not in stations[i]:
            raise ValueError(f'Wrong station in export: {stations[i]!r}')
    timestamps = 0
    has_values = False
    footer = False
    notes_started = False
    for row in rows:
        if not row or not any(cell.strip() for cell in row):
            continue
        if row[0].startswith('Dados obtidos'):
            footer = True
            continue
        if not footer and re.match(r'^\([^()]+\)\s', row[0]):
            notes_started = True
            continue
        stamp = None
        for fmt in ('%d/%m/%Y %H:%M', '%d/%m/%Y %H:%M:%S', '%d/%m/%Y'):
            try:
                stamp = datetime.strptime(row[0].strip(), fmt).date()
                break
            except ValueError:
                continue
        if footer or notes_started or stamp is None or not start <= stamp <= end:
            raise ValueError(f'Unexpected CSV row or date: {row[0]!r}')
        if len(row) <= labels[-1] + 1:
            raise ValueError(f'Truncated CSV row: {row[0]}')
        timestamps += 1
        has_values |= any(row[i].strip() or row[i + 1].strip() for i in labels)
    if not footer:
        raise ValueError('Missing SNIRH export footer; possible incomplete download.')
    # Stateless exports can omit station labels even when the data are present.
    # The request uses exactly one UID; reject conflicting labels above.
    if timestamps and any(i >= len(stations) or not stations[i].strip() for i in labels):
        print('  WARNING: CSV omits station labels; identity relies on the requested UID.', flush=True)
    return timestamps if has_values else 0


def record_skip(log, station, reason, detail='', response_path=None):
    """Append immediately so the review log survives an interrupted run."""
    with log.open('a', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(['timestamp', 'uid', 'code', 'name', 'status',
                             'reason', 'detail', 'response_file'])
        writer.writerow([datetime.now().astimezone().isoformat(timespec='seconds'),
                         station['uid'], station['code'], station['name'],
                         station.get('status', ''), reason, detail,
                         str(response_path or '')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Run the three-station pilot from scratch')
    parser.add_argument('--refresh', action='store_true', help='Redownload existing station CSVs')
    args = parser.parse_args()
    stations = select_stations(INVENTORY, args.test)
    end = min(END, date.today())
    if end < START:
        raise ValueError('End date precedes start date.')

    # Separate test/full outputs and date ranges so old files cannot hide a new run.
    if args.test:
        group = 'test'
        print('TEST MODE: Alandroal -> Fronteira -> Albernoa', flush=True)
    else:
        column, value = STATION_FILTER
        group = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', value)
        print(f'FULL MODE: {column} = {value}', flush=True)
    output = OUTPUT / group / f'{START}_to_{end}'
    output.mkdir(parents=True, exist_ok=True)
    print(f'{len(stations)} stations | {START} to {end} inclusive', flush=True)
    print(f'Output: {output}', flush=True)
    skip_log = output / 'skipped_stations.csv'
    print(f'Skip log: {skip_log}', flush=True)
    if end < END:
        print(f'Final requested end date: {END}; later observations are not yet available.', flush=True)
    count = 0
    saved = no_data = skipped = rejected = 0

    with requests.Session() as session:
        session.headers.update({'User-Agent': 'SNIRH-academic-downloader/4.1', 'Referer': 'https://snirh.apambiente.pt/'})

        def request(method, url, **kwargs):
            nonlocal count
            if count:
                delay = random.randint(MIN_DELAY, MAX_DELAY)
                print(f'  Waiting {delay}s before next request...', flush=True)
                time.sleep(delay)
            count += 1
            print(f'  HTTP #{count}: {method} {url}', flush=True)
            response = session.request(method, url, timeout=TIMEOUT,
                                       allow_redirects=False, **kwargs)
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError(f'Unexpected HTTP {response.status_code}; no redirects followed.')
            return response.content

        network_selected = False
        for period_start, period_end in yearly_ranges(START, end):
            period_output = output / str(period_start.year)
            period_output.mkdir(parents=True, exist_ok=True)
            print(f'\nPeriod: {period_start} to {period_end}', flush=True)
            for station in stations:
                name, code, uid = (station[k] for k in ('name', 'code', 'uid'))
                filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', f'{name}_{code}')
                path = period_output / f'{filename}.csv'
                print(f'\nStation: {name} ({code}); UID {uid}', flush=True)
                if path.exists() and not (args.refresh or args.test):
                    print(f'  SKIP existing: {path}', flush=True)
                    record_skip(skip_log, station, 'existing_csv', str(path))
                    skipped += 1
                    continue
                if not network_selected:
                    network_uid = meteorological_uid(request('GET', HOME))
                    if 'PHPSESSID' not in session.cookies:
                        raise ValueError('SNIRH did not issue a PHPSESSID session cookie.')
                    request('POST', HOME, data={'f_redes_seleccao[]': network_uid, 'aplicar_filtro': 1})
                    if 'PHPSESSID' not in session.cookies:
                        raise ValueError('SNIRH session cookie missing after network selection.')
                    network_selected = True
                    print(f'  Meteorológica network selected (UID {network_uid}).', flush=True)
                period = f'{period_start} to {period_end}'
                params = {'sites': uid, 'tmin': period_start.strftime('%d/%m/%Y'),
                          'tmax': period_end.strftime('%d/%m/%Y')}
                response = request('GET', BASE + '_ajax_listaparscomdados.php',
                                   params=dict(params, sid=random.random()),
                                   headers={'X-Requested-With': 'XMLHttpRequest'})
                try:
                    html = response.decode('utf-8-sig')
                except UnicodeDecodeError:
                    html = response.decode('latin-1')
                ids = parameter_ids(html)
                print(f'  {len(ids)} parameters: {", ".join(ids)}', flush=True)
                expected_data = code in KNOWN_DATA and period_start <= KNOWN_DATA[code] <= period_end
                if not ids:
                    if expected_data:
                        reason = f'Empty parameter list for {period} despite known observations; check session selection.'
                        record_skip(skip_log, station, 'unexpected_no_parameters', reason)
                        raise ValueError(f'{name}: {reason}')
                    print('  NO DATA: empty parameter list. Continuing.', flush=True)
                    record_skip(skip_log, station, 'no_parameters',
                                f'Period {period}; empty parameter list; not proof of no observations.')
                    no_data += 1
                    continue
                payload = request('GET', BASE + 'paraCSV/dados_csv.php',
                                  params=dict(params, pars=','.join(ids), formato='csv'))
                try:
                    timestamps = validate_csv(payload, code, len(ids), period_start, period_end)
                except (ValueError, csv.Error) as exc:
                    # Preserve the unexpected response, never save it as station data.
                    diagnostic = period_output / '_rejected' / f'{filename}_{datetime.now():%Y%m%d_%H%M%S_%f}.bin'
                    diagnostic.parent.mkdir(exist_ok=True)
                    diagnostic.write_bytes(payload)
                    record_skip(skip_log, station, 'invalid_csv', f'Period {period}: {exc}', diagnostic)
                    # A server restriction is not a station-specific data problem.
                    message = payload.decode('latin-1', errors='replace')
                    if re.search(r'\b(?:too many requests|rate limit(?:ed| exceeded)?|access denied|403 forbidden|'
                                 r'429 too many requests|service unavailable|bad gateway|gateway timeout|'
                                 r'captcha|acesso negado)\b', message, re.I):
                        raise ValueError('Export response indicates a possible service or access restriction; see ' + str(diagnostic)) from exc
                    print(f'  SKIP invalid export: {exc}. Continuing.', flush=True)
                    print(f'  Rejected response: {diagnostic}', flush=True)
                    rejected += 1
                    continue
                if not timestamps:
                    detail = f'Period {period}; valid CSV, no observations.'
                    if expected_data:
                        detail += ' Unexpected: this station has known observations.'
                        record_skip(skip_log, station, 'unexpected_no_observations', detail)
                        print(f'  SKIP: {detail} Continuing.', flush=True)
                        rejected += 1
                    else:
                        print('  NO DATA: no observations. Continuing.', flush=True)
                        record_skip(skip_log, station, 'no_observations', detail)
                        no_data += 1
                    continue
                temp = path.with_suffix('.tmp')
                temp.write_bytes(payload)
                temp.replace(path)
                saved += 1
                print(f'  SAVED {path} | {timestamps} timestamps | {len(payload):,} bytes', flush=True)
    print(f'\nFinished: {saved} saved, {no_data} no data, {rejected} rejected, '
          f'{skipped} existing | {count} HTTP requests.', flush=True)
    if skip_log.exists():
        print(f'Skip log (includes earlier runs): {skip_log}', flush=True)
    if args.test and rejected:
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped by user. Completed CSVs remain intact.', flush=True)
        sys.exit(130)
    except (ValueError, OSError, requests.RequestException) as exc:
        print(f'\nSTOPPED: {exc}\nNo further requests will be sent. Completed CSVs remain intact.', flush=True)
        sys.exit(1)
