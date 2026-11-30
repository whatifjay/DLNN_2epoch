"""Count unique stations per measurement header in downloaded SNIRH CSVs.

Run this file in VS Code, or: python snirh_header_counts.py
The output has measurement headers in row 1 and station counts in row 2.
Counts mean header presence, even when a measurement column is entirely empty.
Yearly, combined and test exports of the same station count only once.
Uses only Python's standard library; downloaded files are never modified.
"""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parent


def read_headers(path):
    """Return (station code, measurement names), or None for non-export CSVs."""
    for encoding in ('utf-8-sig', 'latin-1'):
        try:
            with path.open(encoding=encoding, newline='') as stream:
                rows = csv.reader(stream)
                title = next(rows, [])
                if not title or not title[0].startswith('SNIRH - SISTEMA NACIONAL'):
                    return None
                station_row = next((row for row in rows
                                    if row and row[0].strip() == 'DATA'), [])
                headers = next(rows, [])
            break
        except UnicodeDecodeError:
            if encoding == 'latin-1':
                raise

    codes = {code.upper() for cell in station_row[1:]
             for code in re.findall(r'\((\d+[A-Za-z]+/\d+[A-Za-z]+)\)', cell)}
    # Some SNIRH exports omit all station labels. The downloader retains the
    # code in the filename, for example ALANDROAL_21M_02UG.csv.
    filename_code = re.search(r'_(\d+[A-Za-z]+)_(\d+[A-Za-z]+)$', path.stem)
    if filename_code:
        codes.add(f'{filename_code[1]}/{filename_code[2]}'.upper())
    measurements = {cell.strip() for cell in headers[1:]
                    if cell.strip() and cell.strip() != 'FLAG'}
    if not station_row or len(codes) != 1 or not measurements:
        raise ValueError(f'{path}: missing headers or ambiguous station code.')
    return codes.pop(), measurements


def collect_headers(folder, output):
    """Union headers per station before counting, to avoid counting copies."""
    stations = {}
    scanned = skipped = 0
    for path in sorted(folder.rglob('*.csv')):
        if path.resolve() == output.resolve():
            continue
        result = read_headers(path)
        if result is None:
            skipped += 1
            continue
        code, headers = result
        stations.setdefault(code, set()).update(headers)
        scanned += 1
    if not stations:
        raise ValueError(f'No SNIRH station exports found in {folder}.')
    counts = Counter(header for headers in stations.values() for header in headers)
    return counts, len(stations), scanned, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=PROJECT / 'snirh_downloads_v4',
                        help='Folder to scan, including all subfolders')
    parser.add_argument('--output', type=Path,
                        default=PROJECT / 'snirh_header_station_counts.csv',
                        help='Summary CSV to create or update')
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f'Input folder does not exist: {args.input}')
    if args.output.exists():
        with args.output.open(encoding='utf-8-sig', newline='') as stream:
            title = next(csv.reader(stream), [])
        if title and title[0].startswith('SNIRH - SISTEMA NACIONAL'):
            parser.error('Output points to a downloaded station CSV. Choose another path.')

    counts, station_count, scanned, skipped = collect_headers(args.input, args.output)
    headers = sorted(counts, key=str.casefold)
    # UTF-8 BOM preserves Portuguese accents when the file is opened in Excel.
    with args.output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerow([counts[header] for header in headers])
    print(f'{scanned} station CSVs; {station_count} unique stations; '
          f'{len(headers)} measurement headers; {skipped} non-export CSVs skipped.')
    print('Counts describe header presence, including columns with no observations.')
    print(f'Saved: {args.output.resolve()}')


if __name__ == '__main__':
    main()
