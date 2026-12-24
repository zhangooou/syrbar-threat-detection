"""Offline inference on a CSV with one of url or events."""
import argparse
import csv
from pathlib import Path
import re
import torch
from detectors import encode, load, score


def parse(text, kind):
    if not text or not text.strip():
        raise ValueError('Blank input')
    if kind == 'url':
        return text
    tokens = re.split(r'[\s,]+', text.strip().strip('[]').strip())
    tokens = [token.strip("'\"") for token in tokens]
    if not all(re.fullmatch(r'E[0-9]+', t) for t in tokens):
        raise ValueError('Expected event IDs such as E5 E22 E9')
    return tokens


def predict(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError('Choose a separate output file')
    with source.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        options = {'url','events'}.intersection(fields)
        if len(options) != 1 or len(set(fields)) != len(fields) or {'score','alert'}.intersection(fields):
            raise ValueError('Expected unique headers and exactly one input column: url or events. Reserve score and alert.')
        kind = options.pop()
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('Inconsistent CSV width')
    net, state = load(kind)
    for offset in range(0, len(rows), 256):
        batch = rows[offset:offset+256]
        parsed = [parse(row[kind], kind) for row in batch]
        ids = encode(parsed, state['vocab'], state['length'])
        for row, value in zip(batch, score(net, ids)):
            row.update(score=float(value), alert=int(float(value) >= state['threshold']))
    with destination.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fields + ['score','alert'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'{kind}: {len(rows)} rows -> {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    predict(args.input, args.output)
