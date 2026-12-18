"""Extract clean traditional-script lines from FineWeb-2 und_Mong + local corpora."""
import collections, random, re, unicodedata
import pyarrow.parquet as pq
random.seed(0)
# vertical / full-width presentation forms -> plain equivalents
NORM = str.maketrans({'\uFF01': '!', '\uFF1F': '?', '\uFF08': '(', '\uFF09': ')', '\uFF1A': ':',
    '\uFE35': '(', '\uFE36': ')', '\uFE3D': '《', '\uFE3E': '》', '\uFE3F': '〈', '\uFE40': '〉',
    '\uFE14': ';', '\uFE15': '!', '\uFE16': '?', '\uFE31': '—', '\u2013': '-', '\uFF0D': '-',
    '\u3010': '【', '\u3011': '】', '\u3014': '(', '\u3015': ')', '\u2048': '?!', '\uFF5C': '|'})
ALLOWED = set(chr(c) for c in range(0x1800, 0x18B0)) | set(' 0123456789!?()[]:;.,-—"\'«»《》〈〉【】\u202F…·')
MONG = re.compile('[᠀-᢯]')
lines = set()
t = pq.read_table('data/fineweb2/data/und_Mong/train/000_00000.parquet', columns=['text'])
for doc in t.column('text').to_pylist():
    for ln in re.split(r'\n+|(?<=[᠃?!])\s+', doc):
        ln = re.sub(r'\s+', ' ', unicodedata.normalize('NFC', ln).translate(NORM)).strip()
        if not (6 <= len(ln) <= 90):
            continue
        m = len(MONG.findall(ln))
        if m >= 0.85 * len(ln.replace(' ', '')) and ' ' in ln:
            lines.add(ln)
for f in ['data/lyrics_script.txt', 'data/prose_script.txt']:
    for ln in open(f):
        ln = ln.strip()
        ln = ln.translate(NORM)
        if 6 <= len(ln) <= 90: lines.add(ln)
lines = sorted(lines); random.shuffle(lines)
cnt = collections.Counter(c for ln in lines for c in ln)
charset = sorted(c for c, n in cnt.items() if n >= 30 and c in ALLOWED)
keep = set(charset)
lines = [ln for ln in lines if set(ln) <= keep]
n_val = 3000
open('data/ocr_val.txt', 'w').write('\n'.join(lines[:n_val]) + '\n')
open('data/ocr_train.txt', 'w').write('\n'.join(lines[n_val:]) + '\n')
open('ocr/charset.txt', 'w').write(''.join(charset))
print(len(lines), 'lines;', len(charset), 'chars:', ' '.join(f'{ord(c):04X}' for c in charset if ord(c) > 0x7f)[:900])
