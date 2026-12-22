import sys

filepath = sys.argv[1] if len(sys.argv) > 1 else 'run_comprehensive_tests.py'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

replacements = {
    '\u2713': '[OK]',
    '\u2717': '[FAIL]',
    '\u2714': '[OK]',
    '\u2718': '[FAIL]',
    '\u2192': '->',
    '\u2190': '<-',
    '\u2014': '-',
    '\u2013': '-',
    '\u2018': "'",
    '\u2019': "'",
    '\u201c': '"',
    '\u201d': '"',
    '\u2026': '...',
    '\u3001': ', ',
    '\u25cf': '*',
    '\u25b6': '>',
    '\u25bc': 'v',
    '\u2605': '*',
    '\u2606': '*',
    '\u2660': '*',
    '\u2663': '*',
    '\u2665': '*',
    '\u2666': '*',
}

for old, new in replacements.items():
    content = content.replace(old, new)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print(f'Done fixing unicode in {filepath}')
