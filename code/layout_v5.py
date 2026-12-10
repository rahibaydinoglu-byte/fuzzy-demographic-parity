"""Page layout of the wide tables (review item A9): transposes or splits generated markdown tables so that they fit the
text width of the Springer template. Run after tables_v3.py, tables_v4.py, recent_tables.py and r8_tables.py.
Reads paper_v4/tables/{stats,recent,recent_val,share}.md and writes {stats_t,recent_t,recent_val_t,share_t}.md.
No number is changed; cells are only rearranged."""
import os, re
D = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
def read(name):
    rows = [l for l in open(f'{D}/{name}.md').read().strip().split('\n') if l.startswith('|')]
    def cells(line):
        out, cur, math = [], '', False
        for ch in line.strip().strip('|'):
            if ch == '$': math = not math
            if ch == '|' and not math: out.append(cur.strip()); cur = ''
            else: cur += ch
        return out + [cur.strip()]
    return cells(rows[0]), [cells(r) for r in rows[2:]]
def write(name, head, body):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(r) + ' |' for r in body]
    open(f'{D}/{name}.md', 'w').write('\n'.join(out) + '\n')
def split_ci(c):
    m = re.match(r'^(\S+) (\[.*\])$', c); return (m.group(1), m.group(2)) if m else (c, '')

# Table 3: rows = statistics, columns = competitors
h, b = read('stats')
comp = [r[0] for r in b]
lines = [('**Test-front HV:** Δ', lambda r: split_ci(r[1])[0]), ('90% CI', lambda r: split_ci(r[1])[1]), ('wins/8', lambda r: r[2]),
         ('$p_{Holm}$', lambda r: r[3]), ('**Validation-selected HV:** Δ', lambda r: split_ci(r[4])[0]), ('90% CI', lambda r: split_ci(r[4])[1]),
         ('$p_{Holm}$', lambda r: r[5]), ('**Accuracy at** $\\epsilon = 0.05$**:** Δ', lambda r: split_ci(r[6])[0]),
         ('90% CI', lambda r: split_ci(r[6])[1]), ('$p_{Holm}$', lambda r: r[7])]
write('stats_t', ['**FairTSK vs.**'] + [f'**{c}**' for c in comp], [[lab] + [f(r) for r in b] for lab, f in lines])

# Table 4 and its validation-front version: rows = datasets and summary statistics, columns = methods
for src, dst in [('recent', 'recent_t'), ('recent_val', 'recent_val_t')]:
    h, b = read(src)
    meth = [r[0] for r in b]
    rows = [[h[j]] + [r[j] for r in b] for j in range(1, 10)]                       # 8 datasets + mean rank
    rows.append(['**Δ HV** (FairTSK minus method)'] + [r[10].split(',')[0] for r in b])
    rows.append(['wins/8 ($p_{Holm}$)'] + [('—' if r[10] == '—' else r[10].split(', ', 1)[1]) for r in b])
    rows.append(['**Adult, *young*:** HV'] + [r[11] for r in b])
    rows.append(['Δ HV ($p_{Holm}$)'] + [r[12] for r in b])
    write(dst, ['**Dataset**'] + [f'**{m}**' for m in meth], rows)

# Table 10: one column per number (T = total penalty, S = share penalty)
h, b = read('share')
rows = []
for r in b:
    p = [x.split(' / ') for x in r[1:]]
    rows.append([r[0], p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1], p[4][0], p[4][1], p[5][0], p[5][1]])
write('share_t', ['**Dataset**', '**HV T**', '**HV S**', '**HV val. T**', '**HV val. S**', '**acc T**', '**FDP T**', '**acc S**', '**FDP S**',
                  '$C$ **T**', '$C$ **S**', '**max share T**', '**max share S**'], rows)
print('layout tables written')
