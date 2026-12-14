"""Author-year citations (Springer Nature basic / name-year style required by IJMLC).
[@a; @b] -> "(Author 2017; Author and Other 2018)"; a single citation directly preceded by its own author label
("Lipton et al. [@lipton]") becomes narrative: "Lipton et al. (2018)". Reference list sorted by first author, year."""
import re
from refs_springer import REFS
OVERRIDE = {'aiact': 'European Parliament and Council of the European Union'}
INIT = re.compile(r"^[A-ZÀ-Ý][A-ZÀ-Ý\-]*$")

def _authors(k):
    a = re.match(r'^(.*?) \((\d{4})\)', REFS[k]).group(1).replace(' (eds)', '')
    if k in OVERRIDE: return [OVERRIDE[k]], False
    etal = a.endswith(' et al'); a = a[:-6].rstrip(',') if etal else a
    sur = []
    for p in a.split(', '):
        w = p.split()
        while len(w) > 1 and INIT.match(w[-1]): w = w[:-1]
        sur.append(' '.join(w))
    return sur, etal

def year(k): return re.match(r'^.*? \((\d{4})\)', REFS[k]).group(1)

def label(k):
    s, etal = _authors(k)
    if etal or len(s) >= 3: return f'{s[0]} et al.'
    return s[0] if len(s) == 1 else f'{s[0]} and {s[1]}'

def _sortkey(k):
    s, _ = _authors(k)
    strip = lambda x: x.lower().replace('ï', 'i').replace('ž', 'z').replace('š', 's').replace("'", '')
    return (strip(s[0]), len(s) if len(s) < 3 else 3, [strip(x) for x in s[1:]], year(k))

def suffixes(keys):
    """'a', 'b' for identical label-year pairs, in reference-list order."""
    out, seen = {}, {}
    for k in sorted(keys, key=_sortkey):
        seen.setdefault((label(k), year(k)), []).append(k)
    for ks in seen.values():
        for i, k in enumerate(ks): out[k] = 'abcdefgh'[i] if len(ks) > 1 else ''
    return out

PAT = re.compile(r'\[(@[\w]+(?:;\s*@[\w]+)*)\]')

def convert_md(md):
    keys = []
    for g in PAT.findall(md):
        for k in re.findall(r'@(\w+)', g):
            if k in REFS and k not in keys: keys.append(k)
    suf = suffixes(keys)
    yr = lambda k: year(k) + suf[k]
    def rep(m):
        ks = [k for k in re.findall(r'@(\w+)', m.group(1)) if k in REFS]
        before = md[max(0, m.start() - 80):m.start()].rstrip()
        if len(ks) == 1 and before.endswith(label(ks[0])):
            return f'({yr(ks[0])})'
        return '(' + '; '.join(f'{label(k)} {yr(k)}' for k in ks) + ')'
    out = PAT.sub(rep, md)
    return out, sorted(keys, key=_sortkey), suf

def ref_text(k, suf):
    return re.sub(r'^(.*? \()(\d{4})(\))', lambda m: m.group(1) + m.group(2) + suf.get(k, '') + m.group(3), REFS[k], count=1)

def reflist_md(keys, suf):
    return '\n\n'.join(ref_text(k, suf) for k in keys)
