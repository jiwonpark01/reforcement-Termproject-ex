"""Recompute the main presentation counts with the Python standard library."""
import csv
from pathlib import Path
from statistics import mean, median


def read(name):
    with Path(__file__).with_name(name + '.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def counts(rows, *fields):
    return [sum(int(r[k]) for r in rows) for k in fields]


def paired(rows):
    result = {(r['seed'], r['pair']): r for r in rows}
    assert len(result) == len(rows)
    return result


laps = read('exp12-15-26')
for arm in ['A', 'C', 'baseline', 'final']:
    group = [r for r in laps if r['arm'] == arm]
    print(arm, len(group), '진입/허들 낙상/통과/완주/골', counts(group, 'entered', 'fell', 'passed', 'finished', 'goal'))
times = [paired([r for r in laps if r['arm'] == a and r['finished'] == '1']) for a in ('baseline','final')]
common = times[0].keys() & times[1].keys()
print('공통 완주', len(common), [round(mean(float(t[k]['lap_s']) for k in common), 2) for t in times])
conditions = read('exp22')
for model in 'ABCD':
    group = [r for r in conditions if r['model'] == model]
    assert len(paired(group)) == 25
    print(model, '진입/통과/낙상/완주', counts(group,'entered','passed','fall','finish'))
for row in read('exp24'):
    if row['metric'] in ('rear_ms','recovery_s','post_peak_deg_s','peak_force_N'):
        print(row['metric'], row['n'], row['B'], row['D'])
repeat = read('exp27')
for cohort in ('old','new','all'):
    pairs = []
    for arm in ('base','exp27'):
        group = [r for r in repeat if r['arm'] == arm and cohort in ('all',r['cohort'])]
        assert len(paired(group)) == (100 if cohort == 'all' else 50)
        entered = [r for r in group if r['entry']=='1']
        pairs.append(paired(entered))
        print(cohort, arm, '진입/낙상/통과/완주', counts(group,'entry','fall','passed','finish'),
              '접촉',counts(entered,'contact')[0], '중앙값(ms)',median(float(r['ms']) for r in entered))
    common = pairs[0].keys() & pairs[1].keys()
    print('공통 진입',len(common),'낙상',[sum(int(p[k]['fall']) for k in common) for p in pairs])
