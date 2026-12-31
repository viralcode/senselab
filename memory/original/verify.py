"""Independent score and interface consistency checks using only the packaged data."""
import json,csv,subprocess,sys
from pathlib import Path
def get(f):return json.loads(Path(f).read_text())
for split in ['arc','arc2']:
    answers=get('app/'+split+'-key.json')
    logs=get('data/'+split+'-final.json')
    submitted=get('results/'+split+'-submission.json')
    ui=get('app/'+split+'-scores.json')
    report=get('results/summary.json')[split]
    audits={r['id']:r for r in csv.DictReader(open('results/'+split+'-audit.csv'))}
    assert answers.keys()==logs.keys()==submitted.keys()==audits.keys()==ui.keys()
    for k,r in logs.items():
        assert ui[k]['grid']==submitted[k]==r['pred'][r['choices']['combined']]
        assert ui[k]['old']==r['pred'][r['choices']['baseline']]
        assert int(audits[k]['combined'])==(submitted[k]==answers[k])
    for tag,summary in report.items():
        rows=[k for k in answers if tag=='all' or audits[k]['overlap']=='0']
        for name,n in summary['solved'].items():
            got=sum(logs[k]['pred'].get(logs[k]['choices'].get(name,name))==answers[k] for k in rows)
            assert got==n,(split,tag,name,n,got)
        print(split,tag,len(rows),'verified all',len(summary['solved']),'methods')
    assert all(set(obj)=={'train','queries'} for obj in get('app/'+split+'.json').values())
example=json.loads(subprocess.check_output([sys.executable,'predict.py','sample.json']))
assert example['prediction']==example['neural']==[[[0,2],[2,2]]]
print('Fresh sample solved by both paths.')
