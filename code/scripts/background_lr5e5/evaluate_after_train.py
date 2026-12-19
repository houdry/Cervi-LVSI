import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
import evaluate_external_reference as reference

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
DIR=OUT/'external_readout'
COHORTS=('EVC1','EVC2','EVC3','PVC')
EXPECTED=dict(zip(COHORTS,(115,70,149,164)))
NODES=(3,5,8,10,12,15,20,25,30)
CHECKPOINTS=tuple((f'ep{n:02d}',f'ckpt_ep{n}.pth',n) for n in NODES)+(
 ('best','segcls_b2_all_image_best.pth',None), ('last','segcls_b2_all_image_last.pth',30))
FIELDS=('cohort','case','lvsi','modality','jpg_stem')
MOD_RANK={m:i for i,m in enumerate(('T2','DWI','CE'))}
sys.path.insert(0,str(OUT/'source_overlay'))
from train_segformer_cls_lvsi import binary_auc_score

def scope(rows):
    h=hashlib.sha256()
    patients=set()
    for r in rows:
        h.update(('\t'.join(map(str,r))+'\n').encode())
        patients.add(r[:2])
    if (len(rows)!=60948 or Counter(c for c,_ in patients)!=EXPECTED
            or h.hexdigest()!=(OUT/'external_scope.sha256').read_text().strip()):
        raise RuntimeError('External scope does not match the historical ordered slice list')

def mid32(path):
    groups=defaultdict(lambda:defaultdict(list))
    labels={}
    identities=[]
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            identity=tuple(r[k] for k in FIELDS)
            identities.append(identity)
            co,case,y,m,stem=identity
            key=(co,case)
            score=float(r['probability'])
            assert np.isfinite(score) and labels.setdefault(key,int(y))==int(y)
            i=int(re.search(r'_slice(\d+)$',stem)[1])
            groups[key][m].append((i,score))
    scope(identities)
    scores={m:defaultdict(list) for m in ('mid32_center_mean','mid32_center_top3_mean')}
    short=Counter()
    for key, modalities in groups.items():
        centered=[]
        for m, values in modalities.items():
            values.sort()
            assert len({i for i,_ in values})==len(values)
            n=len(values)
            centered.extend((Fraction(abs(2*k+1-n),2*n),MOD_RANK[m],i,p)
                for k,(i,p) in enumerate(values))
        probabilities=[t[-1] for t in sorted(centered)[:32]]
        if len(probabilities)<32: short[key[0]]+=1
        scores['mid32_center_mean'][key[0]].append((labels[key],np.mean(probabilities)))
        scores['mid32_center_top3_mean'][key[0]].append((labels[key],np.mean(sorted(probabilities,reverse=True)[:3])))
    auc={}
    for method, cohorts in scores.items():
        auc[method]={}
        for co, yp in cohorts.items():
            assert len(yp)==EXPECTED[co]
            y,p=map(np.asarray,zip(*yp))
            auc[method][co]=binary_auc_score(y,p)
    return auc,short

def main():
    if sys.argv[1:]==['--check']:
        path=next(Path('/tmp/ep03_probe/ep03').rglob('ep03_slice_predictions_PRIVATE.csv'))
        auc,short=mid32(path)
        assert all(np.isfinite(x) for v in auc.values() for x in v.values())
        print('EVALUATOR_CHECK_OK 498 patients 60948 slices', 'mid32 short',dict(short),flush=True)
        return
    ckpts=OUT/'checkpoints'
    meta=OUT/'checkpoints/segcls_b2_all_image_metrics.csv'
    with meta.open(newline='') as f:
        assert [int(x['epoch']) for x in csv.DictReader(f)]==list(range(1,31))
    assert not DIR.exists()
    hashes={name:reference.sha(ckpts/name) for _,name,_ in CHECKPOINTS}
    with (ckpts/'SHA256SUMS.txt').open('x') as f:
        f.writelines(f'{digest}  {name}\n' for name,digest in hashes.items())
    loader=reference.DataLoader
    def checked(dataset,*args,**kwargs):
        scope(dataset.rows)
        print('EXTERNAL_INPUT_MATCH 498 patients 60948 slices',flush=True)
        return loader(dataset,*args,**kwargs)
    reference.DataLoader=checked
    reference.CHECKPOINTS=CHECKPOINTS
    sys.argv=[reference.__file__,str(ROOT)]
    reference.main()
    with (DIR/'AUC_trajectory.csv').open(newline='') as f:
        raw={(r['checkpoint'],r['aggregation'],r['cohort']):r for r in csv.DictReader(f)}
    columns=['checkpoint','epoch','source_file','sha256','aggregation',*COHORTS,'equal_cohort_mean',
             *('fallback_'+c for c in COHORTS),*('short_of_32_'+c for c in COHORTS)]
    tmp=DIR/'AUC_summary.csv.tmp'
    with tmp.open('x',newline='') as f:
        w=csv.writer(f); w.writerow(columns)
        for tag,name,_ in CHECKPOINTS:
            extra,short=mid32(DIR/(tag+'_slice_predictions_PRIVATE.csv'))
            epoch=int(raw[tag,'top32_all','EVC1']['epoch'])
            for method in ('top32_all','top32_teacher_fg_or_all',*extra):
                if method in extra:
                    values=[extra[method][c] for c in COHORTS]
                    fallback=[0]*4; short_counts=[short[c] for c in COHORTS]
                else:
                    rr=[raw[tag,method,c] for c in COHORTS]
                    assert all(int(r['n_patients'])==EXPECTED[c] for c,r in zip(COHORTS,rr))
                    values=[float(r['auc']) for r in rr]
                    fallback=[int(r['n_fallback_patients']) for r in rr]; short_counts=['']*4
                assert np.isfinite(values).all()
                w.writerow([tag,epoch,name,hashes[name],method,*values,sum(values)/4,*fallback,*short_counts])
    tmp.replace(DIR/'AUC_summary.csv')
    print('EXTERNAL_COMPLETE 44 summary rows',flush=True)

if __name__=='__main__':
    main()
