import csv
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/a2_inputs'
OUT=ROOT/'data/source_entry_preflight_v1'
SOURCE=ROOT/'source'
MODES={'T2':'sagt2','DWI':'axdwi','CE':'sag_c'}
EXPECTED={'T2':(16985,5865),'DWI':(52889,5954),'CE':(24952,7425)}
os.umask(0o077)


def make_xls(out, mapped):
    import xlrd
    with tempfile.TemporaryDirectory(prefix='lvsi_biff_') as tmp:
        temp=Path(tmp)
        csv_path=temp/'Sheet1.csv'
        with csv_path.open('w',newline='') as handle:
            table=csv.writer(handle)
            table.writerow(['ID',*[f'Unused{i}' for i in range(1,8)],'LVSI'])
            for alias,label in mapped.items():
                table.writerow([alias,*(['']*7),label])
        subprocess.run(['soffice','-env:UserInstallation='+(temp/'profile').as_uri(),'--headless','--infilter=Text - txt - csv (StarCalc):44,34,76,1','--convert-to','xls:MS Excel 97','--outdir',str(temp),str(csv_path)],check=True,capture_output=True,timeout=45)
        file=temp/'Sheet1.xls'
        book=xlrd.open_workbook(str(file))
        sheet=book.sheet_by_name('Sheet1')
        selected={int(float(sheet.cell_value(i,0))):int(float(sheet.cell_value(i,8))) for i in range(1,sheet.nrows)}
        assert sheet.nrows==len(mapped)+1 and selected==mapped
        out.write_bytes(file.read_bytes())


def prepare_classification(out):
    sys.path.insert(0,str(SOURCE/'Cervi-LVSI'))
    from train_segformer_cls_lvsi import load_lvsi_slice_samples,stratified_split
    labels=json.loads((DATA/'TC_labels_PRIVATE.json').read_bytes())
    aliases={pid:i for i,pid in enumerate(sorted(labels,key=int),1)}
    assert len(aliases)==388 and set(labels.values())=={0,1}
    (out/'TC_alias_to_patient_PRIVATE.json').write_text(json.dumps({v:k for k,v in aliases.items()}))
    xls=out/'TC_labels_PRIVATE.xls'
    make_xls(xls,{alias:labels[pid] for pid,alias in aliases.items()})
    summary={}
    for m,seq in MODES.items():
        img,gt=(out/'classification'/m/k for k in ('JPEGImages','SegmentationClass'))
        img.mkdir(parents=True); gt.mkdir()
        exp={}
        with (DATA/f'TC_{m}_manifest_PRIVATE.jsonl').open() as f:
            for line in f:
                row=json.loads(line)
                if 'classification' not in row['views']: continue
                pid=str(row['patient_id']); alias=aliases[pid]
                stem=f'{alias:06d}_{seq}_{row["stem"]}'
                assert stem not in exp
                (img/(stem+'.jpg')).symlink_to(row['image_path'])
                (gt/(stem+'.png')).symlink_to(row['mask_path'])
                exp[stem]=(alias,labels[pid],row['image_sha256'])
        assert len(exp)==EXPECTED[m][0]
        samples,_=load_lvsi_slice_samples(str(img),str(gt),str(xls),'Sheet1',0,8,r'^([0-9]+)_',seq)
        assert len(samples)==len(exp) and {x.image_id for x in samples}==set(exp)
        assert all((int(x.patient_id),int(x.label))==exp[x.image_id][:2] for x in samples)
        a,b=stratified_split(samples,.2,42)
        akeys={x.image_id for x in a}; bkeys={x.image_id for x in b}
        assert not akeys&bkeys and akeys|bkeys==set(exp)
        p=[{x.patient_id for x in subset} for subset in (a,b)]
        summary[m]={'train_slices':len(a),'val_slices':len(b),'train_patients':len(p[0]),'val_patients':len(p[1]),'shared_patients':len(p[0]&p[1]),'overlap_image_file_sha':len({exp[k][2] for k in akeys}&{exp[k][2] for k in bkeys})}
        (out/f'classification_{m}_split_PRIVATE.json').write_text(json.dumps({'train':[x.image_id for x in a],'val':[x.image_id for x in b]}))
        print('CLASS_SOURCE_LOADER_AND_SPLIT',m,summary[m],flush=True)
    return summary


def prepare_segmentation(out):
    summary={}
    entry=SOURCE/'HUA-Seg/voc_annotation.py'
    script='import numpy as np,runpy,sys; np.int=int; runpy.run_path(sys.argv[1],run_name="__main__")'
    for m in MODES:
        work=out/'segmentation'/m
        v=work/'VOCdevkit/VOC2007'
        lists=v/'ImageSets/Segmentation'
        lists.mkdir(parents=True)
        prepared=DATA/'segmentation/TC'/m/'VOCdevkit/VOC2007'
        for name in ('JPEGImages','SegmentationClass'):
            (v/name).symlink_to(prepared/name,target_is_directory=True)
        with (out/f'voc_{m}.log').open('w') as log:
            subprocess.run([sys.executable,'-B','-c',script,str(entry)],cwd=work,stdout=log,stderr=subprocess.STDOUT,check=True)
        a,b,c=[(lists/(n+'.txt')).read_text().splitlines() for n in ('train','val','test')]
        assert len(a)+len(b)+len(c)==EXPECTED[m][1]
        assert len(a)==len(set(a)) and len(b)==len(set(b)) and not set(a)&set(b) and not c
        assert all((v/'JPEGImages'/(s+'.jpg')).is_file() for s in a+b)
        summary[m]={'train_slices':len(a),'val_slices':len(b),'internal_test_slices':len(c),'listing_sha256':{n:hashlib.sha256((lists/(n+'.txt')).read_bytes()).hexdigest() for n in ('train','val','test')}}
        print('SEG_SOURCE_VOC_SPLIT',m,len(a),len(b),len(c),flush=True)
    return summary


def main():
    OUT.mkdir(exist_ok=False)
    result={'classification':prepare_classification(OUT),'segmentation':prepare_segmentation(OUT),'optimizer_updates':0,'scope':'TC source loader and split only; IVC labels untouched'}
    (OUT/'preflight_summary.json').write_text(json.dumps(result,indent=2)+chr(10))
    print('PREFLIGHT_INPUTS_OK',flush=True)


if __name__=='__main__':
    main()
