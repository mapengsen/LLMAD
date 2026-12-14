#!/usr/bin/env python3
"""Freeze random90 +27,000, historical LLM+100 hyperparameters and two queues."""
import argparse
from collections import Counter
import csv
import json
import random
import re
import zipfile
import xml.etree.ElementTree as ET
from comparison_27000_common import *

def nt_headers():
    book=ROOT/'llm-enhanced-DNA.xlsx'; ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(book) as z:
        shared=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        wb=ET.fromstring(z.read('xl/workbook.xml'))
        rels={e.attrib['Id']:e.attrib['Target'] for e in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        out={}
        names=dict(zip(TASKS,('enhancer','promoter all','H2AFZ','H3K4me1','splice donor')))
        for task,name in names.items():
            sheet=next(s for s in wb.find('s:sheets',ns) if s.attrib['name']==name)
            rid=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            path=rels[rid]; path=path.lstrip('/') if path.startswith('/') else 'xl/'+path
            xml=ET.fromstring(z.read(path)); cell=xml.find(".//s:c[@r='E3']",ns)
            value=cell.find('s:v',ns).text
            value=shared[int(value)] if cell.attrib.get('t')=='s' else value
            match=re.search(r'([\d.]+e-\d+)[，,]\s*(\d+)', value, re.I)
            if not match: raise ValueError(f'Cannot parse NT-v2 header: {value}')
            out[task]=dict(learning_rate=float(match[1]),batch_size=int(match[2]),precision='fp32',
                source=str(book),source_sha256=digest(book),source_cell=f'{name}!E3',source_value=value,
                provenance='User workbook recorded LLM+100 best pair; not a reconstructed complete grid')
        return out

def prepare(output, smoke=False):
    output=Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output/'experiment.json').exists(): raise FileExistsError('Experiment already prepared')
    old_path=ROOT/'outputs/generator_scope_comparison_cv10_20260915/experiment.json'
    old=json.loads(old_path.read_text())
    grid_path=ROOT/'outputs/fixed_cv10_fourfold_grid_20260913/best_results.csv'
    with grid_path.open() as f: grid=list(csv.DictReader(f))
    hp={'ntv2':nt_headers()}
    hp['dnabert2']={}
    for task in TASKS:
        path=ROOT/f'outputs/dnabert2_llm_quantity_grid_fp32_20260906/best/{task}/n100/best_result.json'
        d=json.loads(path.read_text()); assert d['search_finished']
        hp['dnabert2'][task]=dict(learning_rate=float(d['learning_rate']),
            batch_size=int(d['batch_size']),precision=d['precision'])
        hp['dnabert2'][task].update(source=str(path),source_sha256=digest(path),selection=d['selection_metric'])
    for model in ('enformer','alphagenome'):
        hp[model]={}
        for task in TASKS:
            d=next(r for r in grid if r['model']==model and r['task']==task and r['method']=='LLM+100')
            assert d['status']=='completed' and d['provisional']=='False'
            hp[model][task]=dict(learning_rate=float(d['learning_rate']),batch_size=int(d['batch_size']),
                precision='bf16',source=str(grid_path),source_sha256=digest(grid_path),source_row=d)
    config=dict(version=1,seed=42,total_folds=10,selected_fold_numbers=list(FOLDS),smoke=smoke,
        gradient_accumulation_steps=1,save_checkpoints=False,full_parameter_finetuning=True,
        real_references=old['real_references'],split_manifests=old['split_manifests'],
        clean_folds={},synthetic_sources={},hyperparameters=hp,evoaug=EVO,
        generator_source_manifest=dict(path=str(old_path),sha256=digest(old_path)),
        protocol=dict(generator_scope='random90 shared',sampled_rows=27000,per_label=13500,
            sequence_filter='exact DNA only, no reverse complement filtering',
            limitation='Random90 generator training is independent of downstream folds; indirect validation exposure remains.',
            train='existing cleaned real fold plus fixed synthetic sample; no resplitting',
            evaluation_padding='EvoAug: deterministic random 20-bp suffix fixed per split, shared across epochs',
            evaluation='validation selects RAM weights; test only after final selection'))
    for task in TASKS:
        ref=old['real_references'][task]; base=Path(ref['path'])
        for name,sha in ref['sha256'].items(): checked(base/name,sha)
        real=read_rows(base/'real_kfold_pool.csv',LENGTHS[task]); test=read_rows(base/'test.csv',LENGTHS[task])
        r=old['split_manifests'][task]
        splits=json.loads(checked(r['path'],r['sha256']).read_text())['folds']
        config['clean_folds'][task]={}
        for fold in FOLDS:
            split=splits[str(fold)]; forbidden={real[i][0] for i in split['validation_indices']}|{s for s,y in test}
            clean=[i for i in split['train_indices'] if real[i][0] not in forbidden]
            assert clean==old['clean_folds'][task][str(fold)]['train_indices']
            config['clean_folds'][task][str(fold)]=dict(train_indices=clean,validation_indices=split['validation_indices'])
        forbidden={s for s,y in real}|{s for s,y in test}
        for method in METHODS[:3]:
            directory=old_path.parent/'generators/random90'/method/task/'shared'
            result=json.loads((directory/'result.json').read_text()); source=result['candidates']
            rows=read_rows(checked(source['path'],source['sha256']),LENGTHS[task])
            seen=set(); eligible={0:[],1:[]}
            for i,(s,y) in enumerate(rows):
                if s not in forbidden and s not in seen:
                    eligible[y].append(i); seen.add(s)
            rng=random.Random(42)
            chosen=[i for y in (0,1) for i in rng.sample(eligible[y],13500)]
            rng.shuffle(chosen)
            destination=output/'data'/method/task/'synthetic_27000.csv'
            destination.parent.mkdir(parents=True,exist_ok=True)
            with destination.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['sequence','label']);w.writerows(rows[i] for i in chosen)
            config['synthetic_sources'][f'{method}/{task}']=dict(path=str(destination),sha256=digest(destination),
                candidates=source,generator_result_sha256=digest(directory/'result.json'),selection_seed=42,
                candidate_rows=len(rows),eligible_per_label={k:len(v) for k,v in eligible.items()},
                sampled_indices=chosen,rows=27000,label_counts={'0':13500,'1':13500})
    fixed=json.loads((ROOT/'outputs/fixed_cv10_fourfold_grid_20260913/experiment.json').read_text())
    config['model_paths']=fixed['model_paths']
    config['model_paths']['ntv2']=str(ROOT/'compared_models/models/nucleotide-transformer/weights/nucleotide-transformer-v2-500m-multi-species')
    config['enformer_repo']=fixed['enformer_repo']
    jobs=[]
    for slot in range(2):
        for method in METHODS:
            for task in TASKS:
                for queue_id in (1,2):
                    order=MODELS if queue_id==1 else MODELS[2:]+MODELS[:2]
                    for model in order:
                        fold=((1,6) if queue_id==1 else (2,9))[slot]
                        h=hp[model][task]
                        jobs.append(dict(id=f'{model}/{method}/{task}/fold_{fold}',model=model,method=method,
                            task=task,fold=fold,queue_id=queue_id,hp_id='historical_llm100_best' if method!='EvoAug' else 'paper_ITD',
                            learning_rate=1e-3 if method=='EvoAug' else h['learning_rate'],
                            batch_size=h['batch_size'],precision=h['precision'],gradient_accumulation_steps=1,num_devices=1))
    assert len(jobs)==320 and Counter(j['queue_id'] for j in jobs)=={1:160,2:160}
    config['jobs']=jobs
    scripts=ROOT/'compared_models/scripts'
    names=['comparison_27000_common.py','prepare_comparison_27000.py','train_comparison_27000_torch.py',
        'train_comparison_27000_alphagenome.py','run_comparison_27000.py','run_fixed_cv10_grid.py',
        'train_comparison_100_cv4.py','run_comparison_100_cv4.py','train_enformer_nt_gb_onefold.py',
        'train_alphagenome_nt_kfold_ppu.py']
    files=[scripts/name for name in names]+[ROOT/'compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py']
    files += [scripts/'bash'/f'run_comparison_27000_queue_{q}.bash' for q in (1,2)]
    config['code_sha256']={str(p):digest(p) for p in files}
    write_json(output/'experiment.json',config)
    write_json(output/'hyperparameters.json',hp)
    print(json.dumps(dict(output=str(output),jobs=320,queues={'1':160,'2':160},smoke=smoke)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();prepare(a.output_root,a.smoke)
