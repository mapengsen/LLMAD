#!/usr/bin/env python3
"""Copy of train_comparison_27000_torch.py for the RC / mutation arms (conventional_aug_common.py).

Only changes: load_job and the online augmentation of the training rows come from conventional_aug_common;
the result records the augmentation. Optimiser, scheduler, selection and evaluation are unchanged."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import time
import traceback
from comparison_27000_common import *
from conventional_aug_common import load_job, augmentation_for, AUGMENTATION

def run(manifest, job_id):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from train_comparison_100_cv4 import load_evo, cpu_state, audit_model, enformer_loader
    import train_enformer_nt_gb_onefold as core
    c,j,train,valid,test,synthetic,audit=load_job(manifest,job_id)
    assert j['model'] in MODELS[:3] and int(os.environ.get('WORLD_SIZE','1'))==1
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Exactly one visible GPU is required')
    torch.cuda.set_device(0);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if j['precision']=='bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 required, unavailable')
    directory=Path(manifest).parent/'runs'/job_id;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'result.json').exists(): raise FileExistsError('Completed result exists')
    write_json(directory/'data_audit.json',audit)
    write_json(directory/'job_config.json',dict(job=j,experiment_sha256=digest(manifest),evoaug=c['evoaug']))
    evo=load_evo();evo.set_global_seed(42);started=time.time()
    device=torch.device('cuda',0);is_evo=j['method']=='EvoAug'
    if j['model']=='enformer':
        module=core.ensure_enformer_modules(Path(c['enformer_repo']))
        backbone=module.from_pretrained(c['model_paths']['enformer'],use_tf_gamma=False,local_files_only=True)
        model=core.EnformerClassifier(backbone,2).float().to(device)
        tokenizer=None
    else:
        path=Path(c['model_paths'][j['model']])
        if j['model']=='dnabert2':
            tokenizer=evo.load_tokenizer(path);model=evo.load_model(path).float().to(device)
        else:
            import transformers
            import torch.utils.checkpoint
            from functools import partial
            tokenizer=transformers.AutoTokenizer.from_pretrained(str(path),trust_remote_code=True,
                local_files_only=True,model_max_length=2048,padding_side='right')
            model=transformers.AutoModelForSequenceClassification.from_pretrained(str(path),num_labels=2,
                problem_type='single_label_classification',trust_remote_code=True,local_files_only=True).float().to(device)
            # Activation recomputation saves memory without gradient accumulation or files.
            torch.utils.checkpoint.checkpoint=partial(torch.utils.checkpoint.checkpoint,use_reentrant=False)
            model.esm.encoder.gradient_checkpointing=True
            assert sum(p.numel() for p in model.parameters())==494135763
    for p in model.parameters():p.requires_grad_(True)
    audit_model(model,j['precision'],directory)

    def loader(rows,shuffle=False,augmentation=None,eval_mode=False):
        job=dict(j,batch_size=min(16,j['batch_size'])) if eval_mode else j
        if j['model']=='enformer':
            return enformer_loader(core,rows,job,c,shuffle=shuffle,augmentation=augmentation)
        ds=evo.RawSequenceDataset([s for s,y in rows],np.asarray([y for s,y in rows]),augmentation)
        generator=torch.Generator().manual_seed(42)
        return DataLoader(ds,batch_size=job['batch_size'],shuffle=shuffle,num_workers=0 if c['smoke'] else 2,
            pin_memory=True,generator=generator,collate_fn=evo.TokenizeCollator(tokenizer,
                max_length=2048 if j['model']=='ntv2' else 512)),None

    def forward(batch):
        if j['model']=='enformer':
            one_hot,labels,lengths,_=batch
            one_hot,labels,lengths=(v.to(device,non_blocking=True) for v in (one_hot,labels,lengths))
            with core.autocast_context(j['precision']):logits=model(one_hot,lengths)
        else:
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            labels=batch.pop('labels')
            with core.autocast_context(j['precision']):output=model(**batch)
            logits=output.logits if hasattr(output,'logits') else output[0]
        return F.cross_entropy(logits.float(),labels),logits,labels

    def evaluate(rows):
        data,_=loader(rows,eval_mode=True)
        logits_all=[];labels_all=[];loss_sum=0.
        model.eval()
        with torch.no_grad():
            for batch in data:
                loss,logits,labels=forward(batch)
                loss_sum+=float(loss)*len(labels)
                logits_all.append(logits.float().cpu().numpy());labels_all.append(labels.cpu().numpy())
        metrics=evo.metrics_from_probabilities(evo.softmax(np.concatenate(logits_all)),np.concatenate(labels_all))
        metrics.update(loss=loss_sum/len(rows),num_examples=len(rows))
        return finite(metrics)

    if is_evo:
        valid=padded_rows(valid,42001);test=padded_rows(test,42002)
    history=[];stage_infos=[]
    print(json.dumps(dict(event='fold_start',job=j,real_train=len(train),synthetic=len(synthetic),
        validation=len(valid),test=len(test),smoke=c['smoke'])),flush=True)
    for stage in ((1,2) if is_evo else (1,)):
        stage_dir=directory/f'stage_{stage}';stage_dir.mkdir(exist_ok=True)
        lr=(1e-3 if stage==1 else 1e-4) if is_evo else j['learning_rate']
        if is_evo:
            optimizer=torch.optim.Adam(model.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=1e-6,foreach=False)
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.1,patience=5,
                threshold=0.,threshold_mode='abs') if stage==1 else None
        else:
            groups,_=core.parameter_groups(model,.1)
            optimizer=torch.optim.AdamW(groups,lr=lr,betas=(.9,.95),eps=1e-8,foreach=False)
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=1)
        rows=train if is_evo else train+synthetic
        augmentation=PaperITD(augment=stage==1) if is_evo else augmentation_for(j['method'])
        data,sampler=loader(rows,shuffle=True,augmentation=augmentation)
        monitor='loss' if is_evo else 'mcc'
        epochs=1 if c['smoke'] else ((100 if stage==1 else 5) if is_evo else 10000)
        best=None;best_weights=None;best_epoch=None;bad=0;steps=0
        for epoch in range(1,epochs+1):
            if sampler is not None:sampler.set_epoch(epoch-1)
            model.train();sum_loss=0.;seen=0
            lr_used=optimizer.param_groups[0]['lr']
            for batch_num,batch in enumerate(data,1):
                optimizer.zero_grad(set_to_none=True)
                loss,logits,labels=forward(batch)
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                loss.backward()
                if not is_evo:torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step();steps+=1;sum_loss+=float(loss.detach())*len(labels);seen+=len(labels)
                if steps%25==0 or c['smoke']:
                    print(json.dumps(dict(event='train',stage=stage,epoch=epoch,step=steps,
                        loss=float(loss.detach()),learning_rate=lr_used,elapsed_seconds=time.time()-started)),flush=True)
                if c['smoke'] and batch_num>=2:break
            validation=evaluate(valid);score=validation[monitor]
            improved=best is None or (score<best if is_evo else score>best)
            if improved:
                best=score;best_epoch=epoch;bad=0;best_weights=cpu_state(model)
            else:bad+=1
            if scheduler is not None:scheduler.step(score)
            record=dict(stage=stage,epoch=epoch,optimizer_steps=steps,train_loss=sum_loss/seen,
                validation=validation,improved=improved,selection_metric=monitor,best_epoch=best_epoch,
                learning_rate_used=lr_used,learning_rate_next=optimizer.param_groups[0]['lr'],
                elapsed_seconds=time.time()-started)
            history.append(record);write_json(directory/'history.json',history);write_json(directory/'progress.json',record)
            print(json.dumps(dict(event='validation',**record)),flush=True)
            if (not is_evo or stage==1) and bad>=(10 if is_evo else 5):break
        if best_weights is None:raise RuntimeError('No validation-selected state')
        model.load_state_dict(best_weights);del best_weights
        model.zero_grad(set_to_none=True)
        validation=evaluate(valid)
        info=dict(stage=stage,selected_epoch=best_epoch,epochs_completed=epoch,optimizer_steps=steps,
            selection_metric=monitor,validation=validation,checkpoint_saved=False,initial_lr=lr)
        stage_infos.append(info);write_json(stage_dir/'training_result.json',info)
        del optimizer,scheduler,data,loss,logits,labels
        gc.collect();torch.cuda.empty_cache()
    test_metrics=evaluate(test)
    finish(manifest,j,audit,validation,test_metrics,stage_infos,started,evoaug=EVO if is_evo else None,augmentation=dict(method=j['method'],**AUGMENTATION[j['method']]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--job-id',required=True)
    a=p.parse_args()
    try:run(a.manifest,a.job_id)
    except Exception as e:
        write_json(a.manifest.parent/'runs'/a.job_id/'failure.json',dict(error_type=type(e).__name__,detail=str(e),traceback=traceback.format_exc()))
        traceback.print_exc();return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
