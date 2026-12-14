#!/usr/bin/env python3
"""Copy of train_comparison_27000_alphagenome.py for the RC / mutation arms (conventional_aug_common.py).

Only changes: load_job and the online augmentation of the training rows (re-drawn every epoch, RNG seed 42) come from
conventional_aug_common; the result records the augmentation. Everything else is unchanged."""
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

def run(manifest,job_id):
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    c,j,train,valid,test,synthetic,audit=load_job(manifest,job_id)
    assert j['model']=='alphagenome' and j['precision']=='bf16'
    import numpy as np
    import jax
    import optax
    import train_alphagenome_nt_kfold_ppu as core
    devices=jax.devices('gpu')
    assert len(devices)==jax.process_count()==1
    directory=Path(manifest).parent/'runs'/job_id;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'result.json').exists():raise FileExistsError('Completed result exists')
    write_json(directory/'data_audit.json',audit)
    write_json(directory/'job_config.json',dict(job=j,experiment_sha256=digest(manifest),evoaug=c['evoaug']))
    def forbid(*args,**kwargs):raise RuntimeError('Checkpoint export is disabled')
    core.save_best_checkpoint=forbid;core.ocp.StandardCheckpointer.save=forbid
    cache=Path(manifest).parent/'jax_compilation_cache';cache.mkdir(exist_ok=True)
    jax.config.update('jax_compilation_cache_dir',str(cache))
    jax.config.update('jax_persistent_cache_min_compile_time_secs',0)
    started=time.time();is_evo=j['method']=='EvoAug'
    params,state,metadata=core.restore_trainable_tree(Path(c['model_paths']['alphagenome']),42)
    dtypes=sorted({str(v.dtype) for v in jax.tree_util.tree_leaves(params)})
    assert set(dtypes).issubset({'bfloat16','float32'})
    write_json(directory/'precision_audit.json',dict(parameters=metadata,parameter_dtypes=dtypes,
        bf16_compute=True,parameter_dtype_policy='preserve checkpoint storage',full_parameter_finetuning=True,
        num_devices=1,gradient_accumulation_steps=1,checkpoint_storage='CPU RAM only'))
    print(json.dumps(dict(event='checkpoint_restored',job=j,parameters=metadata,elapsed_seconds=time.time()-started)),flush=True)
    forward=core.build_forward();eval_step=core.build_parallel_eval_step(forward)
    device_params=jax.device_put_replicated(params,devices);device_state=jax.device_put_replicated(state,devices)
    if is_evo:
        # Coupled L2 goes into gradients BEFORE Adam moment normalization.
        optimizer=optax.chain(optax.add_decayed_weights(1e-6),optax.scale_by_adam(b1=.9,b2=.999,eps=1e-8))
    else:
        optimizer=core.build_optimizer(argparse.Namespace(gradient_clip=1.,adam_beta1=.9,adam_beta2=.95,
            adam_epsilon=1e-8,weight_decay=.1),params)
    del params,state;gc.collect()
    train_step=core.build_parallel_train_step(forward,optimizer)
    def arrays(rows):return [s for s,y in rows],np.asarray([y for s,y in rows],dtype=np.int32)
    def evaluate(rows):
        seq,lab=arrays(rows)
        metrics,_=core.evaluate_indices(sequences=seq,labels=lab,indices=np.arange(len(lab),dtype=np.int64),
            replicated_params=device_params,replicated_state=device_state,eval_step=eval_step,
            num_devices=1,per_device_batch_size=16,sequence_length=2048)
        return finite(metrics)
    def host(tree):return jax.tree_util.tree_map(lambda v:np.array(v,copy=True),core.unreplicate_to_host(tree))
    if is_evo:valid=padded_rows(valid,42001);test=padded_rows(test,42002)
    rng=np.random.RandomState(42);history=[];stage_infos=[]
    for stage in ((1,2) if is_evo else (1,)):
        optimizer_state=core.replicate_optimizer_state(optimizer,device_params)
        jax.tree_util.tree_leaves(optimizer_state)[0].block_until_ready()
        lr=(1e-3 if stage==1 else 1e-4) if is_evo else j['learning_rate']
        initial_lr=lr;best=None;best_params=None;best_state=None;best_epoch=None;bad=0;sched_best=None;sched_bad=0
        epochs=1 if c['smoke'] else ((100 if stage==1 else 5) if is_evo else 10000)
        aug=PaperITD(augment=stage==1,seed=42+stage) if is_evo else augmentation_for(j['method'],seed=42)
        source=train if is_evo else train+synthetic
        seq,lab=arrays(source)
        for epoch in range(1,epochs+1):
            sequences=[aug.apply(s) for s in seq] if aug else seq
            indices=np.arange(len(lab),dtype=np.int64);rng.shuffle(indices)
            device_params,device_state,optimizer_state,train_metrics=core.train_one_epoch(
                sequences=sequences,labels=lab,epoch_indices=indices,replicated_params=device_params,
                replicated_state=device_state,replicated_optimizer_state=optimizer_state,
                train_step=train_step,learning_rate=lr,num_devices=1,per_device_batch_size=j['batch_size'],
                sequence_length=2048,log_every=25,fold_id=j['fold']-1,epoch=epoch,max_steps_per_epoch=2 if c['smoke'] else 0)
            validation=evaluate(valid);score=validation['loss' if is_evo else 'mcc']
            improved=best is None or (score<best if is_evo else score>best)
            if improved:
                best_params=host(device_params);best_state=host(device_state);best=score;best_epoch=epoch;bad=0
            else:bad+=1
            lr_used=lr
            if not is_evo or stage==1:
                sched_improved=sched_best is None or (score<sched_best if is_evo else score>sched_best*(1+1e-4))
                if sched_improved:sched_best=score;sched_bad=0
                else:
                    sched_bad+=1
                    if sched_bad>(5 if is_evo else 1):lr*=.1 if is_evo else .5;sched_bad=0
            record=dict(stage=stage,epoch=epoch,train=train_metrics,validation=validation,improved=improved,
                best_epoch=best_epoch,selection_metric='loss' if is_evo else 'mcc',learning_rate_used=lr_used,
                learning_rate_next=lr,elapsed_seconds=time.time()-started)
            history.append(record);write_json(directory/'history.json',history);write_json(directory/'progress.json',record)
            print(json.dumps(dict(event='validation',**record)),flush=True)
            if (not is_evo or stage==1) and bad>=(10 if is_evo else 5):break
        if best_params is None or best_state is None:raise RuntimeError('No validation-selected state')
        del device_params,device_state,optimizer_state;gc.collect()
        device_params=jax.device_put_replicated(best_params,devices);device_state=jax.device_put_replicated(best_state,devices)
        del best_params,best_state
        validation=evaluate(valid)
        info=dict(stage=stage,selected_epoch=best_epoch,epochs_completed=epoch,validation=validation,
            initial_lr=initial_lr,selection_metric='loss' if is_evo else 'mcc',checkpoint_saved=False)
        stage_infos.append(info);write_json(directory/f'stage_{stage}'/'training_result.json',info)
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
