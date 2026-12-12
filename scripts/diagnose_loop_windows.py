"""Label-free layer geometry and frozen-backbone loop-window interventions.

Does not update weights or move trained LoRA adapters to new locations. Window
NLL interventions use zero-initialized (no-op) adapters, isolating pretrained
window placement from learned adapter placement. No final-set evaluation.
"""
import argparse
import fcntl
import hashlib
import json
import statistics as st
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor

from looped_vision.gqa_data import VQADataset, file_hash, read_manifest
from looped_vision.model_runtime import load_config, parameter_hash, runtime
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters
from looped_vision.training import answer_token_loss, memory_snapshot

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/window_diagnosis'
CHECKPOINTS={
    'k1_sft':ROOT/'artifacts/runs/gqa_k1_100k_seed42/P0/checkpoints/best.pt',
    'k3_sft':ROOT/'artifacts/runs/gqa_naive_100k_seed42/P1/checkpoints/best.pt',
}
# Predeclared, answer-independent sweep. All endpoints below are EXCLUSIVE.
WINDOWS=[('native',12,16,1),
         ('early0_3',0,4,3),('early4_7',4,8,3),('mid8_11',8,12,3),
         ('current12_15',12,16,3),('late16_19',16,20,3),('tail20_23',20,24,3),
         ('shift10_13',10,14,3),('wide8_15',8,16,2),('wide12_19',12,20,2),
         ('paper_like10_22',10,23,2),('current12_15_K2',12,16,2),
         ('wide12_19_K3',12,20,3)]


def cka(features,*,debiased=False):
    """Centered linear CKA; optional U-centering removes Gram-diagonal bias.

    features: [layers, observations, channels]. Double precision is analysis
    only; all encoder computation remains FP32. Patch dependence means the
    U-statistic must not be treated as an IID inferential guarantee.
    """
    h=features.double()
    h=h-h.mean(1,keepdim=True)
    gram=h@h.transpose(1,2)
    if debiased:
        n=h.shape[1]
        assert n>3
        gram=gram.clone()
        gram.diagonal(dim1=1,dim2=2).zero_()
        rows=gram.sum(2,keepdim=True)
        total=rows.sum(1,keepdim=True)
        gram=gram-(rows+rows.transpose(1,2))/(n-2)+total/((n-1)*(n-2))
        gram.diagonal(dim1=1,dim2=2).zero_()
    flat=gram.flatten(1)
    norms=flat.norm(dim=1)
    assert (norms>1e-12).all()
    result=(flat@flat.T)/(norms[:,None]*norms[None,:])
    assert torch.isfinite(result).all()
    return result.clamp(-1,1)


def validate_cka():
    generator=torch.Generator().manual_seed(42)
    h=torch.randn(4,32,12,generator=generator,dtype=torch.float64)
    q=torch.linalg.qr(torch.randn(12,12,generator=generator,dtype=torch.float64)).Q
    for debiased in [False,True]:
        result=cka(h,debiased=debiased)
        assert torch.allclose(result.diag(),torch.ones(4,dtype=torch.float64),atol=1e-12)
        assert torch.allclose(result,cka(3*(h@q)+7,debiased=debiased),atol=1e-12)


def move(batch):
    return {k:v.cuda() for k,v in batch.items()}


def cosine(a,b):
    return float(F.cosine_similarity(a.double(),b.double(),dim=-1).mean())


def analyze_layers(model,wrapper,items,records,adapter):
    image_ckas,image_ckas_biased,pooled,layer_rms=[],[],[],[]
    metadata=[]
    for image_index,(item,record) in enumerate(zip(items,records)):
        n=int(np.prod(item['full']['image_grid_thw'][0].tolist()))
        seed=int(hashlib.sha256(('window-token-v1:'+record['image_sha256']).encode()).hexdigest()[:8],16)
        selected=np.random.default_rng(seed).choice(n,min(128,n),replace=False)
        indices=torch.as_tensor(selected,device='cuda')
        samples,means,rms=[],[],[]

        def capture_tensor(h):
            samples.append(h.detach().index_select(0,indices))
            means.append(h.detach().double().mean(0))
            rms.append(h.detach().double().square().mean().sqrt())

        def initial(module,args):capture_tensor(args[0])
        def after(module,args,output):capture_tensor(output)
        handles=[wrapper.original.blocks[0].register_forward_pre_hook(initial)]
        handles.extend(block.register_forward_hook(after) for block in wrapper.original.blocks)
        try:
            with torch.inference_mode():
                batch=move(item['full'])
                output=model.model.visual(batch['pixel_values'],grid_thw=batch['image_grid_thw'])
                assert len(samples)==25
                features=torch.stack(samples)
                image_ckas.append(cka(features,debiased=True).cpu().numpy())
                image_ckas_biased.append(cka(features,debiased=False).cpu().numpy())
                pooled.append(torch.stack(means).cpu().numpy())
                layer_rms.append(torch.stack(rms).cpu().numpy())
                del output,batch,features
        finally:
            for handle in handles:handle.remove()
        metadata.append({'id':record['id'],'image_id':record['image_id'],'image_sha256':record['image_sha256'],
                         'patches':n,'sampled_token_indices':selected.tolist()})
        if (image_index+1)%32==0:print(json.dumps({'stage':'CKA','adapter':adapter,'images':image_index+1}),flush=True)
    image_ckas=np.stack(image_ckas)
    image_ckas_biased=np.stack(image_ckas_biased)
    pooled=np.stack(pooled)
    layer_rms=np.stack(layer_rms)
    with torch.inference_mode():
        pooled_tensor=torch.from_numpy(pooled).cuda().permute(1,0,2)
        image_pooled_cka=cka(pooled_tensor,debiased=True).cpu().numpy()
        image_pooled_biased=cka(pooled_tensor,debiased=False).cpu().numpy()
    np.savez_compressed(OUT/f'layer_geometry_{adapter}.npz',patch_cka=image_ckas,patch_cka_biased=image_ckas_biased,
                        pooled_features=pooled,layer_rms=layer_rms)
    mean=image_ckas.mean(0)
    # Matrix states: 0=input before block0, i+1=output of block i.
    adjacent=np.array([mean[i+1,i+2] for i in range(23)])
    order=np.argsort(adjacent)[:6]
    return {'images':len(items),'method':'Mean per-image U-centered linear CKA on <=128 fixed tokens; native one-pass path',
            'mean_patch_cka':mean.tolist(),'mean_patch_cka_biased':image_ckas_biased.mean(0).tolist(),
            'pooled_cka':image_pooled_cka.tolist(),'pooled_cka_biased':image_pooled_biased.tolist(),
            'weakest_adjacent_output_pairs':[{'left_block':int(i),'right_block':int(i+1),'cka':float(adjacent[i])} for i in order],
            'layer_rms_mean':layer_rms.mean(0).tolist(),'calibration':metadata},pooled


def sweep_variant(model,wrapper,dataset,spec,native_features):
    losses,traces=[],[]
    for index in range(len(dataset)):
        item=dataset[index]
        capture=index<16
        group_inputs,group_outputs,merged=[],[],[]

        def before(module,args):
            if capture:group_inputs.append(args[0].detach().float().cpu())

        def after(module,args,output):
            if capture:group_outputs.append(output.detach().float().cpu())

        def merger(module,args,output):
            if capture:merged.append(output.detach().float().cpu())

        handles=[wrapper.original.blocks[spec.start].register_forward_pre_hook(before),
                 wrapper.original.blocks[spec.stop-1].register_forward_hook(after),
                 wrapper.original.merger.register_forward_hook(merger)]
        try:
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                loss=answer_token_loss(model,move(item['full']))
                assert torch.isfinite(loss)
                losses.append(float(loss))
        finally:
            for handle in handles:handle.remove()
        if capture:
            assert len(group_inputs)==len(group_outputs)==spec.loops and len(merged)==1
            if spec.loops==1:native_features[index]=merged[0]
            entry=group_inputs[0]
            updates=[output-input for input,output in zip(group_inputs,group_outputs)]
            traces.append({'id':item['id'],'group_input_rms':float(entry.double().square().mean().sqrt()),
                           'pass_output_rms':[float(h.double().square().mean().sqrt()) for h in group_outputs],
                           'pass_update_relative_norm':[float(d.double().norm()/h.double().norm()) for d,h in zip(updates,group_inputs)],
                           'pass_cosine_to_input':[cosine(h,entry) for h in group_outputs],
                           'successive_update_cosine':[cosine(a.flatten()[None],b.flatten()[None]) for a,b in zip(updates,updates[1:])],
                           'merged_cosine_to_native':cosine(merged[0],native_features[index]),
                           'merged_relative_l2_to_native':float((merged[0]-native_features[index]).double().norm()/native_features[index].double().norm())})
        if (index+1)%64==0:print(json.dumps({'stage':'window_sweep','start':spec.start,'stop':spec.stop,'K':spec.loops,'n':index+1}),flush=True)
    return {'answer_nll':st.mean(losses),'losses':losses,'questions':len(losses),'traces_16':traces}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-images',type=int,default=128)
    parser.add_argument('--dev-samples',type=int,default=256)
    args=parser.parse_args()
    validate_cka()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'artifacts/locks/qwen35_gpu0.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    config={**load_config(ROOT/'configs/gqa_naive_100k.json'),'parallel_examples':1,'num_workers':0}
    processor=AutoProcessor.from_pretrained(config['model_path'],local_files_only=True)
    unique={}
    for record in read_manifest(config['train_manifest'],role='train'):unique.setdefault(record['image_sha256'],record)
    calibration=sorted(unique.values(),key=lambda r:hashlib.sha256(('window-calib-v1:'+r['image_sha256']).encode()).hexdigest())[:args.calibration_images]
    calibration_set=VQADataset(calibration,processor,config)
    calibration_items=[calibration_set[i] for i in range(len(calibration_set))]
    dev=sorted(read_manifest(config['dev_manifest'],role='dev'),key=lambda r:hashlib.sha256(('window-dev-v1:'+r['id']).encode()).hexdigest())[:args.dev_samples]
    dataset=VQADataset(dev,processor,config)
    # Exact reusable CPU encodings avoid repeated image preprocessing across windows.
    items=[dataset[i] for i in range(len(dataset))]

    class Cached:
        def __len__(self):return len(items)
        def __getitem__(self,index):return items[index]

    report={'status':'running','scope':'Label-free train-image CKA; frozen-pretrained window interventions on dev only',
            'calibration_ids':[r['id'] for r in calibration],'dev_ids':[r['id'] for r in dev],
            'dev_image_ids':[r['image_id'] for r in dev],'geometry':{},'variants':{},
            'checkpoint_files':{k:{'path':str(p),'sha256':file_hash(p)} for k,p in CHECKPOINTS.items()},
            'cka_numerical_invariance_checks':'passed: self, scaling, translation, orthogonal feature transform'}
    atomic_json(OUT/'results.json',report)
    started=time.time()
    with runtime(config,'P1') as (model,wrapper,parameters,metadata):
        model.eval()
        original_spec=wrapper.spec
        initial={n:p.detach().cpu().clone() for n,p in parameters.items()}
        report['metadata']=metadata
        reference_pooled=None
        for adapter in ['pretrained','k1_sft','k3_sft']:
            restore_parameters(parameters,initial if adapter=='pretrained' else read_checkpoint(CHECKPOINTS[adapter])['parameters'])
            digest=parameter_hash(parameters)
            wrapper.spec=replace(original_spec,method='naive',loops=1)
            geometry,pooled=analyze_layers(model,wrapper,calibration_items,calibration,adapter)
            report['geometry'][adapter]=geometry
            assert parameter_hash(parameters)==digest
            if reference_pooled is None:reference_pooled=pooled
            else:assert np.array_equal(reference_pooled[:,:13],pooled[:,:13]),'Changes before the first adapted block'
            atomic_json(OUT/'results.json',report)
        restore_parameters(parameters,initial)
        assert all(torch.count_nonzero(p)==0 for n,p in parameters.items() if '.lora_B.' in n)
        digest=parameter_hash(parameters)
        native_features={}
        for name,start,stop,loops in WINDOWS:
            spec=replace(original_spec,method='naive',start=start,stop=stop,loops=loops)
            spec.validate(24)
            wrapper.spec=spec
            variant_started=time.time()
            result=sweep_variant(model,wrapper,Cached(),spec,native_features)
            result.update(start=start,stop_exclusive=stop,loops=loops,group_layers=stop-start,
                          total_block_executions=24+(loops-1)*(stop-start),seconds=time.time()-variant_started)
            report['variants'][name]=result
            assert parameter_hash(parameters)==digest
            atomic_json(OUT/'results.json',report)
            print(json.dumps({'stage':'variant_complete','name':name,'NLL':result['answer_nll'],'blocks':result['total_block_executions']}),flush=True)
        report.update(status='complete',seconds=time.time()-started,parameters_unchanged=True,
                      memory=memory_snapshot(torch.device('cuda')))
        atomic_json(OUT/'results.json',report)
    for cp in report['checkpoint_files'].values():assert file_hash(cp['path'])==cp['sha256']
    fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


if __name__=='__main__':main()
