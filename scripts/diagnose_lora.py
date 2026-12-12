"""Read-only LoRA audit and interventions on completed matched GQA runs.

No optimizer updates, precision changes, checkpoint edits or final-set tuning.
Uses the full fixed dev manifest for NLL interventions and train-only gradients.
"""
import argparse
import fcntl
import json
import statistics as st
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoProcessor

from looped_vision.gqa_data import VQADataset, file_hash, read_manifest
from looped_vision.model_runtime import load_config, parameter_hash, runtime
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters
from looped_vision.training import answer_token_loss, memory_snapshot

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    "k1": ROOT / "artifacts/runs/gqa_k1_100k_seed42/P0/checkpoints/best.pt",
    "k3": ROOT / "artifacts/runs/gqa_naive_100k_seed42/P1/checkpoints/best.pt",
}


def move(batch):
    return {k:v.cuda() for k,v in batch.items()}


@contextmanager
def pass_scaling(wrapper, factors):
    """Temporary forward-only intervention; weights/base modules stay shared."""
    layers = [(name, layer) for name,layer in wrapper.original.named_modules() if hasattr(layer,"lora_A")]
    scales = {name:layer.scaling["default"] for name,layer in layers}
    counts, handles = {}, []

    def reset(module,args):
        counts.clear()

    handles.append(wrapper.register_forward_pre_hook(reset))
    for index in range(wrapper.spec.start,wrapper.spec.stop):
        block = wrapper.original.blocks[index]

        def set_scale(module,args,index=index):
            count = counts.get(index,0)
            counts[index] = count+1
            if count >= len(factors):
                raise AssertionError("Unexpected extra recurrent execution")
            for suffix in ["qkv","proj"]:
                name=f"blocks.{index}.attn.{suffix}"
                wrapper.original.get_submodule(name).scaling["default"] = scales[name]*factors[count]
        handles.append(block.register_forward_pre_hook(set_scale))
    try:
        yield counts
    finally:
        for handle in handles:handle.remove()
        for name,layer in layers:layer.scaling["default"] = scales[name]


def audit_layers(wrapper, parameters, initial, checkpoint):
    layers=[]
    all_ids = [p for group in checkpoint['optimizer']['param_groups'] for p in group['params']]
    assert len(all_ids)==len(set(all_ids))==len(parameters)==16
    steps=[]
    for identifier in all_ids:
        state=checkpoint['optimizer']['state'][identifier]
        steps.append(int(state['step']))
        assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
    assert set(steps)=={12500}
    for name,layer in wrapper.original.named_modules():
        if not hasattr(layer,'lora_A'):continue
        a,b=layer.lora_A['default'].weight,layer.lora_B['default'].weight
        assert layer.r['default']==8 and layer.lora_alpha['default']==16 and layer.scaling['default']==2
        assert layer.active_adapters==['default'] and not layer.disable_adapters and not layer.merged
        assert a.requires_grad and b.requires_grad and not layer.base_layer.weight.requires_grad
        assert a.dtype==b.dtype==layer.base_layer.weight.dtype==torch.float32
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        qa,ra=torch.linalg.qr(a.detach().T)
        qb,rb=torch.linalg.qr(b.detach())
        singular=torch.linalg.svdvals(2*rb@ra.T)
        energy=singular.square()/singular.square().sum()
        delta=2*b.detach()@a.detach()
        layers.append({
            'name':name,'rank':layer.r['default'],'scaling':layer.scaling['default'],
            'a_shape':list(a.shape),'b_shape':list(b.shape),
            'relative_delta_frobenius':float(delta.norm()/layer.base_layer.weight.float().norm()),
            'singular_values':singular.cpu().tolist(),
            'stable_rank':float(singular.square().sum()/singular[0].square()),
            'top4_energy_fraction':float(energy[:4].sum()),
            'entropy_effective_rank':float(torch.exp(-(energy*energy.clamp_min(1e-30).log()).sum())),
            'a_change_from_initial':float((a.detach().cpu()-initial[f'vision.{name}.lora_A.default.weight']).norm()),
            'b_norm':float(b.detach().norm()),
        })
    return {'optimizer_parameter_count':len(all_ids),'optimizer_steps':steps,
            'trainable_parameters':sum(p.numel() for p in parameters.values()),'layers':layers}


def merged_formula_check(wrapper,item):
    """Verify actual image activations against algebraically merged FP32 W+sBA."""
    errors,handles=[],[]
    for name,layer in wrapper.original.named_modules():
        if not hasattr(layer,'lora_A'):continue

        def check(module,args,output,name=name):
            x=args[0].detach().reshape(-1,args[0].shape[-1])[:16]
            y=output.detach().reshape(-1,output.shape[-1])[:16]
            w=module.base_layer.weight+module.scaling['default']*(module.lora_B['default'].weight@module.lora_A['default'].weight)
            merged=F.linear(x,w,module.base_layer.bias)
            err=float((merged-y).abs().max())
            assert torch.allclose(merged,y,rtol=3e-4,atol=5e-5), (name,err)
            errors.append({'name':name,'max_abs_error':err})
        handles.append(layer.register_forward_hook(check))
    try:
        with torch.inference_mode(),torch.autocast('cuda',enabled=False):
            batch=move(item['full'])
            wrapper(batch['pixel_values'].float(),batch['image_grid_thw'])
    finally:
        for handle in handles:handle.remove()
    return errors


def gradient_tangent_probe(model,wrapper,parameters,items):
    """Full-linear gradient vs rank-r factorization tangent, train QA only.

    Tangent projection is local capacity geometry, not a prediction that rank
    increases improve validation accuracy. Compare both K=1 and K=3 controls.
    """
    rows=[]
    for item in items:
        model.zero_grad(set_to_none=True)
        gradients,handles,calls={},{},{}
        handles=[]
        modules={name:layer for name,layer in wrapper.original.named_modules() if hasattr(layer,'lora_A')}
        for name,layer in modules.items():

            def capture(module,args,output,name=name):
                x=args[0].detach()
                calls[name]=calls.get(name,0)+1

                def backward(dy):
                    with torch.autocast('cuda',enabled=False):
                        xx=x.float().reshape(-1,x.shape[-1])
                        dd=dy.detach().float().reshape(-1,dy.shape[-1])
                        g=dd.T@xx
                        if name in gradients:gradients[name].add_(g)
                        else:gradients[name]=g
                output.register_hook(backward)
            handles.append(layer.register_forward_hook(capture))
        try:
            with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                loss=answer_token_loss(model,move(item['full']))
            loss.backward()
            details=[]
            for name,g in gradients.items():
                layer=modules[name]
                a,b=layer.lora_A['default'].weight,layer.lora_B['default'].weight
                with torch.no_grad(),torch.autocast('cuda',enabled=False):
                    qa=torch.linalg.qr(a.T).Q
                    qb=torch.linalg.qr(b).Q
                    left=qb.T@g
                    right=g@qa
                    intersection=qb.T@right
                    norm2=g.square().sum()
                    visible=(left.square().sum()+right.square().sum()-intersection.square().sum())/norm2
                    ga=layer.scaling['default']*(b.T@g)
                    gb=layer.scaling['default']*(g@a.T)
                    err=max(float((ga-a.grad).abs().max()),float((gb-b.grad).abs().max()))
                    assert torch.allclose(ga,a.grad,rtol=.001,atol=3e-5),(name,'A',err)
                    assert torch.allclose(gb,b.grad,rtol=.001,atol=3e-5),(name,'B',err)
                    assert 0<=float(visible)<=1.00001
                    details.append({'name':name,'passes':calls[name], 'full_grad_norm':float(norm2.sqrt()),
                                    'tangent_energy_fraction':float(visible),'gradient_reconstruction_error':err,
                                    'a_grad_norm':float(a.grad.norm()),'b_grad_norm':float(b.grad.norm())})
            rows.append({'id':item['id'],'answer_nll':float(loss.detach()),'layers':details})
        finally:
            for handle in handles:handle.remove()
            model.zero_grad(set_to_none=True)
        print(json.dumps({'stage':'gradient_probe','K':wrapper.spec.loops,'sample':len(rows)}),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int,default=1000)
    parser.add_argument('--gradient-samples',type=int,default=8)
    args=parser.parse_args()
    out=ROOT/'reports/lora_diagnosis'
    out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'artifacts/locks/qwen35_gpu0.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    config={**load_config(ROOT/'configs/gqa_naive_100k.json'),'parallel_examples':1,'num_workers':0}
    processor=AutoProcessor.from_pretrained(config['model_path'],local_files_only=True)
    records=read_manifest(config['dev_manifest'],role='dev')[:args.limit]
    dataset=VQADataset(records,processor,config)
    train=VQADataset(read_manifest(config['train_manifest'],role='train')[:args.gradient_samples],processor,config)
    train_items=[train[i] for i in range(len(train))]
    report={'status':'running','scope':'Read-only full-dev NLL and train gradients; no training/final tuning',
            'dev_ids':[r['id'] for r in records],'variants':{},'audits':{},'gradient_probes':{},
            'checkpoint_files':{k:{'path':str(p),'sha256':file_hash(p)} for k,p in CHECKPOINTS.items()}}
    atomic_json(out/'results.json',report)
    started=time.time()
    with runtime(config,'P1') as (model,wrapper,parameters,metadata):
        model.eval()
        spec=wrapper.spec
        initial={n:p.detach().cpu().clone() for n,p in parameters.items()}
        assert all(torch.count_nonzero(p)==0 for n,p in initial.items() if '.lora_B.' in n)
        report['metadata']=metadata
        for adapter,loops in [('k1',1),('k3',3)]:
            checkpoint=read_checkpoint(CHECKPOINTS[adapter])
            restore_parameters(parameters,checkpoint['parameters'])
            wrapper.spec=replace(spec,method='naive',loops=loops)
            digest=parameter_hash(parameters)
            report['audits'][adapter]=audit_layers(wrapper,parameters,initial,checkpoint)
            report['audits'][adapter]['merged_formula_checks']=merged_formula_check(wrapper,train_items[0])
            report['gradient_probes'][adapter]=gradient_tangent_probe(model,wrapper,parameters,train_items)
            atomic_json(out/'results.json',report)
            variants=[('native',[1.0]*loops)]
            if adapter=='k3':
                variants.extend([('one_third_all',[1/3]*3),('first_pass_only',[1.,0.,0.]),('extra_passes_only',[0.,1.,1.])])
            for label,factors in variants:
                losses=[]
                variant_started=time.time()
                with pass_scaling(wrapper,factors) as counts,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    for index in range(len(dataset)):
                        item=dataset[index]
                        loss=answer_token_loss(model,move(item['full']))
                        assert torch.isfinite(loss)
                        assert counts=={k:loops for k in range(spec.start,spec.stop)},counts
                        losses.append(float(loss))
                        if (index+1)%100==0:
                            print(json.dumps({'stage':'dev','adapter':adapter,'variant':label,'n':index+1,'seconds':round(time.time()-variant_started,1)}),flush=True)
                report['variants'][f'{adapter}_{label}']={'questions':len(losses),'factors':factors,
                                                         'answer_nll':st.mean(losses),'losses':losses,
                                                         'seconds':time.time()-variant_started}
                print(json.dumps({'stage':'variant_complete','adapter':adapter,'variant':label,'nll':st.mean(losses)}),flush=True)
                assert parameter_hash(parameters)==digest
                atomic_json(out/'results.json',report)
            report['audits'][adapter]['parameters_unchanged_after_diagnostics']=parameter_hash(parameters)==digest
        report['memory']=memory_snapshot(torch.device('cuda'))
        report['seconds']=time.time()-started
        report['status']='complete'
        atomic_json(out/'results.json',report)
    for item in report['checkpoint_files'].values():assert file_hash(item['path'])==item['sha256']
    fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


if __name__=='__main__':main()
