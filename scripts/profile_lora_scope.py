"""Isolated backward-memory preflight for broader LoRA; never updates weights."""
import argparse
import fcntl
import json
import time
from pathlib import Path

import torch
from transformers import AutoProcessor
from peft import LoraConfig, inject_adapter_in_model

from looped_vision import model_runtime
from looped_vision.gqa_data import VQADataset, read_manifest
from looped_vision.parallel_backward import ParallelExampleBackward
from looped_vision.trainer import atomic_json, read_checkpoint
from looped_vision.training import answer_token_loss, memory_snapshot

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope',choices=['current','shared_rank32','all_blocks'],required=True)
    args=parser.parse_args()
    out=ROOT/'reports/lora_diagnosis'/f'memory_{args.scope}.json'
    lock=(ROOT/'artifacts/locks/qwen35_gpu0.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    config={**model_runtime.load_config(ROOT/'configs/gqa_naive_100k.json'),'parallel_examples':2,'num_workers':0}
    if args.scope=='shared_rank32':config.update(lora_rank=32,lora_alpha=64)
    original_inject=model_runtime.inject_shared_vision_lora

    def inject(vision,*,start,stop,rank,alpha):
        indices=range(24) if args.scope=='all_blocks' else range(start,stop)
        suffixes=['attn.qkv','attn.proj']
        if args.scope=='all_blocks':suffixes+=['mlp.linear_fc1','mlp.linear_fc2']
        targets=[f'blocks.{index}.{suffix}' for index in indices for suffix in suffixes]
        block_ids=tuple(id(b) for b in vision.blocks)
        assert all(type(vision.get_submodule(name)) is torch.nn.Linear for name in targets)
        inject_adapter_in_model(LoraConfig(r=rank,lora_alpha=alpha,lora_dropout=0.,bias='none',target_modules=targets,init_lora_weights=True),vision)
        assert tuple(id(b) for b in vision.blocks)==block_ids
        return targets

    model_runtime.inject_shared_vision_lora=inject
    # Reuse the largest actual input profiles observed in the completed 100K run.
    profiles=[]
    log=ROOT/'artifacts/runs/gqa_naive_100k_seed42/P1/training.jsonl'
    for line in log.read_text().splitlines():
        row=json.loads(line)
        profiles.extend([{**profile,'id':qid} for qid,profile in zip(row['sample_ids'],row['input_profiles'])])
    by_size=sorted(profiles,key=lambda p:(p['sequence_length'],p['image_grid_thw'][0][1]*p['image_grid_thw'][0][2]),reverse=True)
    chosen=[]
    for profile in by_size:
        if profile['id'] not in {p['id'] for p in chosen}:chosen.append(profile)
        if len(chosen)==8:break
    ids={p['id'] for p in chosen}
    train={r['id']:r for r in read_manifest(config['train_manifest'],role='train') if r['id'] in ids}
    processor=AutoProcessor.from_pretrained(config['model_path'],local_files_only=True)
    data=VQADataset([train[p['id']] for p in chosen],processor,config)
    items=[data[i] for i in range(len(data))]
    result={'scope':args.scope,'status':'running','input_profiles':chosen,'optimizer_updates':0,
            'precision':'vision/LoRA FP32, frozen decoder NF4/BF16, TF32 off',
            'note':'Untrained added directions; numerical/memory preflight, not an accuracy result.'}
    atomic_json(out,result)
    try:
        with model_runtime.runtime(config,'P1') as (model,wrapper,parameters,metadata):
            old=read_checkpoint(ROOT/'artifacts/runs/gqa_naive_100k_seed42/P1/checkpoints/best.pt')['parameters']
            with torch.no_grad():
                for name,tensor in old.items():
                    parameter=parameters[name]
                    if parameter.shape==tensor.shape:parameter.copy_(tensor.cuda())
                    elif '.lora_A.' in name:parameter[:8].copy_(tensor.cuda())
                    else:parameter[:,:8].copy_(tensor.cuda())
            digest=model_runtime.parameter_hash(parameters)
            model.train()
            # Materialize the same two FP32 moment tensors AdamW would allocate,
            # without taking any optimizer step or modifying the checkpoint.
            moments=[torch.zeros_like(p) for p in parameters.values() for _ in range(2)]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            def loss_function(item):
                batch={k:v.cuda(non_blocking=True) for k,v in item['full'].items()}
                with torch.autocast('cuda',dtype=torch.bfloat16):return answer_token_loss(model,batch)

            started=time.time()
            with ParallelExampleBackward(model,parameters) as parallel:
                losses=parallel.backward(items,loss_function)
            torch.cuda.synchronize()
            assert torch.isfinite(losses).all()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values())
            assert model_runtime.parameter_hash(parameters)==digest
            result.update(status='complete',trainable_parameters=sum(p.numel() for p in parameters.values()),
                          trainable_tensors=len(parameters),target_linears=len(metadata['lora_targets']),
                          losses=losses.cpu().tolist(),backward_seconds=time.time()-started,
                          memory=memory_snapshot(torch.device('cuda')),parameters_unchanged=True,
                          precision_audit=metadata['precision_audit'],
                          optimizer_moment_bytes=sum(t.numel()*t.element_size() for t in moments))
            atomic_json(out,result)
    except torch.OutOfMemoryError as error:
        result.update(status='oom',error=str(error))
        atomic_json(out,result)
        raise
    finally:
        model_runtime.inject_shared_vision_lora=original_inject
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


if __name__=='__main__':main()
