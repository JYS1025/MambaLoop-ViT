"""Vision-only, no-update recurrence traces for the already trained window."""
import fcntl
import json
from dataclasses import replace

import torch
from transformers import AutoProcessor

from diagnose_loop_windows import ROOT, OUT, CHECKPOINTS, cosine, move
from looped_vision.gqa_data import VQADataset, read_manifest
from looped_vision.model_runtime import load_config, parameter_hash, runtime
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters


def main():
    main_result=json.loads((OUT/'results.json').read_text())
    assert main_result['status']=='complete'
    lock=(ROOT/'artifacts/locks/qwen35_gpu0.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    config={**load_config(ROOT/'configs/gqa_naive_100k.json'),'parallel_examples':1,'num_workers':0}
    processor=AutoProcessor.from_pretrained(config['model_path'],local_files_only=True)
    records={r['id']:r for r in read_manifest(config['dev_manifest'],role='dev')}
    chosen=[records[qid] for qid in main_result['dev_ids'][:16]]
    dataset=VQADataset(chosen,processor,config)
    items=[dataset[i] for i in range(len(dataset))]
    result={'scope':'Same current window12-15; vision-only dev16, no labels/loss or optimizer updates',
            'variants':{},'ids':[r['id'] for r in chosen]}
    pretrained_native={}
    with runtime(config,'P1') as (model,wrapper,parameters,metadata):
        model.eval()
        spec=wrapper.spec
        initial={n:p.detach().cpu().clone() for n,p in parameters.items()}
        for adapter in ['pretrained','k1_sft','k3_sft']:
            restore_parameters(parameters,initial if adapter=='pretrained' else read_checkpoint(CHECKPOINTS[adapter])['parameters'])
            digest=parameter_hash(parameters)
            rows=[]
            for index,item in enumerate(items):
                batch=move(item['full'])
                wrapper.spec=replace(spec,method='naive',loops=1,start=12,stop=16)
                with torch.inference_mode():
                    native=model.model.visual(batch['pixel_values'],grid_thw=batch['image_grid_thw']).pooler_output.detach().cpu()
                if adapter=='pretrained':pretrained_native[index]=native
                inputs,outputs=[],[]

                def before(module,args):inputs.append(args[0].detach().cpu())
                def after(module,args,output):outputs.append(output.detach().cpu())
                handles=[wrapper.original.blocks[12].register_forward_pre_hook(before),
                         wrapper.original.blocks[15].register_forward_hook(after)]
                wrapper.spec=replace(wrapper.spec,loops=3)
                try:
                    with torch.inference_mode():
                        recurrent=model.model.visual(batch['pixel_values'],grid_thw=batch['image_grid_thw']).pooler_output.detach().cpu()
                    assert len(inputs)==len(outputs)==3
                    deltas=[b.double()-a.double() for a,b in zip(inputs,outputs)]
                    rows.append({'id':item['id'],
                                 'pass_output_rms':[float(h.double().square().mean().sqrt()) for h in outputs],
                                 'update_norms':[float(h.norm()) for h in deltas],
                                 'relative_update_norms':[float(d.norm()/h.double().norm()) for d,h in zip(deltas,inputs)],
                                 'delta3_over_delta2':float(deltas[2].norm()/deltas[1].norm()),
                                 'update2_update3_cosine':cosine(deltas[1].flatten()[None],deltas[2].flatten()[None]),
                                 'merged_cosine_to_same_adapter_K1':cosine(recurrent,native),
                                 'merged_cosine_to_pretrained_K1':cosine(recurrent,pretrained_native[index])})
                finally:
                    for h in handles:h.remove()
            assert parameter_hash(parameters)==digest
            result['variants'][adapter]=rows
            print(adapter,'done',flush=True)
        result['status']='complete'
        atomic_json(OUT/'trained_dynamics.json',result)
    fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


if __name__=='__main__':main()
