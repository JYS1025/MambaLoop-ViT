"""Count hypothetical LoRA scopes from actual unquantized vision tensor shapes."""
import json
import re
from pathlib import Path
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/lora_diagnosis'
names={}
with safe_open(ROOT/'artifacts/checkpoints/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors',framework='pt',device='cpu') as f:
    for name in f.keys():
        match=re.fullmatch(r'model\.visual\.blocks\.(\d+)\.(attn\.(?:qkv|proj)|mlp\.linear_fc[12])\.weight',name)
        if match:names[name]={'block':int(match[1]),'module':match[2],'shape':f.get_slice(name).get_shape()}
assert len(names)==24*4
rows=[]
for label,indices,mlp in [('shared_attention',range(12,16),False),
                          ('shared_attention_mlp',range(12,16),True),
                          ('shared_and_post_attention',range(12,24),False),
                          ('all_vision_attention',range(24),False),
                          ('all_vision_attention_mlp',range(24),True)]:
    selected={n:v for n,v in names.items() if v['block'] in indices and (mlp or v['module'].startswith('attn'))}
    for rank in [8,12,16,32]:
        count=sum(rank*sum(v['shape']) for v in selected.values())
        rows.append({'scope':label,'rank':rank,'alpha_for_scaling2':rank*2,'target_linears':len(selected),
                     'parameters':count,'relative_to_current':count/196608,
                     'fp32_parameters_grads_adam_mib':count*16/2**20})
result={'scope':'Counts only, no injection/training; merger excluded; all-linear refers to block qkv/proj/fc1/fc2',
        'activation_memory_warning':'Optimizer tensor counts do not estimate activation memory; targeting earlier blocks extends the backward graph.',
        'shapes':names,'configurations':rows}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'scope_counts.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(rows,indent=2))
