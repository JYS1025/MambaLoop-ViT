"""Summarize LoRA audits, full-dev interventions and isolated memory preflights."""
import json
import statistics as st
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/lora_diagnosis'
x=json.loads((OUT/'results.json').read_text())
assert x['status']=='complete'
records=[json.loads(line) for line in (ROOT/'artifacts/gqa_100k/dev.jsonl').read_text().splitlines()]
assert [r['id'] for r in records]==x['dev_ids'] and len(records)==1000
images=sorted({r['image_id'] for r in records})
image_index={name:i for i,name in enumerate(images)}
groups=np.array([image_index[r['image_id']] for r in records])
counts=np.bincount(groups,minlength=len(images))
bootstrap=np.random.default_rng(42).integers(0,len(images),(2000,len(images)))


def paired_ci(a,b):
    delta=np.array(a)-np.array(b)
    totals=np.bincount(groups,weights=delta,minlength=len(images))
    values=totals[bootstrap].sum(1)/counts[bootstrap].sum(1)
    return {'difference_a_minus_b':float(delta.mean()),'ci95':np.quantile(values,[.025,.975]).tolist(),
            'note':'Exploratory paired image bootstrap; conditional on checkpoints, not seed variance or accuracy'}


native=x['variants']['k3_native']
contrasts={key:paired_ci(value['losses'],native['losses']) for key,value in x['variants'].items()}
grad={}
for adapter,rows in x['gradient_probes'].items():
    all_layers=[layer for row in rows for layer in row['layers']]
    grad[adapter]={'questions':len(rows),
                   'gradient_reconstruction_max_abs_error':max(l['gradient_reconstruction_error'] for l in all_layers),
                   'tangent_energy_mean':st.mean(l['tangent_energy_fraction'] for l in all_layers),
                   'tangent_energy_weighted':sum(l['tangent_energy_fraction']*l['full_grad_norm']**2 for l in all_layers)/sum(l['full_grad_norm']**2 for l in all_layers),
                   'all_gradients_nonzero':all(l['a_grad_norm']>0 and l['b_grad_norm']>0 for l in all_layers)}
counts_json=json.loads((OUT/'scope_counts.json').read_text())
memory={name:json.loads((OUT/f'memory_{name}.json').read_text()) for name in ['current','shared_rank32','all_blocks']}
assert all(v['status']=='complete' for v in memory.values())
summary={'contrasts_vs_k3_native':contrasts,'gradient_probes':grad,'memory':{
    name:{k:value[k] for k in ['status','trainable_parameters','target_linears','memory','parameters_unchanged']} for name,value in memory.items()}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

variant_labels={'k1_native':'K1 native','k3_native':'K3 native','k3_one_third_all':'K3 LoRA x1/3',
                'k3_first_pass_only':'K3 first-pass LoRA','k3_extra_passes_only':'K3 extra-pass LoRA'}
fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
keys=list(variant_labels)
values=[x['variants'][key]['answer_nll'] for key in keys]
axes[0].barh(list(variant_labels.values()),values,color=['#2463a6','#d66b20','#999999','#999999','#999999'])
axes[0].axvline(native['answer_nll'],color='#d66b20',linestyle='--',lw=1)
for i,v in enumerate(values):axes[0].text(v+.005,i,f'{v:.4f}',va='center',fontsize=9)
axes[0].set(title='Frozen-checkpoint interventions (dev 1K)',xlabel='Answer NLL (lower is better)',xlim=(0,max(values)*1.2))
selected=[r for r in counts_json['configurations'] if r['rank']==8 and r['scope'] in ['shared_attention','shared_attention_mlp','all_vision_attention','all_vision_attention_mlp']]
axes[1].barh(['Shared attention','Shared attention + MLP','All attention','All attention + MLP'],[r['parameters']/1e6 for r in selected],color='#2463a6')
axes[1].set(title='Scope changes at the same rank r=8',xlabel='Trainable parameters (millions)')
names=['current','shared_rank32','all_blocks']
axes[2].bar(['Current r8','Shared r32','All blocks r8'],[memory[n]['memory']['peak_reserved_gib'] for n in names],color=['#d66b20','#7a9cbb','#2463a6'])
axes[2].axhline(16,color='#888888',ls='--',label='Conservative allocator target')
axes[2].set(title='Backward memory: 2 concurrent B1 graphs',ylabel='Peak reserved VRAM (GiB)',ylim=(0,18))
axes[2].legend(fontsize=8)
fig.suptitle('LoRA diagnosis: implementation, strength and adaptation scope\nRead-only diagnostics; FP32 vision / NF4 frozen decoder; no optimizer updates',fontsize=13)
fig.savefig(OUT/'diagnostic_figure.png',dpi=220)
fig.savefig(OUT/'diagnostic_figure.pdf')
plt.close(fig)

audits=x['audits']
scaling_table='\n'.join(f"  {key:24s} NLL={x['variants'][key]['answer_nll']:.6f}, delta_vs_native_K3={contrasts[key]['difference_a_minus_b']:+.6f}, CI95={contrasts[key]['ci95']}" for key in keys)
rank_table='\n'.join(f"  {adapter}: stable rank {min(l['stable_rank'] for l in audit['layers']):.3f}–{max(l['stable_rank'] for l in audit['layers']):.3f}, delta-W norm/base {100*min(l['relative_delta_frobenius'] for l in audit['layers']):.2f}–{100*max(l['relative_delta_frobenius'] for l in audit['layers']):.2f}%" for adapter,audit in audits.items())
memory_table='\n'.join(f"  {name}: parameters={m['trainable_parameters']:,}, peak_allocated={m['memory']['peak_allocated_gib']:.3f}GiB, peak_reserved={m['memory']['peak_reserved_gib']:.3f}GiB" for name,m in memory.items())
scope_table='\n'.join(f"  {r['scope']}: r={r['rank']}, params={r['parameters']:,}, targets={r['target_linears']}, current_ratio={r['relative_to_current']:.2f}" for r in counts_json['configurations'] if r['rank']==8 or (r['rank']==32 and r['scope']=='shared_attention'))
improvements=[key for key in keys[2:] if contrasts[key]['difference_a_minus_b']<0]
strength_interpretation=(
    '적어도 한 사후 변경에서 NLL이 낮아졌다. 해당 방향은 추가 검증할 가치가 있지만, 같은 설정으로 새로 학습했을 때의 정확도 개선을 증명하지는 않는다.'
    if improvements else
    '세 가지 사후 변경 모두 native K3보다 NLL이 높았다. 현재 checkpoint의 LoRA가 단순히 너무 강하거나 불필요하게 반복 적용돼 손해라는 설명은 이 검사에서 지지되지 않는다.'
)
text=f'''LoRA 원인 진단 보고서
작성일: 2026-11-11 UTC

1. 판단과 범위

LoRA 관련 문제 가능성을 구현 오류, adapter 과대 적용, rank 제약, target 범위 제약으로 나누어 검사했다. 현재 발견된 구현 오류는 없다. 다만 공유 attention 4개 block만 학습하는 좁은 범위가 K3의 적응을 제한했을 가능성은 남아 있다. Rank나 target 범위를 바꾼 성능 대조 학습은 이번 작업에서 수행하지 않았으므로 이 가설을 확정하지 않는다.
초기 B가 모두0임을 확인했으므로 학습 전 delta-W도0이다. 따라서 학습 전 K3의 큰 성능 하락은 LoRA가 잘못된 초기 변환을 더해서 생긴 현상이 아니다. 반복 도입 자체의 초기 손상과 이를 학습 후 얼마나 복구하는지는 구분해야 한다.
모든 GPU 검사는 원래 FP32 vision/LoRA, frozen NF4/BF16 decoder, TF32 off를 유지했다. 본 학습 코드는 수정하지 않았고 기존 checkpoint 파일도 바꾸지 않았다. Final set에는 새 intervention을 적용하지 않았다.

2. 실제 LoRA 적용 및 학습 상태

현재 target은 blocks12–15의 attn.qkv와 attn.proj, 총8개 linear이다. Rank8, alpha16, scaling=alpha/r=2, dropout0, 기본 LoRA A/B이며 merge되지 않은 default adapter 하나가 활성화돼 있다.
Trainable은 A/B16개 행렬, 총196,608 parameters. Base vision weight는 frozen FP32, adapter도 FP32이다. Vision LoRA는 양자화하지 않았다.
두 checkpoint 모두 optimizer에 각 행렬이 중복 없이 한 번씩 등록됐고, 모든 AdamW state의 step이12,500이다. A는 초기값에서 변했고 B는 0이 아니며 모두 finite이다. 반복마다 optimizer를 따로 실행하거나 K를 배율에 다시 곱한 흔적은 없다.
실제 이미지 activation에서 PEFT 출력과 F.linear(x,W+(alpha/r)BA,bias)를 비교한 최대 absolute error:
  K1: {max(v['max_abs_error'] for v in audits['k1']['merged_formula_checks']):.8g}
  K3: {max(v['max_abs_error'] for v in audits['k3']['merged_formula_checks']):.8g}
FP32 곱셈 순서 차이 범위에서 일치했다. Merge/unmerge는 실제 모델에 적용하지 않았다.
8개 train QA씩에서 full linear gradient로 A/B gradient를 재구성한 최대 absolute error:
  K1: {grad['k1']['gradient_reconstruction_max_abs_error']:.8g}
  K3: {grad['k3']['gradient_reconstruction_max_abs_error']:.8g}
모든 A/B gradient가 유한하고 0이 아니었다. 따라서 adapter가 꺼져 있거나 gradient가 단절돼 학습되지 않았다는 설명은 지지되지 않는다.

3. LoRA를 반복 적용해서 너무 강해졌는가?

같은 최종 K3 checkpoint를 고정하고 dev1K 전체에서 teacher-forced NLL을 측정했다. Native는 세 pass 모두 scale2이고, one_third_all은 세 pass 모두 scale2/3이다. First-pass-only는 첫 pass에만, extra-passes-only는 추가 두 pass에만 학습된 LoRA를 적용했다. Base F의 K3 실행은 모두 유지했다.
K1 native도 dev1K 전체를 재평가하여 이전 NLL을 정확히 재현했다.
{scaling_table}
{strength_interpretation}

이 결과는 NLL 검사이다. 변경 조건의 accuracy를 새로 측정한 것은 아니며, NLL 증가/감소를 그대로 정확도 증감이라고 부르지 않는다. CI는 930개 dev 이미지를 cluster로 둔 2,000회 paired bootstrap이며 seed42를 사용했다. 학습 seed 변동과 사후 설정 선택 효과는 반영하지 않는다.
추론 시 배율을 줄이는 실험과 다른 alpha로 처음부터 학습하는 실험은 다르다. 또한 같은 F_theta를 반복할 때 gradient가 합산되는 것은 정상 chain rule이다. 자동으로 alpha나 gradient를 K로 나눠야 한다는 근거는 없다. 일반적으로 F_(W+DeltaW)^3(H)는 F_(W+3DeltaW)(H)와 같지 않다.

4. Rank8 자체가 너무 작은가?

학습된 delta-W의 작은 SVD를 정확히 계산했다.
{rank_table}
Stable rank는 spectral energy 집중도를 나타내며 설정 rank8과 다른 개념이다. 높은 rank를 늘리면 validation 정확도가 좋아진다는 뜻도, 추가 rank가 불필요하다는 뜻도 아니다. 현재 변화가 소수 방향에 집중됐다는 사실만 확인된다.
현재 A/B에서 가능한 1차 변화 tangent에 포함되는 full-W gradient energy의 가중 평균은 K1 {100*grad['k1']['tangent_energy_weighted']:.2f}%, K3 {100*grad['k3']['tangent_energy_weighted']:.2f}%였다. 이는 train8개의 국소 geometry 진단이다. A/B의 basis가 학습 중 변한다는 점과 optimizer의 metric을 반영한 학습 성능 한계가 아니므로, 나머지 energy가 모두 필요한 학습 정보라거나 rank 증가 효과라고 해석하지 않는다.

5. 더 명확한 설계 차이: target 범위

실제 Qwen3.5 checkpoint tensor shape로 계산한 파라미터 수:
{scope_table}
같은 rank8이어도 모든24개 blocks의 attention+MLP linear로 범위를 넓히면3,145,728개로 현재의16배이다. 현재 fused qkv의 rank8은 Q/K/V가 입력 low-rank basis를 공유하는 구조이며, 각 projection별 별도 rank8과도 파라미터 수가 다르다.
LoopLook Table8은 Qwen3-VL-4B vision LoRA를3.15M, Qwen2.5-VL-3B를4.37M으로 보고한다. 우리와 backbone 및 추가 모듈이 다르다. 우리 전체 vision attention+MLP의 계산량은 앞의3.15M과 수치상 일치하지만, 저자의 정확한 injection 위치를 확인한 것은 아니므로 이를 구현 재현으로 주장하지 않는다.
출처: https://arxiv.org/html/2610.30824v1
PEFT의 rank/target 설정 및 scaling 문서: https://huggingface.co/docs/peft/v0.21.0/package_reference/lora

따라서 rank8/alpha16만 같다는 이유로 같은 수준의 vision adaptation이라고 볼 수 없다. 특히 우리 MLP와 loop 이후 blocks가 frozen인 점은 별도 검증할 필요가 있다.

6. 20GB GPU에서 LoRA 확대가 가능한가? — backward preflight

별도 프로세스에서 현재 범위, 공유 attention rank32, 전체24개 block attention+MLP rank8을 각각 구성했다. 기존 K3 adapter를 유지하고 추가 방향은 no-op으로 두었다. Rank32에는 기존8개 방향을 삽입하고 나머지 B를0으로 유지했다. 이들은 성능 학습을 수행한 모델이 아니다.
완료된100K 실행에서 실제로 관측된 가장 긴 입력8개를 사용했다. 두 개의 B1 graph를 병렬 실행하는 기존 backward 경로에서 모든 trainable gradient가 연결되고 유한한지 검사했다. AdamW의 두 FP32 moment tensor를 추가로 할당해 메모리 예산에 포함하되 optimizer step은 실행하지 않았다.
이8개 입력의 NLL은 세 구성에서 모두 정확히 일치했다. 추가 LoRA 방향을 no-op으로 둔 상태에서 같은 함수를 유지하며 backward 범위와 파라미터 수를 넓힌 preflight이다.
{memory_table}
추가 parameter/gradient/AdamW tensor 비용만 보면 현재3MiB에서 full scope48MiB로 증가한다. 다만 앞쪽 block까지 LoRA를 넣으면 backward graph가 길어져 activation 비용도 증가한다. 위 실제 peak를 기준으로 판단해야 한다. 이 bounded preflight는 긴 학습의 안정성/throughput/optimizer-step transient memory를 보증하지 않는다.

7. 해석

LoRA의 존재 자체가 K3에 해롭다는 설명은 기존 frozen reference와도 맞지 않는다. 같은 Final2K에서 K3는 LoRA 학습 전33.10%에서 현재58.80%로 개선됐다. LoRA는 반복 도입의 손상을 상당 부분 복구했다. 다만 K1 SFT60.85%에는 미치지 못했다.
확인된 것은 구현 정상 동작, 실제 업데이트, 정상 scaling과 공유, 그리고 매우 제한적인 target 범위이다. Target 범위/Rank가 최종2.05pp 차이의 인과적 원인인지 판단하려면 새로 학습한 통제 실험이 필요하다.

8. 권장 통제 실험

A. Current shared-attention에서 r8/alpha16 vs r32/alpha64를 K1/K3 모두 학습한다. 동일 alpha/r=2를 유지해 rank와 명시적 scale 변경을 혼동하지 않는다. 이것만으로 rank별 초기화/optimizer 동역학까지 같아지는 것은 아니다.
B. Shared attention r32와 shared attention+MLP r12/alpha24는 둘 다786,432 parameters이다. 같은 budget에서 MLP 포함 효과를 검증할 수 있다.
C. Full vision attention+MLP r8을 K1/K3 모두 비교해 adaptation 범위를 넓혔을 때 loop 차이가 바뀌는지 본다. 먼저 작은 동일 학습 예산의 pilot을 사용하고, 유망한 조건만100K로 확장한다.
기존 K1 점수와 추가 학습한 K3만 비교해서는 안 된다. 각 조건에서 backbone/init/function, 데이터 순서, budget, precision, checkpoint 선택 절차를 맞춰야 한다. 최종평가는 새 확인용 holdout 및 여러 seed로 보강한다.

9. 재현

  PYTHONPATH=src .venv/bin/python scripts/diagnose_lora.py
  .venv/bin/python scripts/count_lora_scope.py
  PYTHONPATH=src .venv/bin/python scripts/profile_lora_scope.py --scope current
  PYTHONPATH=src .venv/bin/python scripts/profile_lora_scope.py --scope shared_rank32
  PYTHONPATH=src .venv/bin/python scripts/profile_lora_scope.py --scope all_blocks
  artifacts/analysis_env/bin/python scripts/report_lora_diagnosis.py

GPU 작업은 순차 실행하며 공통 GPU lock을 사용한다. Raw evidence는 results.json,
scope_counts.json, memory_*.json, summary.json에 저장했다.
'''
(OUT/'analysis_ko.txt').write_text(text)
print(json.dumps(summary,indent=2))
