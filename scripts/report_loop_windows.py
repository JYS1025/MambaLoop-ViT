"""Export window placement evidence, uncertainty, figures and Korean report."""
import json
import statistics as st
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/window_diagnosis'
x=json.loads((OUT/'results.json').read_text())
assert x['status']=='complete' and x['parameters_unchanged']
assert len(x['variants'])==13 and len(x['dev_ids'])==256
native=x['variants']['native'];current=x['variants']['current12_15']
images=sorted(set(x['dev_image_ids']));image_idx={name:i for i,name in enumerate(images)}
group=np.array([image_idx[name] for name in x['dev_image_ids']]);counts=np.bincount(group)
boot=np.random.default_rng(42).integers(0,len(images),(2000,len(images)))


def bootstrap_loss(losses):
    totals=np.bincount(group,weights=np.asarray(losses),minlength=len(images))
    values=totals[boot].sum(1)/counts[boot].sum(1)
    return np.quantile(values,[.025,.975]).tolist()


def contrast(a,b):
    delta=np.asarray(a)-np.asarray(b)
    return {'difference':float(delta.mean()),'ci95':bootstrap_loss(delta)}


calib_boot=np.random.default_rng(42).integers(0,128,(2000,128))
geometry={}
for adapter,g in x['geometry'].items():
    data=np.load(OUT/f'layer_geometry_{adapter}.npz')
    samples=data['patch_cka'];mean=samples.mean(0)
    assert samples.shape==(128,25,25) and np.isfinite(samples).all()
    adjacent=np.stack([samples[:,i+1,i+2] for i in range(23)],axis=1)
    adjacent_ci=np.quantile(adjacent[calib_boot].mean(1),[.025,.975],axis=0)
    windows={}
    for value in x['variants'].values():
        start,stop=value['start'],value['stop_exclusive'];length=stop-start
        key=f'{start}_{stop-1}'
        if key in windows:continue
        sub=samples[:,start+1:stop+1,start+1:stop+1]
        scores=(sub.sum((1,2))-np.trace(sub,axis1=1,axis2=2))/(length*(length-1))
        windows[key]={'within_output_coherence':float(scores.mean()),
                      'coherence_ci95':np.quantile(scores[calib_boot].mean(1),[.025,.975]).tolist(),
                      'min_internal_adjacent':float(min(mean[i+1,i+2] for i in range(start,stop-1))),
                      'endpoint_cka':float(mean[start,stop]),
                      'entry_transition_cka':float(mean[start,start+1]),
                      'same_rank_shared_attention_lora_parameters':6*1024*8*length}
    geometry[adapter]={'windows':windows,'adjacent_mean':adjacent.mean(0).tolist(),
                       'adjacent_ci95':adjacent_ci.tolist(),
                       'mean_biased_vs_u_centered_absolute_difference':float(np.abs(data['patch_cka_biased'].mean(0)-mean).mean())}
variants={}
for name,v in x['variants'].items():
    traces=v['traces_16']
    variants[name]={
        'range_inclusive':[v['start'],v['stop_exclusive']-1],'K':v['loops'],'group_layers':v['group_layers'],
        'block_executions':v['total_block_executions'],'answer_nll':v['answer_nll'],
        'nll_ci95':bootstrap_loss(v['losses']),
        'versus_native':contrast(v['losses'],native['losses']),
        'versus_current':contrast(v['losses'],current['losses']),
        'merged_cosine_to_native_mean_16':st.mean(t['merged_cosine_to_native'] for t in traces),
        'seconds_per_qa':v['seconds']/v['questions'],
        'group_rms_ratio_last_to_entry_mean_16':st.mean(t['pass_output_rms'][-1]/t['group_input_rms'] for t in traces),
        'loop_only_rms_ratio_last_to_first_pass_mean_16':st.mean(t['pass_output_rms'][-1]/t['pass_output_rms'][0] for t in traces),
    }
fixed_names=['early0_3','early4_7','mid8_11','current12_15','late16_19','tail20_23']
ranked=sorted(fixed_names,key=lambda k:variants[k]['answer_nll'])
rank_current=ranked.index('current12_15')+1
dynamic_raw=json.loads((OUT/'trained_dynamics.json').read_text())
assert dynamic_raw['status']=='complete'
dynamics={}
for adapter,rows in dynamic_raw['variants'].items():
    dynamics[adapter]={'delta3_over_delta2_mean':st.mean(r['delta3_over_delta2'] for r in rows),
                       'relative_updates_mean':[st.mean(r['relative_update_norms'][i] for r in rows) for i in range(3)],
                       'rms3_over_rms1_mean':st.mean(r['pass_output_rms'][2]/r['pass_output_rms'][0] for r in rows),
                       'merged_cosine_to_same_adapter_K1_mean':st.mean(r['merged_cosine_to_same_adapter_K1'] for r in rows)}
summary={'scope':'Exploratory frozen-pretrained dev256 interventions, not retrained-window accuracy',
         'dev_images':len(images),'geometry':geometry,'variants':variants,
         'current_window_dynamics_16':dynamics,
         'fixed_4layer_K3_ranking':ranked,'current_rank_among_six':rank_current,
         'ci_scope':'Paired image bootstrap, 2000 repeats seed42; conditional on weights; no multiple-comparison correction'}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
cuts=[p['right_block'] for p in x['geometry']['pretrained']['weakest_adjacent_output_pairs'][:2]]
for ax,adapter,title in zip(axes,['pretrained','k1_sft','k3_sft'],['Pretrained','K=1 trained adapter: native path','K=3 trained adapter: one-pass probe']):
    matrix=np.array(x['geometry'][adapter]['mean_patch_cka'])[1:,1:]
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap='magma',origin='upper')
    for cut in cuts:ax.axvline(cut-.5,ls='--',color='white',lw=.8);ax.axhline(cut-.5,ls='--',color='white',lw=.8)
    ax.add_patch(Rectangle((11.5,11.5),4,4,fill=False,color='#00d4ff',lw=2))
    ax.set(title=title,xlabel='Block output (zero-based)',ylabel='Block output (zero-based)',xticks=[0,4,8,12,16,20,23],yticks=[0,4,8,12,16,20,23])
fig.colorbar(im,ax=axes,shrink=.75,label='Mean per-image U-centered linear CKA')
fig.suptitle('Layer geometry on 128 unique train images\nCyan: current blocks 12-15; dashed: two weakest adjacent output boundaries',fontsize=14)
fig.savefig(OUT/'layer_cka.png',dpi=220,bbox_inches='tight');fig.savefig(OUT/'layer_cka.pdf',bbox_inches='tight');plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
labels=[f"{variants[k]['range_inclusive'][0]}-{variants[k]['range_inclusive'][1]}" for k in fixed_names]
values=np.array([variants[k]['answer_nll'] for k in fixed_names])
intervals=np.array([variants[k]['nll_ci95'] for k in fixed_names])
axes[0,0].bar(labels,values,color=['#d66b20' if k=='current12_15' else '#2463a6' for k in fixed_names])
axes[0,0].errorbar(np.arange(6),values,yerr=np.maximum(0,np.vstack([values-intervals[:,0],intervals[:,1]-values])),fmt='none',color='black',capsize=3)
axes[0,0].axhline(native['answer_nll'],ls='--',color='#555555',label='Native K=1')
axes[0,0].set(title='Placement: 4 layers, K=3, 32 block executions',xlabel='Repeated block range (inclusive)',ylabel='Frozen-pretrained answer NLL');axes[0,0].legend()
for prefix,names,color in [('4 layers: 12-15',['current12_15_K2','current12_15'],'#d66b20'),
                           ('8 layers: 12-19',['wide12_19','wide12_19_K3'],'#2463a6')]:
    vals=[variants[k]['answer_nll'] for k in names]
    axes[0,1].plot([2,3],vals,marker='o',label=prefix,color=color)
    for k,y in zip(names,vals):axes[0,1].annotate(f"{variants[k]['block_executions']} blocks",(variants[k]['K'],y),xytext=(5,5),textcoords='offset points',fontsize=9)
axes[0,1].axhline(native['answer_nll'],ls='--',color='#555555')
axes[0,1].set(title='Group length and loop count',xlabel='K',ylabel='Frozen-pretrained answer NLL',xticks=[2,3],xlim=(1.9,3.3),ylim=(.65,2.02));axes[0,1].legend()
for adapter,label,color in [('pretrained','Pretrained','#777777'),('k1_sft','K1 adapter','#2463a6'),('k3_sft','K3 adapter','#d66b20')]:
    y=geometry[adapter]['adjacent_mean'];axes[1,0].plot(np.arange(23)+.5,y,label=label,color=color)
axes[1,0].axvspan(12,15,color='#00d4ff',alpha=.15,label='Current internal transitions')
axes[1,0].set(title='Similarity between adjacent block outputs',xlabel='Between block i and i+1',ylabel='U-centered CKA',ylim=(0,1.02));axes[1,0].legend(fontsize=8)
for name,label in zip(fixed_names,labels):
    s,t=variants[name]['range_inclusive'];score=geometry['pretrained']['windows'][f'{s}_{t}']['within_output_coherence']
    axes[1,1].scatter(score,variants[name]['answer_nll'],color='#d66b20' if name=='current12_15' else '#2463a6')
    axes[1,1].annotate(label,(score,variants[name]['answer_nll']),xytext=(4,3),textcoords='offset points',fontsize=9)
axes[1,1].set(title='Similarity alone does not establish task utility',xlabel='Within-window CKA (4-layer windows)',ylabel='Frozen-pretrained answer NLL',xlim=(.48,1.03),ylim=(.88,2.35))
for ax in axes.flat:ax.grid(alpha=.2)
fig.suptitle('Loop-window diagnostics: same pretrained weights, FP32 vision, NF4 frozen decoder\nDev256 NLL; windows are not retrained models',fontsize=14)
fig.savefig(OUT/'window_sweep.png',dpi=220,bbox_inches='tight');fig.savefig(OUT/'window_sweep.pdf',bbox_inches='tight');plt.close(fig)

table='\n'.join(f"  {name:21s} blocks={v['range_inclusive'][0]}–{v['range_inclusive'][1]}, K={v['K']}, executions={v['block_executions']}, NLL={v['answer_nll']:.4f}, delta_vs_current={v['versus_current']['difference']:+.4f}, CI95={v['versus_current']['ci95']}" for name,v in variants.items())
coherence='\n'.join(f"  blocks{s}–{t}: CKA={geometry['pretrained']['windows'][f'{s}_{t}']['within_output_coherence']:.4f}, CI95={geometry['pretrained']['windows'][f'{s}_{t}']['coherence_ci95']}" for s,t in [variants[k]['range_inclusive'] for k in fixed_names])
weak='\n'.join(f"  block{i}→{i+1}: mean={geometry['pretrained']['adjacent_mean'][i]:.4f}, CI95={[geometry['pretrained']['adjacent_ci95'][0][i],geometry['pretrained']['adjacent_ci95'][1][i]]}" for i in [9,22])
dynamic_table='\n'.join(f"  {adapter}: ||delta3||/||delta2||={v['delta3_over_delta2_mean']:.3f}, RMS3/RMS1={v['rms3_over_rms1_mean']:.3f}, relative updates={v['relative_updates_mean']}" for adapter,v in dynamics.items())
diagnosis=(
    '같은4개 layer·K3의6개 coarse 위치 중 현재12–15가 가장 낮은 초기 NLL이었다. 현재 위치를 명백히 잘못 고른 것이 원인이라는 설명은 이 sweep에서 지지되지 않는다.'
    if rank_current==1 else
    f'같은4개 layer·K3의6개 coarse 위치에서 현재12–15의 초기 NLL 순위는{rank_current}위였다. 범위를 바꾸어 초기 손상을 줄일 여지가 있다. 이 순위는 각 위치를 재학습한 뒤의 정확도 순위가 아니다.'
)
body=f'''반복 구간의 위치·길이 진단
작성일: 2026-11-11 UTC

1. 판단

반복 범위가 원인일 가능성을 위치, 길이, loop 횟수, LoRA 위치 결합으로 나누어 점검했다. 현재12–15가 큰 표현 경계를 가로지르는 구간이라는 증거는 없다. 그러나 구조적으로 일관된 구간이라는 것만으로 반복에 적합하거나 최적이라고 결론낼 수는 없다.
{diagnosis}
이번 실험은 원인 진단이다. 범위를 바꿔100K 재학습한 모델의 정확도는 아직 비교하지 않았다. 기존 final2K에는 새 개입을 하지 않았다.

2. 실제 코드에서의 범위

Qwen3.5-2B vision은24 blocks이다. start=12,stop=16은 zero-based inclusive12–15의4개 block이며 stop은 exclusive이다. E_pre는0–11, E_post는16–23이다. K3에서는 전체 block 실행 수가24+4*(3-1)=32이다.
원본 block 객체와 공간 위치 metadata를 그대로 재사용한다. Qwen3.5의 이 vision 구현에는 Qwen2.5처럼 block별 window/full-attention index를 번갈아 선택하는 경로가 없으며 deepstack_visual_indexes도 비어 있다. 현재 구간이 attention 주기나 중간 feature 추출 경로를 잘못 절단한 증거는 발견하지 못했다.

3. 자기 backbone의 표현 경계: label-free CKA

Train에서 정답과 무관한 hash로 서로 다른 이미지128개를 선택했다. 이미지마다 동일한 최대128개 patch 위치를 모든 layer에서 추적했다. Pretrained, K1 SFT adapter, K3 SFT adapter의 native one-pass 경로를 각각 분석했다. K3 adapter의 native 경로는 구조 관찰용이며 그 모델의 실제 K3 inference를 뜻하지 않는다.
정규 centered linear CKA와 Gram diagonal 영향을 보정하는 U-centered CKA를 모두 저장했다. Model은FP32이며 CKA 수치 계산만FP64이다. Self/scale/translation/orthogonal-transform invariance 검사도 통과했다. 공간 patch는 독립 표본이 아니므로 U-statistic의 통계적 불편성 자체를 주장하지 않는다.
서로 다른 train 이미지 단위 bootstrap으로 요약한 주요 경계:
{weak}

같은4-layer 구간의 내부 output 유사도:
{coherence}
현재12–15는9→10과22→23의 큰 경계 사이에 위치한다. 현재 구간 내부의 최소 adjacent CKA도{geometry['pretrained']['windows']['12_15']['min_internal_adjacent']:.4f}이다. 위치 자체가 명백한 phase-crossing 오류라는 진단은 지지되지 않는다.
반면8–11은9→10 경계를 포함하고20–23은22→23 경계를 포함한다. 모든4-layer window를 기능적으로 같다고 취급할 수 없다. 이 경계가 반드시 특정 semantic 기능을 의미한다고까지 해석하지 않는다.
두 patch-level estimator 모두9→10과22→23을 가장 약한 두 adjacent link로 검출했다. 이미지별 token 평균을 사용한 image-pooled CKA에서는22→23만 큰 경계이며9→10은 두드러지지 않는다. 따라서9→10은 주로 patch 관계 geometry의 변화로 해석하며, 모든 metric에서 공통인 절대적 기능 경계로 주장하지 않는다. 현재12–15의 내부 불연속을 지지하지 않는다는 결론은 이 차이와 무관하게 유지된다.
CKA는 표현 geometry 지표이다. 스케일/직교 변환에 둔감하므로 입력 좌표계가 반복 block에 적합한지, 정답 정보가 좋아지는지 보장하지 않는다. 작은 shared image set의 그림만으로 최적 구간을 정하지 않는다.
CKA 출처: https://proceedings.mlr.press/v97/kornblith19a.html

4. 위치·길이를 바꾼 task-loss 개입

Dev1K에서 정답과 무관한 고정 hash로256 QA({len(images)} images)를 선택했다. 모든 조건에 같은 CPU image encoding을 재사용했다. 가중치는 pretrained로 고정했고 LoRA B가 모두0임을 확인했다. 따라서 학습된 LoRA의 위치 변경 또는 반복 적용 횟수 변화로 인한 효과를 제거한 초기 삽입 실험이다. Optimizer는 사용하지 않았다.
{table}
NLL은 answer+EOS의 teacher-forced loss이며 정확도가 아니다. CI는 평가 이미지 단위2,000회 paired bootstrap, seed42이다. Train seed 불확실성 및 다중 비교 선택 효과는 포함하지 않는 탐색적 결과이다.

5. 비교에서 분리해야 하는 것

같은길이4·K3의6개 위치는 모두32회 backbone block 실행이다. 이 비교는 pretrained 모델에서 반복 위치를 바꾸는 영향을 본다. 정확한 전체 FLOPs 동일성을 주장하는 대신 실제 block 실행 수와 측정 시간을 기록했다.
길이4/K3와 길이8/K2는 모두32회 실행으로, 추가 실행 예산이8개로 같다. 다만 K도 달라지므로 순수 length-only ablation은 아니다. 길이4/8 × K2/3의 작은 grid를 추가해 양쪽 변화를 확인했다.
연산 순서도 달라진다. A=blocks12–15, B=blocks16–19라 두면 현재4-layer/K3는 A→A→A→B, 8-layer12–19/K2는 A→B→A→B이다. 둘 다 이 구간에서16개 block을 실행하지만 같은 사전학습 변환을 어떤 순서로 재사용하는지가 다르다.
논문과 비슷한10–22는13개 block이다. K2에서도37회 실행이고 K3라면50회 실행이다. 현재4개/K3의32회와 단순히 비교하면 계산량 차이가 섞인다.
학습 전 손상이 적은 window는 초기 적응 부담을 줄일 후보이다. 가장 덜 손상된 window가 학습 후 가장 좋은 refinement를 제공한다는 보장은 없다. 초기 표현 보존과 task-driven 개선은 구분해야 한다.

현재12–15에 대한 같은dev16 vision-only 동역학 검사:
{dynamic_table}
이 ratio는2→3번째 pass의 제안 변화 크기와 state 크기를 요약한 것이며 정확도 또는 수렴의 증명이 아니다. 학습 전/학습 후를 구분해 해석한다. 더 큰 norm 변화가 언제나 더 큰 task loss를 의미하지도 않는다. 같은16개에서 late16–19의 RMS3/RMS1은{variants['late16_19']['loop_only_rms_ratio_last_to_first_pass_mean_16']:.3f}로 current12–15의{variants['current12_15']['loop_only_rms_ratio_last_to_first_pass_mean_16']:.3f}보다 컸지만 frozen NLL은 더 낮았다.

6. LoopLook과의 정확한 차이

LoopLook은 centered linear CKA로 후보를 찾은 뒤 downstream window sweep으로 선택한다. Qwen3-VL-4B의 선택 구간은10–22(13 layers)이고, 보고된 표현 구간은0–9/10–22/23이다. Qwen3.5 결과를 보고한 것은 아니다.
Qwen2.5-VL-3B의 Table6은 같은14-layer 길이에서17–30의3개 benchmark 평균68.5,14–27의63.2,0–13의67.2,3–16의67.8을 보고한다. 범위에 따른 민감성의 근거이지만 GQA 정확도나 우리 모델의 변화량으로 옮길 수 없다. 질문 조건화·modulation·융합을 유지한 논문의 결과와 frozen naive 삽입 실험도 다르다.
출처: https://arxiv.org/html/2610.30824v1 (Table6, AppendixA)
우리12–15는 논문의 Qwen3-VL 구간 안에 들어간다. 따라서 단순히 중간이어서 위치가 틀렸다고 말할 근거는 없고, 짧은 부분 변환을 여러 번 재사용하는 방식의 적합성을 따로 검증해야 한다.

7. 현재 code의 중요한 결합: window와 LoRA targets

model_runtime.py는 같은 config start/stop을 inject_shared_vision_lora와 LoopSpec 모두에 전달한다. 따라서 현재 코드에서 범위를 옮겨 새로 학습하면 반복 위치와 LoRA 위치가 동시에 바뀐다. 범위를 늘리면 파라미터 수도 늘어난다.
현재 attention-only LoRA의 parameter 수는 L*r*((D+3D)+(D+D))=6*L*r*D이다. D1024,r8에서 길이4/8/13은 각각196,608 /393,216 /638,976개이다.
현재 K1 대조군의 LoRA는12–15에 있다. 새로운 window의 K3만 재학습해서 그 K1 점수와 비교하면 loop 위치 효과와 SFT 위치 효과가 섞인다. 학습된 기존 K3 checkpoint의 window만 옮겨 성능을 재는 것도, 해당 window로 학습한 모델의 비교를 대신하지 못한다.
기존12–15 K1/K3의 비교 자체는 LoRA 범위가 같아 유효하다. 이 결합은 앞으로 window를 바꾸는 대조 실험을 설계할 때 분리해야 할 요소이다.

8. 필요한 다음 통제 실험

우선 LoRA target을 window와 분리해 고정하는 편이 명확하다. 예를 들어 전체24개 block attention+MLP r8은3,145,728개로 고정하고, loop start/stop만 바꾼다. 직전 memory preflight에서 현재 구간 K3의 이 구성은 peak reserved10.68GiB였지만 다른 길이 조건은 다시 측정한다.
공통 K1, 현재12–15/K3, 초기 안정성과 CKA로 고른 다른4-layer/K3 후보, 길이8/K2를 작은 동일 학습 예산으로 비교한다. 같은 decoder precision, 데이터 순서, optimizer budget, checkpoint 선택 절차를 유지한다. 유망한 조건만100K 및 새로운 확인용 holdout·추가 seed로 확장한다.
기존 shared-only LoRA 방식을 유지한다면 각 window마다 LoRA 범위가 같은 K1/K3 pair를 새로 학습해 loop로 얻는 증분을 비교해야 한다. 범위를 바꾼 K3의 절대 점수만으로 원인을 단정하지 않는다.

9. 재현·무결성

  PYTHONPATH=src .venv/bin/python scripts/diagnose_loop_windows.py
  PYTHONPATH=src .venv/bin/python scripts/trace_window_dynamics.py
  artifacts/analysis_env/bin/python scripts/report_loop_windows.py

Results: results.json, summary.json, layer_geometry_*.npz.
Figures: layer_cka.png/pdf, window_sweep.png/pdf.
기존 source/config/checkpoint는 수정하지 않았다. 모든 intervention 뒤 parameter hash가 동일함을 검증했다. 기존 checkpoint 파일 hash도 검사한다. GPU 작업은 공통 exclusive lock을 사용했다.
'''
(OUT/'analysis_ko.txt').write_text(body)
print('Current rank among six:',rank_current,'Ranking:',ranked)
print(table)
