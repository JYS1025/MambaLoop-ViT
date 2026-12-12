"""Build the evidence report and exportable diagnostic figure."""
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/looping_gap"
saved = json.loads((OUT/"saved_results_analysis.json").read_text())
gpu = json.loads((OUT/"gpu_diagnostics.json").read_text())
assert gpu["status"] == "complete"
assert all(gpu["weights_unchanged"].values())
assert len(gpu["variants"]) == 9 and len(gpu["gradients"]["k3_trained"]) == 8
grad = gpu["gradients"]["k3_trained"]
grad_cos = {key:st.mean(r["pair_cosines"][key] for r in grad) for key in ["1_2","1_3","2_3"]}
negative = {key:sum(r["pair_cosines"][key]<0 for r in grad) for key in grad_cos}
ratio = st.mean(r["cancellation_ratio"] for r in grad)
traces = {}
for key, variant in gpu["variants"].items():
    t = variant["traces_16"]
    traces[key] = {
        "shared_rms": [st.mean(q["shared"][j]["rms"] for q in t) for j in range(len(t[0]["shared"]))],
        "merged_cosine_to_same_adapter_k1":st.mean(q["merged_cosine_to_same_adapter_k1"] for q in t),
        "shared_token_pair_cosine": [st.mean(q["shared"][j]["token_pair_cosine"] for q in t) for j in range(len(t[0]["shared"]))],
        "shared_centered_energy_fraction": [st.mean(q["shared"][j]["centered_energy_fraction"] for q in t) for j in range(len(t[0]["shared"]))],
    }
summary = {"traces":traces,"gradient_pair_cosine_mean":grad_cos,"negative_pairs_out_of_8":negative,
           "gradient_cancellation_ratio_mean":ratio,
           "gradient_reconstruction_max_abs_error":max(q["reconstruction_max_abs_error"] for q in grad)}

# A serial diagnostic must reproduce the finished native-loop dev predictions.
reproduction = {}
for adapter, run, case, loops in [("k1_trained","gqa_k1_100k_seed42","P0",1),
                                 ("k3_trained","gqa_naive_100k_seed42","P1",3)]:
    old = json.loads((ROOT/"artifacts/runs"/run/case/"dev_step_012500.json").read_text())
    by_id = {p["questionId"]:p["prediction"] for p in old["predictions"]}
    new = gpu["variants"][f"{adapter}_K{loops}"]["predictions"]
    reproduction[adapter] = {"matched":sum(by_id[p["id"]]==p["prediction"] for p in new),"n":len(new)}
    assert reproduction[adapter]["matched"] == reproduction[adapter]["n"]
summary["native_greedy_reproduction"] = reproduction
(OUT/"diagnostic_summary.json").write_text(json.dumps(summary,indent=2)+"\n")

fig, axes = plt.subplots(2,3,figsize=(16,9),layout="constrained")
colors = {"k1":"#2463a6","k3":"#d66b20"}
dev = {}
for label,run,case in [("k1","gqa_k1_100k_seed42","P0"),("k3","gqa_naive_100k_seed42","P1")]:
    directory = ROOT/"artifacts/runs"/run/case
    points=[]
    for f in sorted(directory.glob("dev_step_*.json")):
        x=json.loads(f.read_text());points.append((x["state"]["samples_seen"]/1000,100*x["metrics"]["accuracy"]))
    dev[label]=points
    axes[0,0].plot(*zip(*points),marker="o",color=colors[label],label=f"K={1 if label=='k1' else 3}")
    rows=[json.loads(s) for s in (directory/"training.jsonl").read_text().splitlines()]
    smooth=np.convolve([r["answer_nll"] for r in rows],np.ones(500)/500,mode="valid")
    axes[0,1].plot(np.arange(500,len(rows)+1)*8/1000,smooth,color=colors[label],label=f"K={1 if label=='k1' else 3}")
axes[0,0].set(title="Matched-budget dev accuracy (1,000 QA)",xlabel="Training QA (thousands)",ylabel="Accuracy (%)")
axes[0,1].set(title="Training answer NLL (500-update mean)",xlabel="Training QA (thousands)",ylabel="NLL (answer + EOS)")
for adapter,color,label in [("untrained","#777777","Pretrained"),("k1_trained",colors['k1'],"K=1 trained"),("k3_trained",colors['k3'],"K=3 trained")]:
    vals=[gpu['variants'][f'{adapter}_K{k}']['answer_nll_128'] for k in [1,2,3]]
    axes[0,2].plot([1,2,3],vals,marker='o',color=color,label=label)
    axes[1,0].plot([1,2,3],traces[f'{adapter}_K3']['shared_rms'],marker='o',color=color,label=label)
axes[0,2].set(title="Counterfactual loop count (128 dev QA)",xlabel="Inference K (weights fixed)",ylabel="Answer NLL",xticks=[1,2,3])
axes[1,0].set(title="Shared-window state amplitude (16 dev QA)",xlabel="Recurrent pass",ylabel="Hidden-state RMS",xticks=[1,2,3])
matrix=np.eye(3)
for (i,j),key in zip([(0,1),(0,2),(1,2)],["1_2","1_3","2_3"]):matrix[i,j]=matrix[j,i]=grad_cos[key]
im=axes[1,1].imshow(matrix,vmin=-1,vmax=1,cmap='RdBu')
for i in range(3):
    for j in range(3):axes[1,1].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if abs(matrix[i,j])>.65 else 'black')
axes[1,1].set(title="Tied-LoRA gradient cosine (8 train QA)",xticks=[0,1,2],yticks=[0,1,2],xticklabels=['Pass 1','Pass 2','Pass 3'],yticklabels=['Pass 1','Pass 2','Pass 3'])
fig.colorbar(im,ax=axes[1,1],shrink=.8)
groups=saved['group_stats']['structural'];names=list(groups)
axes[1,2].barh(names,[groups[n]['k1_minus_k3_pp'] for n in names],color=['#2463a6' if groups[n]['k1_minus_k3_pp']>=0 else '#d66b20' for n in names])
axes[1,2].axvline(0,color='#444444',lw=1)
axes[1,2].set(title="Final 2K: descriptive question-type gaps",xlabel="K=1 minus K=3 (percentage points)")
for ax in [axes[0,0],axes[0,1],axes[0,2],axes[1,0]]:ax.grid(alpha=.2);ax.legend(fontsize=9)
fig.suptitle("Why naive looping trails matched Vision-LoRA SFT\nOne seed; fixed FP32 vision / NF4 frozen decoder; counterfactuals are diagnostic",fontsize=15)
fig.savefig(OUT/'diagnostic_figure.png',dpi=220)
fig.savefig(OUT/'diagnostic_figure.pdf')
plt.close(fig)

counter_table='\n'.join(f"  {a:12s} : "+' / '.join(f"K={k} {gpu['variants'][f'{a}_K{k}']['answer_nll_128']:.4f}" for k in [1,2,3]) for a in ['untrained','k1_trained','k3_trained'])
state_table='\n'.join(f"  {a:12s} : "+' -> '.join(f'{v:.3f}' for v in traces[f'{a}_K3']['shared_rms'])+f" ; merger cosine(K3,K1)={traces[f'{a}_K3']['merged_cosine_to_same_adapter_k1']:.3f}" for a in ['untrained','k1_trained','k3_trained'])
type_table='\n'.join(f"  {n:8s} N={g['n']:4d} : K1 {100*g['k1']:.2f}% / K3 {100*g['k3']:.2f}% / K1 advantage {g['k1_minus_k3_pp']:+.2f}pp" for n,g in groups.items())
negative_interpretation = (
    '일부 질문에서 음의 내적이 관찰되어 반복별 gradient 상쇄가 실제로 존재한다. 다만 8개 train 질문의 국소 진단이고, 이것이 전체 정확도 차이의 주원인이라는 인과 증명은 아니다.'
    if any(negative.values()) else
    '이 8개 질문에서는 반복별 gradient 방향 충돌이 확인되지 않았다. 따라서 gradient conflict를 성능 하락의 확인된 원인으로 제시하지 않는다.'
)
body=f'''Naive looping이 동일 예산 Vision-LoRA SFT보다 낮은 이유: 증거 기반 진단
작성일: 2026-11-09 UTC

1. 판단

현재 가장 유력한 작업 가설은 pretrained 중간 block의 단순 반복이 유용한 refinement보다 표현 변화와 downstream 적응 부담을 먼저 만들고, 제한된 shared attention LoRA 및 현재 recipe에서 그 부담에 비해 얻는 이득이 작았다는 것이다. 학습 전 반복만 추가해도 큰 성능 하락이 있고, 학습 후에도 K3의 전체 train/dev loss가 더 높다. 단순한 평가 형식 차이, 비교 예산 차이, K=1 forward 재구현 오류는 이번 점검에서 지지되지 않았다. 다만 최종 2.05pp 격차의 지배적인 원인을 단일 기제로 인과적으로 확정한 것은 아니다.
이는 현 설정에 대한 진단이다. 모든 looped architecture가 열등하다거나 Mamba gate가 개선을 보장한다는 결론은 내리지 않는다.

2. 무엇을 비교했는가

Qwen3.5-2B, vision 24 blocks, hidden 1024. Blocks 12–15를 K1에서는 1회, K3에서는 3회 실행한다. 전체 vision block 실행 수는 각각 24와 32이며, vision encoder 전체를 3번 실행한 것이 아니다.
동일 100K GQA balanced, 1 epoch, 12,500 updates, accumulation 8, seed42, LoRA rank8/alpha16/dropout0, LR3e-5, cosine decay. 학습 대상은 반복 구간 4개 block의 qkv/proj LoRA 196,608개뿐이다. Vision MLP, 나머지 vision blocks, merger, LLM은 frozen이다. Vision/LoRA FP32, frozen decoder NF4/BF16, TF32 off를 유지했다.
두 실행의 config 전체, 초기 LoRA hash, 샘플 순서, 입력 profile, LR, precision, 버전이 일치한다. source 차이는 P0에서도 검증된 두 B1 그래프 실행을 허용하는 guard 한 곳뿐이며 수학적 모델 변경은 없다.

최종 local GQA test-dev 2K:
  K1: accuracy 60.85%, 1217/2000, NLL 0.64045
  K3: accuracy 58.80%, 1176/2000, NLL 0.65806
  K1 advantage: +2.05pp; paired image bootstrap 95% CI +0.55–+3.49pp.
  Dev1K도 K1 70.10%, K3 67.10%로 같은 순위이다.
이 CI는 checkpoint를 고정했을 때 평가 이미지 불확실성만 반영한다. 학습 seed 변동은 포함하지 않는다. Final2K는 pilot 때부터 사용한 고정 subset이며 새 confirmatory holdout은 아니다.

3. 가장 강한 단서: 학습 전부터 반복이 큰 손실을 만든다

같은 final2K의 frozen reference는 native K1 54.50%, ungated K3 33.10%였다. 반복 추가만으로 -21.40pp이다. Fixed gate sigmoid(-2)=0.1192를 적용한 frozen K3는 54.05%로 원래 성능 근처를 유지했다. 단순 감쇠가 초기 손상을 줄인다는 단서이며 성능 개선 증거는 아니다.
Pilot/new final manifests는 동일한 2K QA, 정답, image ID 및 image SHA를 가진다. Frozen F0/F1/F2의 평가 fingerprint도 동일하다.

Pretrained F는 depth12 입력을 depth16 표현으로 바꾸도록 학습됐다. 그 출력을 다시 depth12 block에 넣는 F(F(H))는 원래 학습한 입력 분포와 다른 연산이다. 동일한 tensor 차원은 동일한 표현 분포를 보장하지 않는다. F(H)=H+R(H)일 때 naive recurrence는 모든 추가 residual을 gate=1로 수용한다. 이를 유용한 refinement 또는 수축 사상으로 만드는 제약은 없다.
또한 K3 함수군이 K1을 자동으로 포함하지 않는다. 같은 F를 3회 강제 실행하는 모델은 추가 2회를 선택적으로 건너뛸 방법이 없다. 추가 FLOPs가 단조로운 성능 향상을 보장하지 않는 구조적 이유이다.

4. 가중치를 고정한 새로운 교차 진단

Dev1K에서 정답/성공 여부와 무관한 SHA256 순서로 128 QA를 고정 선택했다. 전부 teacher-forced NLL을 측정하고 그중 64개는 greedy generation을 했다. Loop count만 process 안에서 바꾸었으며 optimizer는 만들지 않았다. 모든 variant의 trainable hash가 전후 동일하다. Final에는 새 개입 실험을 하지 않았다.
아래는 같은 128 QA의 NLL이며 낮을수록 좋다:
{counter_table}

각 trained checkpoint는 자기 학습 K에서의 수치와 함께 해석해야 한다. K3 checkpoint는 K1로 실행할 때보다 K3에서 더 낮은 NLL을 보인다. 반복에 맞춘 적응 자체는 이루어졌고, 이미 K3로 학습한 모델의 loop만 줄이는 처방은 이 진단에서 지지되지 않는다. K만 바꾼 checkpoint는 그 K로 새로 학습한 모델이 아니다.
중요한 표본 한계: 이 dev128에서는 native K3의 NLL 0.4616이 native K1의 0.4914보다 낮아, 전체 dev1K의 NLL 순위와 반대이다. Greedy64에서는 K1 65.625%, K3 62.5%였다. 이 작은 probe는 같은 checkpoint의 K 변화에 대한 진단용이며 모델 간 최종 우열이나 최적 K 선택에 사용하지 않는다.
Native inference K1/K3의 greedy 답변은 과거 저장된 해당 dev 답변 64/64개씩 모두 일치했다. Serial 진단이 기존 병렬 실행과 다른 답변을 만든 것이 아니다.
또한 native delegation을 우회해 반복용 manual forward를 K1로 강제 실행했다. 4개 실제 dev 이미지(3개 grid shape)에서 원본 vision의 merger 출력과 bitwise identical, 최대 absolute error 0이었다. Source에서도 patch/position metadata, block 순서, 원본 merger 및 공유 block 객체 사용을 확인했다. 이 검증이 모든 입력 geometry나 향후 다른 feature 옵션까지 보장하는 것은 아니다.

16개 dev QA에서 같은 adapter의 K1을 기준으로 추적한 shared-state RMS와 merger 출력 cosine:
{state_table}

표현 변화가 존재한다는 사실과 변화가 해롭다는 사실은 구분해야 한다. LayerNorm이 있으므로 RMS 증가 자체가 손실 원인이라는 주장은 성립하지 않는다. 학습 전 및 K1 checkpoint에 반복을 추가할 때에는 방향 변화와 task NLL 악화가 함께 관찰된다. 그러나 K3로 학습한 checkpoint는 K를 늘릴 때 이 probe의 NLL이 좋아졌다. K3 학습은 RMS 증가도 일부 줄였다. 따라서 학습 후에도 반복 자체가 항상 유해하다거나 표현 drift가 제어되지 않았다는 해석은 과하다.
K1 SFT도 pretrained 표현을 바꾸므로 pretrained와 가깝다는 것만으로 좋은 표현이라고 평가하지 않는다. Token pair cosine과 centered-energy도 diagnostic_summary.json에 저장했다. K3-trained의 세 번째 shared state는 평균 token-pair cosine 약0.346, centered-energy fraction 약0.871이다. 모든 token이 같은 표현으로 붕괴했다는 증거는 없으며, 이 지표만으로 semantic 정보 보존/손실을 판정하지 않는다.

5. 적응 범위와 최적화 부담

현재 학습 가능한 19.7만 개는 공유 attention의 low-rank 변화뿐이다. 첫 pass의 pretrained 변환을 유지하면서 두 번째/세 번째 pass에서는 적절한 refinement를 수행해야 하지만, loop-step embedding, question conditioning, gate, cross-loop readout은 없다. 특히 각 pass의 MLP와 반복 이후의 8개 blocks 및 merger가 frozen이어서 새로운 입력 분포에 맞춰 함께 적응하기 어렵다는 가설이 있다.
이 용량/위치 제약이 성능 차이의 어느 비율을 설명하는지는 아직 분리 실험하지 않았다. LoRA가 전혀 학습되지 않았다는 설명은 지지되지 않는다. 최종 adapter의 실제 delta-W norm이 유한하고 0이 아니며, 새로운 backward 진단에서 모든 trainable gradient가 연결돼 있다.

100K 동일 실행 안의 dev accuracy trajectory:
  10K: K1 65.3 / K3 64.5
  30K: K1 68.8 / K3 66.4
  50K: K1 69.4 / K3 66.4
 100K: K1 70.1 / K3 67.1
마지막 1,000 update의 평균 train NLL은 K1 0.46695 / K3 0.49042이다. K3가 train loss는 더 낮고 dev만 나빠지는 전형적인 과적합 패턴은 관찰되지 않는다. 다만 이는 시간에 따라 다른 train 질문을 처리하며 얻은 평균이지, 동일한 고정 train probe에 대한 최종 비교는 아니다.
후반 gradient clipping은 두 모델 모두 거의 매 step 발생한다. K3의 gradient norm이 더 크지만 AdamW에서 이를 그대로 더 작은 유효 학습률 또는 발산으로 해석할 수는 없다. LR/warmup/clipping의 K별 적합성은 미검증이다. 100K 뒤 추가 학습만으로 격차가 닫힌다는 근거도 아직 없다.

Shared LoRA의 각 pass gradient를 8개 train QA에서 분해했다. Pass별 contribution의 합을 실제 autograd gradient와 대조했다.
  평균 pair cosine: {json.dumps(grad_cos)}
  음의 cosine 질문 수/8: {json.dumps(negative)}
  평균 ||sum(g_t)|| / sum(||g_t||): {ratio:.4f}
  gradient 재구성 최대 absolute error: {summary['gradient_reconstruction_max_abs_error']:.8g}
{negative_interpretation}
이 검사는 마지막 checkpoint의 국소 gradient이며 전체 학습 중의 gradient 동역학을 재구성한 것은 아니다.

6. 어떤 답변이 나빠졌는가

Final2K에서 두 모델 모두 정답 1107개, 둘 다 오답 714개, K1만 정답 110개, K3만 정답 69개였다. K3에는 유용한 변화도 있으나 기존 정답을 잃는 경우가 더 많았다.
{type_table}

Semantic rel 질문 846개에서 K1 50.35%, K3 47.52%로 net24개의 손실이 있다. Query의 net24개와는 겹치는 분류이므로 합산하지 않는다. Compare는 K3가 낫지만 표본82개에 불과하고 이미지 bootstrap CI가 0을 포함한다. Subgroup 결과는 탐색적이며 다중 비교 보정이 없다.
양쪽 모두 generation cap/빈 답변 0개, 대소문자·구두점 제거로 새로 구제되는 정답 0개였다. 평균 생성 길이도 4.206 vs4.2005 tokens로 사실상 같다. 따라서 이번 41개 차이를 answer formatting이나 길이 제한으로 설명하기 어렵다. Synonym/동의어 판정은 별도 metric으로 바꾸지 않았다.

7. 선행연구 및 gate pilot과의 관계

LoopLook은 단순 반복과 다른 구조이다. 질문 조건화, loop-step embedding, token-wise multi-loop fusion, adaptive exit를 사용하며 vision LoRA와 새 모듈을 학습한다. Qwen3-VL-4B의 vision LoRA는 3.15M, 총 trainable은 10.6M이다. 우리 0.197M와 backbone/범위가 다르다. 100K Visual CoT, 1 epoch, batch8을 사용하므로 질문 수를 맞추었다고 구조와 감독 정보가 같아지지는 않는다.
출처: https://arxiv.org/html/2610.30824v1#A3

우리 100K의 supervised token은 EOS 포함 QA당 평균 {saved['supervised_tokens_mean']:.4f}개이며, EOS를 제외한 평균은 {saved['supervised_tokens_mean']-1:.4f}개이다. 총 222,170 token이다. 동일한 질문 수는 동일한 task 다양성이나 target-token 예산을 뜻하지 않는다. LoopLook의 실제 평균 target 길이는 확인하지 않았으므로 수치 비율을 주장하지 않는다.
LoopUS도 pretrained block 재사용의 drift를 논의하며 선택적 감쇠와 별도 학습 구조를 사용한다. 그 논문의 LLM 결과가 우리 vision recurrence에서 자동으로 재현된다는 근거는 아니다. Sigmoid interpolation 자체도 전역 수축이나 정확도 증가를 보장하지 않는다.
출처: https://arxiv.org/html/2605.11011v1#S3.SS1

기존 10K pilot final 정확도는 K1 55.50%, naive55.15%, fixed gate55.05%, learned scalar55.15%, token-LSTM55.15%였다. Gate가 학습 전 손상을 줄였다는 것과 SFT보다 좋은 refinement를 배웠다는 것은 다르다.
Pilot dev8개에서 learned scalar는 초기0.1192에서0.1064, LSTM gate는 두 추가 update에서 평균0.0958/0.0818이었다. 추가 update를 크게 받아들이지 않는 경향의 제한된 단서이다. 8개 heatmap으로 전체 분포를 확정하지 않는다. Mamba gate는 이 100K 결과에서 검증된 모델이 아니다.

8. 가능성을 낮춘 설명과 아직 남은 설명

낮아진 가능성: 서로 다른 학습 데이터/업데이트/LR, 잘못된 K1 forward 복제, LoRA가 전혀 학습되지 않음, frozen LLM에서 gradient 단절, 답변 formatting/cap.
남은 유력 설명: pretrained F를 무조건 반복할 때의 유해한 표현 변화, shared-only LoRA의 보정 범위 부족, 반복별 역할을 구분하거나 기존 상태를 보존하는 장치 부족.
남은 미검증 설명: window12–15와 K3 선택의 부적합, K3에 맞지 않는 LR/schedule, 짧은 GQA supervision 및 저해상도에서의 제한된 추가 이득, loop와 NF4 decoder 사이의 상호작용.
NF4와 입력 해상도는 두 실험에서 동일하므로 직접적인 설정 차이가 아니다. 다만 loop로 달라진 표현에 대한 양자화 민감도 같은 상호작용은 BF16 decoder 대조 실험 없이 배제할 수 없다. 이번 진단에서는 precision을 바꾸지 않았다.

9. 다음 검증 우선순위 — 새 본학습은 이번 분석에서 제출하지 않음

A. K1, naive K2/K3, near-closed scalar/MLP gate를 같은 작은 학습 예산으로 비교한다. Gate가 단순히 K1을 보존하는지, K1 SFT보다 좋은 유용한 update를 배우는지 분리한다. Post-hoc K2 inference는 K2 학습 대조군을 대신하지 못한다.
B. LoRA scope(shared-only / shared+selected post blocks) × K(1/3) 대조로 adaptation 범위 가설을 검증한다. 각 scope에서 K1/K3의 학습 파라미터와 데이터/탐색 예산을 맞춘다. 모든 production precision을 유지한다.
C. Qwen3.5 자체의 layer similarity 및 작은 window sweep으로 위치를 선택하고, loop count별 LR/schedule을 같은 tuning 예산으로 점검한다. 현재12–15가 최적이라는 증거는 없다.
D. 그 뒤 Mamba와 MLP/Conv gate의 parameter/compute-matched 비교를 진행한다. 단순 gate 보존 효과, 추가 파라미터 효과, 추가 spatial mixing 효과를 분리한다. Fixed dev에만 설정 선택을 하고 새 확인용 holdout과 복수 seed로 최종 검증한다.

10. 재현 파일

CPU paired analysis: scripts/analyze_looping_gap.py
CPU adapter/subgroup analysis: scripts/analyze_looping_adapters.py
GPU read-only diagnostic: scripts/diagnose_looping_gap.py
Report/figure export: scripts/report_looping_gap.py
기존 학습 source/config/checkpoint는 수정하지 않았다.

Run from repository root:
  .venv/bin/python scripts/analyze_looping_gap.py
  .venv/bin/python scripts/analyze_looping_adapters.py
  PYTHONPATH=src .venv/bin/python scripts/diagnose_looping_gap.py
  artifacts/analysis_env/bin/python scripts/report_looping_gap.py

Raw evidence: saved_results_analysis.json, protocol_audit.json, gpu_diagnostics.json,
diagnostic_summary.json, adapters_and_subgroups.json, pilot_gate_diagnostics.json.
Figure: diagnostic_figure.png / diagnostic_figure.pdf.
'''
(OUT/'analysis_ko.txt').write_text(body)
print(json.dumps(summary,indent=2))
print('Report:',OUT/'analysis_ko.txt')
