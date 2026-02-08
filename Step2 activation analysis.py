"""
Step 2: 레이어별 Activation Magnitude 분석 (Pruning 후보 선정)
- 각 레이어의 입력/출력 activation 크기를 측정
- 레이어 간 코사인 유사도 계산 (입력 vs 출력)
- 유사도가 높은 레이어 = 기여도가 낮음 → pruning 후보
- Angular distance 기반 레이어 중요도 순위 출력
"""

import torch
import numpy as np
import json
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

# ============================================================
# 설정
# ============================================================
MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"  # 또는 "./base_model"
NUM_SAMPLES = 64          # 분석에 사용할 샘플 수
MAX_SEQ_LEN = 512         # 시퀀스 최대 길이
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 1. 모델 로드
# ============================================================
print("=" * 70)
print("[Step 2] Activation Magnitude 분석")
print("=" * 70)

print("\n[INFO] 모델 로드 중...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map=DEVICE,
    trust_remote_code=True,
)
model.eval()

# 패딩 토큰 설정
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ============================================================
# 2. Calibration 데이터 준비
# ============================================================
print("[INFO] 분석용 데이터 로드 중...")

ds = load_dataset("LGAI-EXAONE/MANTA-1M", split=f"train[:{NUM_SAMPLES}]")

texts = []
for example in ds:
    text = tokenizer.apply_chat_template(
        example["conversations"],
        add_generation_prompt=True,
        tokenize=False,
    )
    texts.append(text)

print(f"[INFO] {len(texts)}개 샘플 준비 완료")

# ============================================================
# 3. Hook 등록 - 레이어별 activation 수집
# ============================================================
print("[INFO] Activation hook 등록 중...")

# 모델의 레이어 리스트 찾기
def find_layers(model):
    """모델에서 transformer 레이어 리스트를 찾는 함수"""
    for name, module in model.named_modules():
        # ModuleList이고 길이가 충분한 것 (레이어 수)
        if isinstance(module, torch.nn.ModuleList) and len(module) >= 20:
            return name, module
    
    # 대안: named_children으로 탐색
    for name, child in model.named_children():
        for subname, subchild in child.named_children():
            if isinstance(subchild, torch.nn.ModuleList) and len(subchild) >= 20:
                return f"{name}.{subname}", subchild
    
    return None, None

layer_path, layers = find_layers(model)
if layers is None:
    # 직접 경로 지정 (EXAONE 구조에 맞게)
    try:
        layers = model.model.layers
        layer_path = "model.layers"
    except:
        try:
            layers = model.transformer.h
            layer_path = "transformer.h"
        except:
            raise RuntimeError("모델의 레이어 리스트를 찾을 수 없습니다. 모델 구조를 확인하세요.")

num_layers = len(layers)
print(f"[INFO] 발견된 레이어: {layer_path} ({num_layers}개)")

# Activation 저장용 딕셔너리
layer_inputs = defaultdict(list)   # 각 레이어의 입력
layer_outputs = defaultdict(list)  # 각 레이어의 출력

# Hook 함수
hooks = []

def make_hook(layer_idx):
    def hook_fn(module, input, output):
        # input은 tuple, 첫번째 요소가 hidden_states
        inp = input[0].detach().float()
        
        # output이 tuple인 경우 첫번째 요소
        if isinstance(output, tuple):
            out = output[0].detach().float()
        else:
            out = output.detach().float()
        
        # 배치 평균, 시퀀스 평균으로 요약
        layer_inputs[layer_idx].append(inp.mean(dim=(0, 1)).cpu())
        layer_outputs[layer_idx].append(out.mean(dim=(0, 1)).cpu())
    return hook_fn

for idx in range(num_layers):
    hook = layers[idx].register_forward_hook(make_hook(idx))
    hooks.append(hook)

# ============================================================
# 4. Forward Pass로 activation 수집
# ============================================================
print(f"[INFO] {NUM_SAMPLES}개 샘플에 대해 forward pass 수행 중...")

with torch.no_grad():
    for i, text in enumerate(texts):
        if (i + 1) % 10 == 0:
            print(f"  진행: {i+1}/{len(texts)}")
        
        inputs = tokenizer(
            text,
            return_tensors="pt",
            max_length=MAX_SEQ_LEN,
            truncation=True,
            padding=False,
        ).to(DEVICE)
        
        try:
            _ = model(**inputs)
        except Exception as e:
            print(f"  [WARN] 샘플 {i} 처리 실패: {e}")
            continue

# Hook 제거
for hook in hooks:
    hook.remove()

print("[INFO] Activation 수집 완료")

# ============================================================
# 5. 분석 1: 레이어별 Activation Magnitude
# ============================================================
print("\n" + "=" * 70)
print("[분석 1] 레이어별 Activation Magnitude (L2 Norm)")
print("=" * 70)

input_magnitudes = []
output_magnitudes = []

print(f"\n{'Layer':<8} {'Input L2':>12} {'Output L2':>12} {'변화율':>10}")
print("-" * 50)

for idx in range(num_layers):
    if len(layer_inputs[idx]) == 0:
        continue
    
    inp_mean = torch.stack(layer_inputs[idx]).mean(dim=0)
    out_mean = torch.stack(layer_outputs[idx]).mean(dim=0)
    
    inp_norm = inp_mean.norm().item()
    out_norm = out_mean.norm().item()
    
    change = (out_norm - inp_norm) / (inp_norm + 1e-8) * 100
    
    input_magnitudes.append(inp_norm)
    output_magnitudes.append(out_norm)
    
    print(f"  {idx:<6} {inp_norm:>12.4f} {out_norm:>12.4f} {change:>+9.1f}%")

# ============================================================
# 6. 분석 2: 레이어별 코사인 유사도 (입력 vs 출력)
# ============================================================
print("\n" + "=" * 70)
print("[분석 2] 레이어별 Input-Output 코사인 유사도")
print("  (높을수록 = 레이어가 입력을 거의 변화시키지 않음 = pruning 후보)")
print("=" * 70)

cos_similarities = []

print(f"\n{'Layer':<8} {'Cosine Sim':>12} {'Angular Dist':>14} {'판정'}")
print("-" * 55)

for idx in range(num_layers):
    if len(layer_inputs[idx]) == 0:
        continue
    
    inp_mean = torch.stack(layer_inputs[idx]).mean(dim=0)
    out_mean = torch.stack(layer_outputs[idx]).mean(dim=0)
    
    cos_sim = torch.nn.functional.cosine_similarity(
        inp_mean.unsqueeze(0), out_mean.unsqueeze(0)
    ).item()
    
    # Angular distance (0 = 동일, π/2 = 직교)
    angular_dist = np.arccos(np.clip(cos_sim, -1, 1))
    
    cos_similarities.append({
        "layer": idx,
        "cosine_similarity": cos_sim,
        "angular_distance": angular_dist,
    })
    
    # 판정
    if cos_sim > 0.995:
        verdict = "⚠️ 매우 높음 (pruning 1순위)"
    elif cos_sim > 0.990:
        verdict = "🔸 높음 (pruning 후보)"
    elif cos_sim > 0.980:
        verdict = "🔹 보통"
    else:
        verdict = "✅ 변화 큼 (유지)"
    
    print(f"  {idx:<6} {cos_sim:>12.6f} {angular_dist:>14.6f} {verdict}")

# ============================================================
# 7. 분석 3: 인접 레이어 간 출력 유사도
# ============================================================
print("\n" + "=" * 70)
print("[분석 3] 인접 레이어 출력 간 코사인 유사도")
print("  (높을수록 = 두 레이어가 비슷한 일을 함 = 하나 제거 가능)")
print("=" * 70)

adjacent_similarities = []

print(f"\n{'Layer i→i+1':<15} {'Cosine Sim':>12} {'Angular Dist':>14}")
print("-" * 45)

for idx in range(num_layers - 1):
    if len(layer_outputs[idx]) == 0 or len(layer_outputs[idx + 1]) == 0:
        continue
    
    out_i = torch.stack(layer_outputs[idx]).mean(dim=0)
    out_j = torch.stack(layer_outputs[idx + 1]).mean(dim=0)
    
    cos_sim = torch.nn.functional.cosine_similarity(
        out_i.unsqueeze(0), out_j.unsqueeze(0)
    ).item()
    
    angular_dist = np.arccos(np.clip(cos_sim, -1, 1))
    
    adjacent_similarities.append({
        "layer_pair": f"{idx}→{idx+1}",
        "cosine_similarity": cos_sim,
        "angular_distance": angular_dist,
    })
    
    print(f"  {idx:>3} → {idx+1:<3}      {cos_sim:>12.6f} {angular_dist:>14.6f}")

# ============================================================
# 8. 분석 4: 레이어 중요도 랭킹 (Block Influence Score)
# ============================================================
print("\n" + "=" * 70)
print("[분석 4] 레이어 중요도 랭킹 (Block Influence Score)")
print("  BI = 1 - cosine_similarity(input, output)")
print("  낮을수록 = 덜 중요 = pruning 우선 대상")
print("=" * 70)

# Block Influence Score 계산
bi_scores = []
for item in cos_similarities:
    bi = 1.0 - item["cosine_similarity"]
    bi_scores.append({
        "layer": item["layer"],
        "block_influence": bi,
        "cosine_similarity": item["cosine_similarity"],
    })

# BI score 기준 정렬 (오름차순 = 덜 중요한 것부터)
bi_sorted = sorted(bi_scores, key=lambda x: x["block_influence"])

print(f"\n{'순위':<6} {'Layer':<8} {'BI Score':>12} {'Cosine Sim':>12} {'판정'}")
print("-" * 55)

for rank, item in enumerate(bi_sorted, 1):
    layer = item["layer"]
    bi = item["block_influence"]
    cs = item["cosine_similarity"]
    
    # 첫 2개, 마지막 2개 레이어는 pruning 비추천
    if layer <= 1 or layer >= num_layers - 2:
        note = "🔒 보호 (첫/끝 레이어)"
    elif rank <= 5:
        note = "🗑️ Pruning 1순위"
    elif rank <= 10:
        note = "🔸 Pruning 2순위"
    else:
        note = ""
    
    print(f"  {rank:<4}  {layer:<6}  {bi:>12.6f} {cs:>12.6f}  {note}")

# ============================================================
# 9. Pruning 추천
# ============================================================
print("\n" + "=" * 70)
print("[추천] Layer Pruning 후보")
print("=" * 70)

# 첫 2개, 마지막 2개 제외하고 BI가 가장 낮은 레이어 선택
prunable = [item for item in bi_sorted if 2 <= item["layer"] <= num_layers - 3]
pruning_candidates = prunable[:6]  # 최대 6개 후보

print(f"\n보호 레이어: 0, 1, {num_layers-2}, {num_layers-1} (첫/마지막)")
print(f"Pruning 후보 (BI score 낮은 순):")
for item in pruning_candidates:
    print(f"  Layer {item['layer']:>2}: BI={item['block_influence']:.6f}")

print(f"\n권장: 상위 2~4개 레이어 제거 시도")
print(f"  → {num_layers}개 → {num_layers - 2}~{num_layers - 4}개 레이어")
print(f"  → 예상 파라미터 감소: {2/num_layers*100:.1f}% ~ {4/num_layers*100:.1f}%")

# ============================================================
# 10. 결과 저장
# ============================================================
results = {
    "num_layers": num_layers,
    "num_samples": NUM_SAMPLES,
    "max_seq_len": MAX_SEQ_LEN,
    "input_magnitudes": input_magnitudes,
    "output_magnitudes": output_magnitudes,
    "cosine_similarities": cos_similarities,
    "adjacent_similarities": adjacent_similarities,
    "block_influence_ranking": bi_sorted,
    "pruning_candidates": [item["layer"] for item in pruning_candidates],
}

with open("activation_analysis_results.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n✅ 분석 결과 저장: activation_analysis_results.json")

# 메모리 해제
del model
torch.cuda.empty_cache() if torch.cuda.is_available() else None
print("✅ Step 2 완료!")