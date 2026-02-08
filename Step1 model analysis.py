"""
Step 1: EXAONE-4.0-1.2B 모델 구조 및 레이어별 파라미터 분석
- 모델 로드 후 각 레이어/모듈별 파라미터 수, 크기, dtype 확인
- 파라미터 분포 시각화용 데이터 출력
"""

import torch
import json
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# 설정
# ============================================================
MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"  # 또는 로컬 경로 "./base_model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 1. 모델 & 토크나이저 로드
# ============================================================
print("=" * 70)
print("[Step 1] 모델 로드 중...")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="cpu",  # 분석 단계에서는 CPU에 로드
    trust_remote_code=True,
)
model.eval()

# ============================================================
# 2. config.json 확인
# ============================================================
print("\n" + "=" * 70)
print("[Step 2] 모델 Config 분석")
print("=" * 70)

config = model.config
config_dict = config.to_dict()

# 핵심 구조 파라미터 출력
key_params = [
    "model_type", "hidden_size", "intermediate_size",
    "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "vocab_size", "max_position_embeddings", "hidden_act",
    "tie_word_embeddings", "rope_theta", "rms_norm_eps",
    "sliding_window", "sliding_window_pattern", "layer_types",
]

print(f"\n{'파라미터':<30} {'값'}")
print("-" * 60)
for key in key_params:
    val = config_dict.get(key, "N/A")
    print(f"{key:<30} {val}")

# ============================================================
# 3. 전체 파라미터 통계
# ============================================================
print("\n" + "=" * 70)
print("[Step 3] 전체 파라미터 통계")
print("=" * 70)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# dtype별 파라미터 수
dtype_counts = defaultdict(int)
for p in model.parameters():
    dtype_counts[str(p.dtype)] += p.numel()

print(f"\n총 파라미터 수:      {total_params:>15,}")
print(f"학습 가능 파라미터:  {trainable_params:>15,}")
print(f"모델 크기 (bf16):    {total_params * 2 / 1e9:>12.3f} GB")
print(f"모델 크기 (fp32):    {total_params * 4 / 1e9:>12.3f} GB")
print(f"모델 크기 (int4):    {total_params * 0.5 / 1e9:>12.3f} GB")

print(f"\ndtype 분포:")
for dtype, count in sorted(dtype_counts.items()):
    print(f"  {dtype:<20} {count:>15,} ({count/total_params*100:.1f}%)")

# ============================================================
# 4. 모듈 계층별 파라미터 분석
# ============================================================
print("\n" + "=" * 70)
print("[Step 4] 모듈 계층별 파라미터 분석")
print("=" * 70)

# 최상위 모듈별
print(f"\n{'모듈':<50} {'파라미터 수':>15} {'비율':>8} {'크기(MB)':>10}")
print("-" * 90)

top_level_stats = {}
for name, module in model.named_children():
    params = sum(p.numel() for p in module.parameters())
    size_mb = params * 2 / 1e6  # bf16
    pct = params / total_params * 100
    top_level_stats[name] = params
    print(f"{name:<50} {params:>15,} {pct:>7.1f}% {size_mb:>9.1f}")

# ============================================================
# 5. 레이어별 상세 분석
# ============================================================
print("\n" + "=" * 70)
print("[Step 5] 레이어별 상세 파라미터 분석")
print("=" * 70)

# 모델 구조를 탐색하여 레이어 리스트 찾기
layers = None
for name, module in model.named_modules():
    if hasattr(module, '__len__') and 'layers' in name.split('.')[-1:]:
        try:
            layers = module
            layer_parent_name = name
            break
        except:
            pass

# 대안: 일반적인 구조 탐색
if layers is None:
    for name, module in model.named_modules():
        children = list(module.named_children())
        if len(children) >= 20:  # 레이어 수가 많은 모듈 찾기
            for child_name, child_module in children:
                if 'layer' in child_name.lower() or child_name.isdigit():
                    layers = module
                    layer_parent_name = name
                    break
            if layers is not None:
                break

# 직접 model의 구조 출력
print("\n[모델 최상위 구조]")
for name, child in model.named_children():
    print(f"  {name}: {type(child).__name__}")
    for subname, subchild in child.named_children():
        print(f"    {subname}: {type(subchild).__name__}")
        if hasattr(subchild, '__len__'):
            print(f"      (contains {len(subchild)} sub-modules)")

# 레이어별 파라미터 분석
print(f"\n\n{'Layer':<8} {'Total':>12} {'Attn':>12} {'MLP':>12} {'Norm':>10} {'크기(MB)':>10}")
print("-" * 70)

layer_stats = []

# named_parameters를 파싱하여 레이어별 분류
layer_params = defaultdict(lambda: {"attn": 0, "mlp": 0, "norm": 0, "other": 0, "total": 0})

for name, param in model.named_parameters():
    parts = name.split(".")
    
    # 레이어 번호 찾기
    layer_idx = None
    for i, part in enumerate(parts):
        if part.isdigit() and i > 0:
            layer_idx = int(part)
            break
    
    if layer_idx is None:
        # 임베딩, lm_head 등 비레이어 파라미터
        category = "non_layer"
        layer_params[category]["other"] += param.numel()
        layer_params[category]["total"] += param.numel()
        continue
    
    numel = param.numel()
    layer_key = f"layer_{layer_idx:02d}"
    layer_params[layer_key]["total"] += numel
    
    name_lower = name.lower()
    if any(k in name_lower for k in ["q_proj", "k_proj", "v_proj", "o_proj", "self_attn", "attention"]):
        layer_params[layer_key]["attn"] += numel
    elif any(k in name_lower for k in ["mlp", "gate_proj", "up_proj", "down_proj", "fc1", "fc2"]):
        layer_params[layer_key]["mlp"] += numel
    elif any(k in name_lower for k in ["norm", "ln_"]):
        layer_params[layer_key]["norm"] += numel
    else:
        layer_params[layer_key]["other"] += numel

# 정렬하여 출력
total_attn = 0
total_mlp = 0
total_norm = 0

for key in sorted(layer_params.keys()):
    if key == "non_layer":
        continue
    stats = layer_params[key]
    idx = key.replace("layer_", "")
    size_mb = stats["total"] * 2 / 1e6
    total_attn += stats["attn"]
    total_mlp += stats["mlp"]
    total_norm += stats["norm"]
    
    layer_stats.append({
        "layer": int(idx),
        "total": stats["total"],
        "attn": stats["attn"],
        "mlp": stats["mlp"],
        "norm": stats["norm"],
    })
    
    print(f"  {idx:<6} {stats['total']:>12,} {stats['attn']:>12,} {stats['mlp']:>12,} {stats['norm']:>10,} {size_mb:>9.1f}")

# 비레이어 파라미터
non_layer = layer_params.get("non_layer", {"total": 0, "other": 0})
print(f"\n  {'embed':} {non_layer['total']:>12,}")

# 요약
print(f"\n{'='*70}")
print(f"[요약] 파라미터 구성 비율")
print(f"{'='*70}")

layer_total = sum(s["total"] for s in layer_stats)
print(f"  Attention 총합:  {total_attn:>15,} ({total_attn/total_params*100:.1f}%)")
print(f"  MLP 총합:        {total_mlp:>15,} ({total_mlp/total_params*100:.1f}%)")
print(f"  Norm 총합:       {total_norm:>15,} ({total_norm/total_params*100:.1f}%)")
print(f"  Embedding/기타:  {non_layer['total']:>15,} ({non_layer['total']/total_params*100:.1f}%)")
print(f"  레이어 총합:     {layer_total:>15,} ({layer_total/total_params*100:.1f}%)")

# ============================================================
# 6. 각 Linear 레이어 상세 분석
# ============================================================
print("\n" + "=" * 70)
print("[Step 6] Linear 레이어 상세 (양자화 타겟)")
print("=" * 70)

print(f"\n{'이름':<60} {'Shape':>25} {'파라미터':>12}")
print("-" * 100)

linear_count = 0
linear_params = 0

for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        shape = f"{module.in_features}×{module.out_features}"
        numel = module.weight.numel()
        if module.bias is not None:
            numel += module.bias.numel()
        linear_count += 1
        linear_params += numel
        
        # 처음 2개 레이어 + 마지막 레이어만 출력 (나머지는 패턴 동일)
        layer_num = None
        for part in name.split("."):
            if part.isdigit():
                layer_num = int(part)
                break
        
        if layer_num is None or layer_num <= 1 or layer_num >= 28:
            print(f"  {name:<58} {shape:>25} {numel:>12,}")
        elif layer_num == 2:
            print(f"  {'  ... (layer 2~27 동일 패턴) ...':}")

print(f"\n  Linear 레이어 수: {linear_count}")
print(f"  Linear 파라미터 합: {linear_params:,} ({linear_params/total_params*100:.1f}%)")

# ============================================================
# 7. 결과 저장
# ============================================================
results = {
    "config": {k: config_dict.get(k, None) for k in key_params},
    "total_params": total_params,
    "model_size_bf16_gb": round(total_params * 2 / 1e9, 3),
    "model_size_int4_gb": round(total_params * 0.5 / 1e9, 3),
    "layer_stats": layer_stats,
    "summary": {
        "attention_params": total_attn,
        "mlp_params": total_mlp,
        "norm_params": total_norm,
        "embedding_params": non_layer["total"],
        "linear_layers": linear_count,
        "linear_params": linear_params,
    }
}

with open("model_analysis_results.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n✅ 분석 결과 저장: model_analysis_results.json")
print("=" * 70)