"""
Step 3: AWQ W4A16 양자화 구현 & 베이스라인(GPTQ) 비교
- autoawq 라이브러리를 사용한 AWQ 양자화
- llmcompressor를 사용한 GPTQ 양자화 (베이스라인 개선)
- 두 방식의 결과 모델 크기, perplexity 비교
- submit.zip 생성

⚠️ 주의: autoawq가 EXAONE 4.0을 지원하지 않을 수 있음
   → 대안으로 llmcompressor의 SmoothQuant + W4A16 사용
   → 또는 compressed-tensors 기반 AWQ 호환 포맷 사용
"""

import os
import sys
import torch
import shutil
import json
import time
from pathlib import Path

# ============================================================
# 설정
# ============================================================
MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"  # 또는 "./base_model"

# 출력 디렉토리
OUT_DIR_AWQ = "./model_awq"
OUT_DIR_GPTQ = "./model_gptq"
OUT_DIR_GPTQ_IMPROVED = "./model_gptq_improved"
FINAL_MODEL_DIR = "./model"           # 최종 제출용

# Calibration 설정
DATASET_ID = "LGAI-EXAONE/MANTA-1M"
DATASET_SPLIT = "train"

# ============================================================
# 방법 1: GPTQ 베이스라인 (대회 제공 코드와 동일)
# ============================================================
def run_gptq_baseline():
    """대회 베이스라인과 동일한 GPTQ W4A16 양자화"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    
    print("\n" + "=" * 70)
    print("[방법 1] GPTQ 베이스라인 (대회 기본)")
    print("=" * 70)
    
    NUM_CALIBRATION_SAMPLES = 256
    MAX_SEQUENCE_LENGTH = 512
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    
    ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:{NUM_CALIBRATION_SAMPLES}]")
    
    def preprocess(example):
        return {
            "text": tokenizer.apply_chat_template(
                example["conversations"],
                add_generation_prompt=True,
                tokenize=False,
            )
        }
    ds = ds.map(preprocess)
    
    recipe = [
        GPTQModifier(
            scheme="W4A16",
            targets=["Linear"],
            ignore=["embed_tokens", "lm_head"],
        )
    ]
    
    start = time.time()
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    )
    elapsed = time.time() - start
    
    os.makedirs(OUT_DIR_GPTQ, exist_ok=True)
    model.save_pretrained(OUT_DIR_GPTQ, save_compressed=True)
    tokenizer.save_pretrained(OUT_DIR_GPTQ)
    
    size = get_dir_size(OUT_DIR_GPTQ)
    print(f"  소요 시간: {elapsed:.1f}초")
    print(f"  모델 크기: {size:.1f}MB")
    
    del model
    torch.cuda.empty_cache()
    return {"method": "gptq_baseline", "size_mb": size, "time_s": elapsed}


# ============================================================
# 방법 2: GPTQ 개선 (고품질 Calibration)
# ============================================================
def run_gptq_improved():
    """
    GPTQ 개선 버전:
    - calibration 샘플 수 증가 (256 → 512)
    - max_sequence_length 증가 (512 → 2048)
    - 다양한 calibration 데이터 혼합
    - group_size 조정
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    
    print("\n" + "=" * 70)
    print("[방법 2] GPTQ 개선 (고품질 Calibration)")
    print("=" * 70)
    
    NUM_CALIBRATION_SAMPLES = 512
    MAX_SEQUENCE_LENGTH = 2048
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    
    # ----- 고품질 캘리브레이션 데이터 구성 -----
    # 1) MANTA-1M (한/영 대화)
    ds_manta = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:384]")
    
    texts = []
    for example in ds_manta:
        text = tokenizer.apply_chat_template(
            example["conversations"],
            add_generation_prompt=True,
            tokenize=False,
        )
        texts.append(text)
    
    # 2) 추가 영어 데이터 (wikitext - 긴 문맥 학습)
    try:
        ds_wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        wiki_texts = [t for t in ds_wiki["text"] if len(t) > 200][:64]
        texts.extend(wiki_texts)
        print(f"  [INFO] wikitext 추가: {len(wiki_texts)}개")
    except Exception as e:
        print(f"  [WARN] wikitext 로드 실패: {e}")
    
    # 3) 추가 한국어 데이터 (가능한 경우)
    try:
        ds_ko = load_dataset("heegyu/kowikitext", split="train[:64]")
        ko_texts = [t["text"] for t in ds_ko if len(t["text"]) > 200][:64]
        texts.extend(ko_texts)
        print(f"  [INFO] kowikitext 추가: {len(ko_texts)}개")
    except Exception as e:
        print(f"  [WARN] kowikitext 로드 실패 (무시): {e}")
    
    # Dataset 객체로 변환
    from datasets import Dataset
    ds_combined = Dataset.from_dict({"text": texts[:NUM_CALIBRATION_SAMPLES]})
    
    print(f"  총 calibration 샘플: {len(ds_combined)}")
    print(f"  max_sequence_length: {MAX_SEQUENCE_LENGTH}")
    
    # GPTQ 양자화 (개선된 설정)
    recipe = [
        GPTQModifier(
            scheme="W4A16",
            targets=["Linear"],
            ignore=["embed_tokens", "lm_head"],
            # group_size는 기본값(128) 사용 - vLLM Marlin 커널 호환
        )
    ]
    
    start = time.time()
    oneshot(
        model=model,
        dataset=ds_combined,
        recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    )
    elapsed = time.time() - start
    
    os.makedirs(OUT_DIR_GPTQ_IMPROVED, exist_ok=True)
    model.save_pretrained(OUT_DIR_GPTQ_IMPROVED, save_compressed=True)
    tokenizer.save_pretrained(OUT_DIR_GPTQ_IMPROVED)
    
    size = get_dir_size(OUT_DIR_GPTQ_IMPROVED)
    print(f"  소요 시간: {elapsed:.1f}초")
    print(f"  모델 크기: {size:.1f}MB")
    
    del model
    torch.cuda.empty_cache()
    return {"method": "gptq_improved", "size_mb": size, "time_s": elapsed}


# ============================================================
# 방법 3: AWQ W4A16 (autoawq 또는 llmcompressor)
# ============================================================
def run_awq():
    """
    AWQ W4A16 양자화
    - autoawq 라이브러리 사용 시도
    - 실패 시 llmcompressor의 SmoothQuantModifier + W4A16 대안 사용
    """
    print("\n" + "=" * 70)
    print("[방법 3] AWQ W4A16")
    print("=" * 70)
    
    NUM_CALIBRATION_SAMPLES = 512
    MAX_SEQUENCE_LENGTH = 2048
    
    # ----- 방법 3-A: autoawq 사용 시도 -----
    try:
        from awq import AutoAWQForCausalLM
        print("  [INFO] autoawq 발견. AWQ 양자화 시작...")
        
        model = AutoAWQForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            safetensors=True,
        )
        
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        
        # Calibration 데이터 준비
        from datasets import load_dataset
        ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:{NUM_CALIBRATION_SAMPLES}]")
        
        calib_data = []
        for example in ds:
            text = tokenizer.apply_chat_template(
                example["conversations"],
                add_generation_prompt=True,
                tokenize=False,
            )
            calib_data.append(text)
        
        # AWQ 양자화 설정
        quant_config = {
            "zero_point": True,
            "q_group_size": 128,
            "w_bit": 4,
            "version": "GEMM",  # 또는 "gemv" for batch_size=1
        }
        
        start = time.time()
        model.quantize(
            tokenizer,
            quant_config=quant_config,
            calib_data=calib_data,
            max_calib_seq_len=MAX_SEQUENCE_LENGTH,
        )
        elapsed = time.time() - start
        
        os.makedirs(OUT_DIR_AWQ, exist_ok=True)
        model.save_quantized(OUT_DIR_AWQ)
        tokenizer.save_pretrained(OUT_DIR_AWQ)
        
        size = get_dir_size(OUT_DIR_AWQ)
        print(f"  소요 시간: {elapsed:.1f}초")
        print(f"  모델 크기: {size:.1f}MB")
        
        del model
        torch.cuda.empty_cache()
        return {"method": "awq_autoawq", "size_mb": size, "time_s": elapsed}
    
    except ImportError:
        print("  [WARN] autoawq 미설치. pip install autoawq 필요")
        print("  [INFO] llmcompressor 기반 대안 사용...")
    except Exception as e:
        print(f"  [WARN] autoawq 실행 실패: {e}")
        print("  [INFO] llmcompressor 기반 대안 사용...")
    
    # ----- 방법 3-B: llmcompressor SmoothQuant + GPTQ (AWQ 대안) -----
    return run_smoothquant_gptq()


def run_smoothquant_gptq():
    """
    llmcompressor의 SmoothQuantModifier + GPTQModifier 조합
    - SmoothQuant: activation의 outlier를 weight로 전이 (AWQ와 유사 효과)
    - 이후 GPTQ W4A16 적용
    - vLLM compressed-tensors 호환 보장
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset, Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    
    print("\n  [방법 3-B] SmoothQuant + GPTQ W4A16")
    
    NUM_CALIBRATION_SAMPLES = 512
    MAX_SEQUENCE_LENGTH = 2048
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    
    # Calibration 데이터
    ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:{NUM_CALIBRATION_SAMPLES}]")
    
    texts = []
    for example in ds:
        text = tokenizer.apply_chat_template(
            example["conversations"],
            add_generation_prompt=True,
            tokenize=False,
        )
        texts.append(text)
    
    ds_combined = Dataset.from_dict({"text": texts})
    
    # SmoothQuant + GPTQ recipe
    try:
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
        
        recipe = [
            SmoothQuantModifier(
                smoothing_strength=0.5,  # α 파라미터 (0~1)
            ),
            GPTQModifier(
                scheme="W4A16",
                targets=["Linear"],
                ignore=["embed_tokens", "lm_head"],
            )
        ]
        print("  [INFO] SmoothQuant + GPTQ 적용")
    except ImportError:
        print("  [WARN] SmoothQuantModifier 사용 불가. GPTQ만 적용")
        recipe = [
            GPTQModifier(
                scheme="W4A16",
                targets=["Linear"],
                ignore=["embed_tokens", "lm_head"],
            )
        ]
    
    start = time.time()
    oneshot(
        model=model,
        dataset=ds_combined,
        recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    )
    elapsed = time.time() - start
    
    os.makedirs(OUT_DIR_AWQ, exist_ok=True)
    model.save_pretrained(OUT_DIR_AWQ, save_compressed=True)
    tokenizer.save_pretrained(OUT_DIR_AWQ)
    
    size = get_dir_size(OUT_DIR_AWQ)
    print(f"  소요 시간: {elapsed:.1f}초")
    print(f"  모델 크기: {size:.1f}MB")
    
    del model
    torch.cuda.empty_cache()
    return {"method": "smoothquant_gptq", "size_mb": size, "time_s": elapsed}


# ============================================================
# 유틸리티 함수
# ============================================================
def get_dir_size(path):
    """디렉토리 크기 (MB)"""
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / 1e6


def evaluate_perplexity(model_path, num_samples=50, max_len=512):
    """
    간단한 Perplexity 측정 (상대 비교용)
    - 동일한 테스트 데이터에 대해 각 모델의 perplexity 비교
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    
    print(f"\n  [PPL 측정] {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    model.eval()
    
    # 테스트 데이터 (calibration과 겹치지 않는 범위)
    ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[1000:{1000 + num_samples}]")
    
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for i, example in enumerate(ds):
            text = tokenizer.apply_chat_template(
                example["conversations"],
                add_generation_prompt=True,
                tokenize=False,
            )
            
            inputs = tokenizer(
                text,
                return_tensors="pt",
                max_length=max_len,
                truncation=True,
            ).to(model.device)
            
            outputs = model(**inputs, labels=inputs["input_ids"])
            
            num_tokens = inputs["input_ids"].shape[1]
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens
    
    ppl = torch.exp(torch.tensor(total_loss / total_tokens)).item()
    
    del model
    torch.cuda.empty_cache()
    
    print(f"  Perplexity: {ppl:.2f} (tokens: {total_tokens})")
    return ppl


def create_submission(model_dir, zip_name="submit"):
    """submit.zip 생성"""
    final_dir = FINAL_MODEL_DIR
    
    # 최종 디렉토리 준비
    if os.path.exists(final_dir):
        shutil.rmtree(final_dir)
    shutil.copytree(model_dir, final_dir)
    
    # zip 생성
    print(f"\n[INFO] {zip_name}.zip 생성 중...")
    shutil.make_archive(
        base_name=zip_name,
        format="zip",
        root_dir=".",
        base_dir=final_dir,
    )
    
    zip_size = os.path.getsize(f"{zip_name}.zip") / 1e6
    print(f"  {zip_name}.zip 크기: {zip_size:.1f}MB")
    return zip_size


# ============================================================
# 메인 실행
# ============================================================
if __name__ == "__main__":
    results = []
    
    # 실행할 방법 선택 (커맨드라인 인자로 제어)
    methods = sys.argv[1:] if len(sys.argv) > 1 else ["all"]
    
    if "all" in methods or "baseline" in methods:
        r = run_gptq_baseline()
        results.append(r)
    
    if "all" in methods or "improved" in methods:
        r = run_gptq_improved()
        results.append(r)
    
    if "all" in methods or "awq" in methods:
        r = run_awq()
        results.append(r)
    
    # ============================================================
    # 결과 비교
    # ============================================================
    print("\n" + "=" * 70)
    print("[결과 비교]")
    print("=" * 70)
    
    print(f"\n{'방법':<25} {'모델 크기(MB)':>15} {'양자화 시간(s)':>15}")
    print("-" * 60)
    for r in results:
        print(f"  {r['method']:<23} {r['size_mb']:>13.1f} {r['time_s']:>13.1f}")
    
    # Perplexity 비교 (옵션)
    if "--eval" in sys.argv:
        print("\n[Perplexity 비교]")
        
        # 원본 모델
        ppl_orig = evaluate_perplexity(MODEL_ID, num_samples=30)
        
        eval_dirs = {
            "gptq_baseline": OUT_DIR_GPTQ,
            "gptq_improved": OUT_DIR_GPTQ_IMPROVED,
            "awq": OUT_DIR_AWQ,
        }
        
        ppls = {"original": ppl_orig}
        for name, path in eval_dirs.items():
            if os.path.exists(path):
                ppls[name] = evaluate_perplexity(path, num_samples=30)
        
        print(f"\n{'방법':<25} {'Perplexity':>12} {'원본 대비':>12}")
        print("-" * 55)
        for name, ppl in ppls.items():
            ratio = ppl / ppl_orig if name != "original" else 1.0
            print(f"  {name:<23} {ppl:>12.2f} {ratio:>11.2f}x")
    
    # 최적 모델로 submit.zip 생성
    if "--submit" in sys.argv:
        # 가장 작은 모델 선택 (또는 수동 지정)
        best_dir = OUT_DIR_AWQ if os.path.exists(OUT_DIR_AWQ) else OUT_DIR_GPTQ_IMPROVED
        if not os.path.exists(best_dir):
            best_dir = OUT_DIR_GPTQ
        
        zip_size = create_submission(best_dir, "submit")
        print(f"\n✅ 제출 파일 생성 완료: submit.zip ({zip_size:.1f}MB)")
    
    # 결과 저장
    with open("quantization_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Step 3 완료! 결과: quantization_results.json")