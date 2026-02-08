"""
Step 4: Calibration 데이터 최적화 실험
- 다양한 calibration 설정에 따른 양자화 품질 비교
- 실험 변수: 샘플 수, 시퀀스 길이, 데이터 다양성, 도메인 혼합 비율
- Perplexity 기반 품질 평가
"""

import os
import torch
import json
import time
import gc
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, Dataset, concatenate_datasets
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

# ============================================================
# 실험 설정
# ============================================================
MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_SAMPLES = 30  # 평가용 샘플 수

@dataclass
class ExperimentConfig:
    """하나의 실험 설정"""
    name: str
    num_samples: int
    max_seq_length: int
    datasets: Dict[str, int]  # {dataset_name: num_samples}
    scheme: str = "W4A16"
    group_size: int = 128
    description: str = ""

# ============================================================
# 실험 목록 정의
# ============================================================
EXPERIMENTS = [
    # ----- 실험 1: 베이스라인 (대회 기본) -----
    ExperimentConfig(
        name="exp1_baseline",
        num_samples=256,
        max_seq_length=512,
        datasets={"LGAI-EXAONE/MANTA-1M": 256},
        description="대회 베이스라인 (256 samples, seq_len=512)",
    ),
    
    # ----- 실험 2: 샘플 수 증가 -----
    ExperimentConfig(
        name="exp2_more_samples",
        num_samples=512,
        max_seq_length=512,
        datasets={"LGAI-EXAONE/MANTA-1M": 512},
        description="샘플 수 2배 (512 samples, seq_len=512)",
    ),
    
    # ----- 실험 3: 시퀀스 길이 증가 -----
    ExperimentConfig(
        name="exp3_longer_seq",
        num_samples=256,
        max_seq_length=2048,
        datasets={"LGAI-EXAONE/MANTA-1M": 256},
        description="시퀀스 길이 4배 (256 samples, seq_len=2048)",
    ),
    
    # ----- 실험 4: 샘플 + 시퀀스 모두 증가 -----
    ExperimentConfig(
        name="exp4_more_both",
        num_samples=512,
        max_seq_length=2048,
        datasets={"LGAI-EXAONE/MANTA-1M": 512},
        description="샘플 + 시퀀스 모두 증가 (512 samples, seq_len=2048)",
    ),
    
    # ----- 실험 5: 다양한 도메인 혼합 -----
    ExperimentConfig(
        name="exp5_mixed_domain",
        num_samples=512,
        max_seq_length=2048,
        datasets={
            "LGAI-EXAONE/MANTA-1M": 320,      # 한/영 대화 (62.5%)
            "wikitext:wikitext-2-raw-v1": 96,   # 영어 위키 (18.75%)
            "heegyu/kowikitext": 96,             # 한국어 위키 (18.75%)
        },
        description="다양한 도메인 혼합 (대화 + 영문위키 + 한글위키)",
    ),
    
    # ----- 실험 6: 최대 캘리브레이션 -----
    ExperimentConfig(
        name="exp6_max_calibration",
        num_samples=1024,
        max_seq_length=2048,
        datasets={
            "LGAI-EXAONE/MANTA-1M": 640,
            "wikitext:wikitext-2-raw-v1": 192,
            "heegyu/kowikitext": 192,
        },
        description="최대 캘리브레이션 (1024 samples, seq_len=2048, 혼합)",
    ),
]


# ============================================================
# 데이터 로더
# ============================================================
class CalibrationDataLoader:
    """다양한 소스에서 calibration 데이터를 로드하는 클래스"""
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._cache = {}
    
    def load_manta(self, num_samples: int) -> List[str]:
        """MANTA-1M 대화 데이터"""
        key = f"manta_{num_samples}"
        if key in self._cache:
            return self._cache[key]
        
        ds = load_dataset("LGAI-EXAONE/MANTA-1M", split=f"train[:{num_samples}]")
        texts = []
        for example in ds:
            text = self.tokenizer.apply_chat_template(
                example["conversations"],
                add_generation_prompt=True,
                tokenize=False,
            )
            texts.append(text)
        
        self._cache[key] = texts
        return texts
    
    def load_wikitext(self, num_samples: int) -> List[str]:
        """Wikitext-2 영어 데이터"""
        key = f"wikitext_{num_samples}"
        if key in self._cache:
            return self._cache[key]
        
        try:
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            texts = [t for t in ds["text"] if len(t) > 200][:num_samples]
            self._cache[key] = texts
            return texts
        except Exception as e:
            print(f"    [WARN] wikitext 로드 실패: {e}")
            return []
    
    def load_kowikitext(self, num_samples: int) -> List[str]:
        """한국어 위키텍스트"""
        key = f"kowikitext_{num_samples}"
        if key in self._cache:
            return self._cache[key]
        
        try:
            ds = load_dataset("heegyu/kowikitext", split=f"train[:{num_samples * 3}]")
            texts = [t["text"] for t in ds if len(t["text"]) > 200][:num_samples]
            self._cache[key] = texts
            return texts
        except Exception as e:
            print(f"    [WARN] kowikitext 로드 실패: {e}")
            return []
    
    def prepare_dataset(self, dataset_config: Dict[str, int]) -> Dataset:
        """설정에 따라 통합 Dataset 생성"""
        all_texts = []
        
        for ds_name, n_samples in dataset_config.items():
            if "MANTA" in ds_name.upper():
                texts = self.load_manta(n_samples)
            elif "wikitext" in ds_name.lower() and "ko" not in ds_name.lower():
                texts = self.load_wikitext(n_samples)
            elif "kowiki" in ds_name.lower():
                texts = self.load_kowikitext(n_samples)
            else:
                print(f"    [WARN] 알 수 없는 데이터셋: {ds_name}")
                continue
            
            all_texts.extend(texts[:n_samples])
            print(f"    {ds_name}: {len(texts[:n_samples])}개 로드")
        
        return Dataset.from_dict({"text": all_texts})


# ============================================================
# 양자화 실행기
# ============================================================
def run_quantization(config: ExperimentConfig, data_loader: CalibrationDataLoader) -> Dict:
    """단일 실험 실행"""
    
    print(f"\n{'─'*60}")
    print(f"  실험: {config.name}")
    print(f"  설명: {config.description}")
    print(f"  설정: {config.num_samples} samples, seq_len={config.max_seq_length}")
    print(f"{'─'*60}")
    
    out_dir = f"./experiments/{config.name}"
    
    # 이미 실행된 경우 스킵
    if os.path.exists(os.path.join(out_dir, "config.json")):
        print(f"  [SKIP] 이미 존재: {out_dir}")
        size = get_dir_size(out_dir)
        return {"name": config.name, "size_mb": size, "time_s": 0, "skipped": True}
    
    # 모델 로드
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    
    # 데이터 준비
    print("  [INFO] 캘리브레이션 데이터 준비...")
    ds = data_loader.prepare_dataset(config.datasets)
    print(f"  [INFO] 총 {len(ds)}개 텍스트 준비 완료")
    
    # 양자화
    recipe = [
        GPTQModifier(
            scheme=config.scheme,
            targets=["Linear"],
            ignore=["embed_tokens", "lm_head"],
        )
    ]
    
    print(f"  [INFO] GPTQ 양자화 시작...")
    start = time.time()
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=config.max_seq_length,
        num_calibration_samples=config.num_samples,
    )
    elapsed = time.time() - start
    
    # 저장
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, save_compressed=True)
    tokenizer.save_pretrained(out_dir)
    
    size = get_dir_size(out_dir)
    
    # 메모리 해제
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"  ✅ 완료: {elapsed:.1f}초, {size:.1f}MB")
    
    return {
        "name": config.name,
        "description": config.description,
        "size_mb": size,
        "time_s": elapsed,
        "num_samples": config.num_samples,
        "max_seq_length": config.max_seq_length,
        "skipped": False,
    }


def evaluate_model(model_path: str, tokenizer_ref, num_samples: int = 30) -> float:
    """Perplexity 측정"""
    print(f"  [EVAL] {model_path}...")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=DEVICE,
        trust_remote_code=True,
    )
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # 평가 데이터 (calibration과 겹치지 않는 범위)
    ds = load_dataset("LGAI-EXAONE/MANTA-1M", split=f"train[2000:{2000 + num_samples}]")
    
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for example in ds:
            text = tokenizer.apply_chat_template(
                example["conversations"],
                add_generation_prompt=True,
                tokenize=False,
            )
            inputs = tokenizer(
                text, return_tensors="pt", max_length=1024, truncation=True
            ).to(model.device)
            
            outputs = model(**inputs, labels=inputs["input_ids"])
            n_tokens = inputs["input_ids"].shape[1]
            total_loss += outputs.loss.item() * n_tokens
            total_tokens += n_tokens
    
    ppl = torch.exp(torch.tensor(total_loss / total_tokens)).item()
    
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    return ppl


def get_dir_size(path):
    """디렉토리 크기 (MB)"""
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / 1e6


# ============================================================
# 메인 실행
# ============================================================
if __name__ == "__main__":
    import sys
    
    print("=" * 70)
    print(" EXAONE-4.0-1.2B Calibration 최적화 실험")
    print("=" * 70)
    
    # 토크나이저 로드 (데이터 준비용)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    data_loader = CalibrationDataLoader(tokenizer)
    
    # 실행할 실험 선택
    if len(sys.argv) > 1 and sys.argv[1] != "--eval-only":
        exp_names = sys.argv[1:]
        experiments = [e for e in EXPERIMENTS if e.name in exp_names]
    else:
        experiments = EXPERIMENTS
    
    # ----- 양자화 실행 -----
    quant_results = []
    
    if "--eval-only" not in sys.argv:
        print(f"\n총 {len(experiments)}개 실험 실행 예정")
        
        for config in experiments:
            result = run_quantization(config, data_loader)
            quant_results.append(result)
    
    # ----- 평가 (Perplexity) -----
    print("\n" + "=" * 70)
    print("[Perplexity 평가]")
    print("=" * 70)
    
    # 원본 모델 평가
    print("\n  원본 모델 평가...")
    ppl_original = evaluate_model(MODEL_ID, tokenizer, num_samples=EVAL_SAMPLES)
    print(f"  원본 Perplexity: {ppl_original:.2f}")
    
    # 각 실험 모델 평가
    eval_results = [{"name": "original", "perplexity": ppl_original}]
    
    for exp in EXPERIMENTS:
        exp_dir = f"./experiments/{exp.name}"
        if os.path.exists(os.path.join(exp_dir, "config.json")):
            ppl = evaluate_model(exp_dir, tokenizer, num_samples=EVAL_SAMPLES)
            eval_results.append({
                "name": exp.name,
                "description": exp.description,
                "perplexity": ppl,
                "ppl_ratio": ppl / ppl_original,
            })
    
    # ----- 결과 종합 -----
    print("\n" + "=" * 70)
    print("[실험 결과 종합]")
    print("=" * 70)
    
    print(f"\n{'실험':<30} {'PPL':>8} {'PPL비율':>8} {'크기(MB)':>10} {'설명'}")
    print("-" * 90)
    
    for er in eval_results:
        name = er["name"]
        ppl = er["perplexity"]
        ratio = er.get("ppl_ratio", 1.0)
        desc = er.get("description", "원본 bf16")
        
        # 크기 정보 매칭
        size = "N/A"
        for qr in quant_results:
            if qr["name"] == name:
                size = f"{qr['size_mb']:.0f}"
                break
        if name == "original":
            size = "~2560"
        
        # 최적 표시
        marker = ""
        if name != "original" and ratio == min(
            r["ppl_ratio"] for r in eval_results if r["name"] != "original"
        ):
            marker = " ⭐ BEST"
        
        print(f"  {name:<28} {ppl:>8.2f} {ratio:>7.3f}x {size:>9} {desc}{marker}")
    
    # ----- 최적 설정으로 최종 모델 생성 -----
    best_exp = min(
        [r for r in eval_results if r["name"] != "original"],
        key=lambda x: x["ppl_ratio"],
    )
    
    print(f"\n{'='*70}")
    print(f"⭐ 최적 설정: {best_exp['name']}")
    print(f"   PPL: {best_exp['perplexity']:.2f} (원본 대비 {best_exp['ppl_ratio']:.3f}x)")
    print(f"   설명: {best_exp.get('description', '')}")
    print(f"{'='*70}")
    
    # submit.zip 생성 안내
    best_dir = f"./experiments/{best_exp['name']}"
    print(f"\n[제출 파일 생성 방법]")
    print(f"  1. 최적 모델 디렉토리: {best_dir}")
    print(f"  2. 아래 명령으로 submit.zip 생성:")
    print(f"     cp -r {best_dir} ./model")
    print(f"     zip -r submit.zip model/")
    
    # 결과 저장
    all_results = {
        "quantization_results": quant_results,
        "evaluation_results": eval_results,
        "best_experiment": best_exp,
    }
    
    with open("calibration_experiment_results.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 전체 결과 저장: calibration_experiment_results.json")