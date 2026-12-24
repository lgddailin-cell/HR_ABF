# HR_ABF

This repository contains the official implementation for HR_ABF framework. Implements two training strategies (SIT, HRSS) and two decoding strategies (traditional search, ABF).

## Files

| File | Description |
|------|-------------|
| `process.py` | Preprocess raw KG triplets (WN18RR) into JSON training/eval files |
| `sft_train.py` | SIT (Standard Instruction Tuning) training on basic triplets |
| `sft_train_no_q.py` | SIT training without quantization (non-quantized fine-tuning) |
| `sft_train_group.py` | HRSS training with negative constraint context |
| `test.py` | SIT + Beam Search evaluation |
| `test_full.py` | HRSS + Top-p Sampling evaluation |
| `test_act.py` | SIT + ABF (Adaptive Beam Filtering) evaluation |
| `test_act_lite.py` | Simplified ABF evaluation with vLLM support |
| `test_act_group.py` | HRSS + ABF evaluation |

## Workflow

1. **Preprocess**: `python process.py`
2. **Train**: `python sft_train.py` (SIT) or `python sft_train_group.py` (HRSS); for non-quantized training, use `python sft_train_no_q.py`
3. **Test**: Choose by training + decoding strategy (traditional: `test.py`/`test_full.py`, ABF: `test_act.py`/`test_act_group.py`; for vLLM-accelerated simplified decoding, use `test_act_lite.py`)

## Model Weights

We have uploaded the LoRA-fine-tuned model to Hugging Face. If you want to skip the fine-tuning stage, you can download it yourself. Both LoRA adapters are fine-tuned from the same base model:

- **Base model:** [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B)

| Adapter | Hugging Face Repository | Description |
|---|---|
| fb15k-237 | [ceylong/fb15k-237](https://huggingface.co/ceylong/fb15k-237) | 
| wn18rr | [ceylong/wn18rr](https://huggingface.co/ceylong/wn18rr) | 

