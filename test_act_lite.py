#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
vLLM 加速版 DynaKGC 测试（BF16 LoRA）
解码策略：
  Step 1: 首词按 top-p 自适应分叉，动态决定候选首词集合
  Step 2: 每个候选首词后续用贪心解码 (temperature=0) 生成剩余 token
  Step 3: 每条 query 聚合候选后去重
"""

import os
import sys
import json
import math
import time
import random
import traceback
from datetime import datetime
import numpy as np
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer

# ================= 配置 =================
BASE_MODEL_PATH    = "/public/home/xdu25171213997/llm"
#LORA_PATH          = "./kg_lora_wn_vllm"
LORA_PATH          = "./kg_lora_237_vllm"
#COMBINED_DATA_PATH = "./data/WN18RR/combined_stage1_eval.json"
COMBINED_DATA_PATH = "./data/FB15k-237/combined_stage1_eval.json"
RESULT_DIR         = "./enhanced_neg_results_vllm"
os.makedirs(RESULT_DIR, exist_ok=True)

# 解码参数
MAX_SEARCH      = 10
TOP_P_S1        = 0.7
PROB_THRESH     = 0.05
MAX_NEW_TOKENS  = 48
CONTEXT_SAMPLE  = 15   # 与训练时 random.sample(..., 15) 对齐

# vLLM 引擎参数
GPU_MEMORY_UTIL = 0.85
MAX_MODEL_LEN   = 4096
DTYPE           = "bfloat16"   # 与 BF16 LoRA 训练一致
ENFORCE_EAGER   = True
MAX_LORA_RANK   = 16           # 必须 >= 训练时的 r


def build_prompt(item):
    """构造提示词，与训练时保持一致"""
    q_ent = item["query_entity"]
    q_rel = item["query_relation"]
    q_dir = item["direction"]
    direction_str = "tail" if q_dir == "forward" else "head"

    train_gold = item.get("train_answers", [])
    if len(train_gold) > CONTEXT_SAMPLE:
        sampled = random.sample(train_gold, CONTEXT_SAMPLE)
    else:
        sampled = train_gold
    known_str = ", ".join(sampled) if sampled else "None"

    instruction = (
        f"Predict the {direction_str} entities for the query.\n"
        f"Query: {q_ent} --{q_rel}--> ?\n"
        f"Known existing entities: {known_str}\n"
        f"Please predict a different valid entity."
    )
    return f"### Instruction:\n{instruction}\n### Response:\n"


def calculate_metrics(preds, gold_set):
    if not preds:
        return 0, 0, 0, 0, 0, 0
    gold_set = set(gold_set)
    h1 = 1 if preds[0] in gold_set else 0
    h3 = 1 if any(p in gold_set for p in preds[:3]) else 0
    h10 = 1 if any(p in gold_set for p in preds[:10]) else 0
    hits = [p for p in preds if p in gold_set]
    precision = len(hits) / len(preds) if preds else 0
    recall = len(hits) / len(gold_set) if gold_set else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return h1, h3, h10, precision, recall, f1


def main():
    timestamp = datetime.now().strftime("%m%d_%H%M")

    # tokenizer：用底座或 LoRA 目录均可（词表未扩展，两者一致）
    tokenizer = AutoTokenizer.from_pretrained(LORA_PATH)
    print(f"tokenizer vocab size: {len(tokenizer)}", flush=True)

    # ================= 初始化 vLLM（BF16 LoRA）=================
    print("[1] 初始化 vLLM 引擎 (BF16 LoRA) ...", flush=True)
    t0 = time.time()
    llm = LLM(
        model=BASE_MODEL_PATH,
        tokenizer=LORA_PATH,
        enable_lora=True,
        max_lora_rank=MAX_LORA_RANK,
        dtype=DTYPE,
        gpu_memory_utilization=GPU_MEMORY_UTIL,
        max_model_len=MAX_MODEL_LEN,
        enforce_eager=ENFORCE_EAGER,
        trust_remote_code=True,
    )
    print(f"✅ 引擎初始化完成，耗时 {time.time() - t0:.2f}s", flush=True)

    # LoRA 请求对象：后续 generate 通过 lora_request 挂载
    lora_request = LoRARequest("kg_lora", 1, LORA_PATH)

    # ================= 加载数据 =================
    with open(COMBINED_DATA_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    print(f"测试集条数: {len(eval_data)}", flush=True)

    prompts = [build_prompt(item) for item in eval_data]

    # ================= Step 1: 首词分布 =================
    print("\n[2] Step 1: 拿首词分布并自适应分叉 ...", flush=True)
    t0 = time.time()
    sp_first = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=MAX_SEARCH,
    )
    first_outs = llm.generate(prompts, sp_first, lora_request=lora_request)
    print(f"✅ 首词分布完成，耗时 {time.time() - t0:.2f}s", flush=True)

    # ================= 计算 dynamic_k 与候选首词 =================
    expanded_prompt_ids = []
    expanded_meta = []
    dynamic_k_list = []

    for item_idx, o in enumerate(first_outs):
        prompt_ids = o.prompt_token_ids
        logprobs_dict = o.outputs[0].logprobs[0]

        sorted_items = sorted(
            logprobs_dict.items(),
            key=lambda x: x[1].logprob,
            reverse=True,
        )

        cum = 0.0
        selected_tokens = []
        for tok_id, lp_obj in sorted_items:
            p = math.exp(lp_obj.logprob)
            if p < PROB_THRESH:
                break
            selected_tokens.append(tok_id)
            cum += p
            if cum > TOP_P_S1:
                break

        if not selected_tokens:
            selected_tokens = [sorted_items[0][0]]

        dynamic_k_list.append(len(selected_tokens))
        for first_tok in selected_tokens:
            expanded_prompt_ids.append(prompt_ids + [first_tok])
            expanded_meta.append((item_idx, first_tok))

    print(f"平均 dynamic_k: {np.mean(dynamic_k_list):.2f}, "
          f"总候选数: {len(expanded_prompt_ids)}", flush=True)

    # ================= Step 2: 批量贪心解码 =================
    print("\n[3] Step 2: 批量贪心解码后续 token ...", flush=True)
    t0 = time.time()
    sp_greedy = SamplingParams(
        max_tokens=MAX_NEW_TOKENS,
        temperature=0.0,
    )
    greedy_outs = llm.generate(
        prompt_token_ids=expanded_prompt_ids,
        sampling_params=sp_greedy,
        lora_request=lora_request,
    )
    print(f"✅ 贪心解码完成，耗时 {time.time() - t0:.2f}s", flush=True)

    # ================= 拼接与去重 =================
    preds_per_item = [[] for _ in range(len(eval_data))]
    for (item_idx, first_tok), o in zip(expanded_meta, greedy_outs):
        full_tokens = [first_tok] + list(o.outputs[0].token_ids)
        text = tokenizer.decode(full_tokens, skip_special_tokens=True).strip()
        if text:
            preds_per_item[item_idx].append(text)

    final_preds = [list(dict.fromkeys(texts)) for texts in preds_per_item]

    # ================= 计算指标 =================
    print("\n[4] 计算指标 ...", flush=True)
    raw_stats, filt_stats, detailed_logs = [], [], []

    for item, preds in zip(eval_data, final_preds):
        q_ent = item["query_entity"]
        q_rel = item["query_relation"]
        train_gold = item.get("train_answers", [])
        test_gold = item["test_answers"]
        all_known_ans = list(set(train_gold) | set(test_gold))

        raw_stats.append(calculate_metrics(preds, test_gold))
        filt_stats.append(calculate_metrics(preds, all_known_ans))

        detailed_logs.append({
            "query": f"{q_ent} --{q_rel}-->",
            "preds_count": len(preds),
            "preds": preds,
            "test_gold": test_gold,
            "filt_hits": [p for p in preds if p in all_known_ans],
        })

    # ================= 保存结果 =================
    def save_metrics(path, stats_list, detail_logs):
        arr = np.array(stats_list)
        summary = {
            "hits@1": float(np.mean(arr[:, 0])),
            "hits@3": float(np.mean(arr[:, 1])),
            "hits@10": float(np.mean(arr[:, 2])),
            "precision": float(np.mean(arr[:, 3])),
            "recall": float(np.mean(arr[:, 4])),
            "f1_score": float(np.mean(arr[:, 5])),
        }
        res_obj = {
            "metadata": {
                "model_type": "DynaKGC_Adaptive_vLLM_BF16LoRA_GreedyTail",
                "params": {
                    "top_p_step1": TOP_P_S1,
                    "prob_threshold": PROB_THRESH,
                    "max_search": MAX_SEARCH,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "dtype": DTYPE,
                },
                "test_date": timestamp,
            },
            "summary": summary,
            "details": detail_logs,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res_obj, f, indent=2, ensure_ascii=False)
        return summary

    model_name = os.path.basename(LORA_PATH.rstrip("/"))
    raw_m = save_metrics(
        os.path.join(RESULT_DIR, f"adaptive_raw_{model_name}_{timestamp}.json"),
        raw_stats, detailed_logs,
    )
    filt_m = save_metrics(
        os.path.join(RESULT_DIR, f"adaptive_filt_{model_name}_{timestamp}.json"),
        filt_stats, detailed_logs,
    )

    print(f"\nFinal Results (vLLM BF16-LoRA + Greedy-Tail) for {model_name}:")
    print(f"Raw    | H@1: {raw_m['hits@1']:.4f} | H@3: {raw_m['hits@3']:.4f} | "
          f"H@10: {raw_m['hits@10']:.4f} | Prec: {raw_m['precision']:.4f} | "
          f"Recall: {raw_m['recall']:.4f}")
    print(f"Filter | H@1: {filt_m['hits@1']:.4f} | H@3: {filt_m['hits@3']:.4f} | "
          f"H@10: {filt_m['hits@10']:.4f} | Prec: {filt_m['precision']:.4f} | "
          f"Recall: {filt_m['recall']:.4f}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
