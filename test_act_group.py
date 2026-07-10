import os
import json
import torch
import numpy as np
import torch.nn.functional as F
import random
from tqdm import tqdm
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ================= 配置 =================
BASE_MODEL_PATH = "/home/25171213997/llm/Llama-3.1-8B"
#LORA_PATHS = ["./kg_lora_stage1_RR"] # 你的 LoRA 路径
#COMBINED_DATA_PATH = "./data/WN18RR/combined_stage1_eval.json"
#RESULT_DIR = "./enhanced_neg_results"
LORA_PATHS = ["./kg_lora_stage1_group"] # 你的 LoRA 路径
COMBINED_DATA_PATH = "./data/fb15k-237/combined_stage1_eval.json"
RESULT_DIR = "./enhanced_eval_results"
os.makedirs(RESULT_DIR, exist_ok=True)

def top_p_filtering(logits, top_p=0.85):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    indices_to_remove = sorted_indices[sorted_indices_to_remove]
    logits[indices_to_remove] = float('-inf')
    return logits

def calculate_metrics(preds, gold_set):

    if not preds: return 0, 0, 0, 0, 0, 0
    gold_set = set(gold_set)
    
    # Hits@N 计算
    h1 = 1 if preds[0] in gold_set else 0
    h3 = 1 if any(p in gold_set for p in preds[:3]) else 0
    h10 = 1 if any(p in gold_set for p in preds[:10]) else 0
    
    # P/R/F1 计算
    hits = [p for p in preds if p in gold_set]
    precision = len(hits) / len(preds) if len(preds) > 0 else 0
    recall = len(hits) / len(gold_set) if len(gold_set) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return h1, h3, h10, precision, recall, f1

def dyna_kgc_generate_fixed_k(model, tokenizer, prompt, max_search=10):

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]

    outputs = model(input_ids=input_ids)
    next_logits = outputs.logits[0, -1, :]

    k_base = 15 
    top_k_vals, top_k_idx = torch.topk(next_logits, k_base)
    top_k_probs = torch.softmax(top_k_vals, dim=-1)
    
    # --- Top-P 过滤逻辑 ---
    cum_probs = torch.cumsum(top_k_probs, dim=-1)

    mask = cum_probs <= 0.7
    mask[..., 0] = True
    prob_threshold = 0.05  # if mask[i] and p_val >= prob_threshold:
    
    # 筛选符合 Top-P 且满足硬阈值的分支
    active_beams = []
    for i in range(len(top_k_idx)):
        p_val = top_k_probs[i].item()
        if mask[i] and p_val >= prob_threshold:
            token_id = top_k_idx[i].unsqueeze(0).unsqueeze(0)
            active_beams.append({
                "ids": torch.cat([input_ids, token_id], dim=-1),
                "score": float(torch.log(top_k_probs[i]).item()),
                "done": False,
                "first_token_prob": p_val # 记录以便后续分析
            })
        else:

            break

    # 如果没有任何分支满足阈值，强制取概率最高的一个
    if not active_beams:
        token_id = top_k_idx[0].unsqueeze(0).unsqueeze(0)
        active_beams.append({
            "ids": torch.cat([input_ids, token_id], dim=-1),
            "score": float(torch.log(top_k_probs[0]).item()),
            "done": False,
            "first_token_prob": top_k_probs[0].item()
        })
    # --- Step 2: 迭代生成 ---
    for _ in range(48): # max_new_tokens
        new_beams = []
        for beam in active_beams:
            if beam["done"]:
                new_beams.append(beam)
                continue
            
            outputs = model(input_ids=beam["ids"])
            logits = outputs.logits[0, -1, :]
            filtered_logits = top_p_filtering(logits.clone(), top_p=0.85)
            probs = torch.softmax(filtered_logits, dim=-1)
            next_idx = (filtered_logits > float('-inf')).nonzero(as_tuple=True)[0]

            for idx in next_idx:
                new_score = beam["score"] + float(torch.log(probs[idx]).item())
                is_done = idx.item() in [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<eoe>")]
                new_beams.append({
                    "ids": torch.cat([beam["ids"], idx.unsqueeze(0).unsqueeze(0)], dim=-1),
                    "score": new_score,
                    "done": is_done
                })
        
        # 实时去重并剪枝
        unique_beams = {}
        for b in new_beams:
            text = tokenizer.decode(b["ids"][0][input_ids.shape[1]:], skip_special_tokens=True).strip()
            # 以生成的文本为 Key 去重
            if text not in unique_beams or b["score"] > unique_beams[text]["score"]:
                unique_beams[text] = b
        

        active_beams = sorted(unique_beams.values(), key=lambda x: x["score"], reverse=True)[:len(active_beams)]
        if all(b["done"] for b in active_beams): break

    final_texts = []
    for b in active_beams:
        t = tokenizer.decode(b["ids"][0][input_ids.shape[1]:], skip_special_tokens=True).replace("<eoe>", "").strip()
        if t: final_texts.append(t)
    return list(dict.fromkeys(final_texts))[:max_search]

def run_test():
    timestamp = datetime.now().strftime("%m%d_%H%M")
    
    # 环境加载
    lora_path = LORA_PATHS[0]
    model_name = os.path.basename(lora_path.strip("/"))
    tokenizer = AutoTokenizer.from_pretrained(lora_path)
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, quantization_config=bnb_config, device_map="auto")
    base_model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base_model, lora_path)
    model.eval()

    with open(COMBINED_DATA_PATH, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)

    raw_stats, filt_stats, detailed_logs = [], [], []

    with torch.no_grad():
        for item in tqdm(eval_data, desc="DynaKGC Testing"):
            q_ent, q_rel, q_dir = item['query_entity'], item['query_relation'], item['direction']
            train_gold = item.get('train_answers', [])
            test_gold = item['test_answers']
            all_known_ans = list(set(train_gold) | set(test_gold))
            
            # --- 构造负采样/上下文提示词 ---

            sampled_context = random.sample(train_gold, min(len(train_gold), 15))
            known_str = ", ".join(sampled_context) if sampled_context else "None"
            direction_str = "tail" if q_dir == 'forward' else "head"

            instruction = (
                f"Predict the {direction_str} entities for the query.\n"
                f"Query: {q_ent} --{q_rel}--> ?\n"
                f"Known existing entities: {known_str}\n"
                f"Please predict a different valid entity."
            )
            prompt = f"### Instruction:\n{instruction}\n### Response:\n"
            

            preds = dyna_kgc_generate_fixed_k(model, tokenizer, prompt, max_search=15)

            raw_stats.append(calculate_metrics(preds, test_gold))
            filt_stats.append(calculate_metrics(preds, all_known_ans))
            
            detailed_logs.append({
                "query": f"{q_ent} --{q_rel}-->",
                "context_used": sampled_context,
                "preds": preds,
                "test_gold": test_gold,
                "filt_hits": [p for p in preds if p in all_known_ans]
            })

    # 结果保存
    # 在 run_test 循环结束后执行保存
    def save_metrics(path, stats_list, detail_logs):
        arr = np.array(stats_list)
        summary = {
            "hits@1": float(np.mean(arr[:, 0])),
            "hits@3": float(np.mean(arr[:, 1])),   # 新增项
            "hits@10": float(np.mean(arr[:, 2])),
            "precision": float(np.mean(arr[:, 3])),
            "recall": float(np.mean(arr[:, 4])),
            "f1_score": float(np.mean(arr[:, 5])),
        }
        res_obj = {
            "metadata": {
                "model_type": "DynaKGC_FixedK10",
                "test_date": timestamp,
                "prompt_type": "Negative_Sampling_Context"
            },
            "summary": summary,
            "details": detail_logs
        }
        print(summary)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(res_obj, f, indent=2, ensure_ascii=False)
        return summary

    # 分别保存 raw 和 filt 结果
    raw_m = save_metrics(
        os.path.join(RESULT_DIR, f"enhanced_raw_{model_name}_{timestamp}.json"), 
        raw_stats, 
        detailed_logs
    )
    filt_m = save_metrics(
        os.path.join(RESULT_DIR, f"enhanced_filt_{model_name}_{timestamp}.json"), 
        filt_stats, 
        detailed_logs
    )

    # 打印核心指标对比
    print(f"\nFinal Results for {model_name}:")
    print(f"Raw    | H@1: {raw_m['hits@1']:.4f} | H@3: {raw_m['hits@3']:.4f} | H@10: {raw_m['hits@10']:.4f}")
    print(f"Filter | H@1: {filt_m['hits@1']:.4f} | H@3: {filt_m['hits@3']:.4f} | H@10: {filt_m['hits@10']:.4f}")

if __name__ == "__main__":
    run_test()
