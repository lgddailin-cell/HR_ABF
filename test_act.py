import os
import json
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ================= 配置 =================
BASE_MODEL_PATH = "/home/25171213997/llm/Llama-3.1-8B"
#LORA_PATHS = ["./kg_lora_stage1_group"] # 你的 LoRA 路径列表
#COMBINED_DATA_PATH = "./data/fb15k-237/combined_stage1_eval.json"
LORA_PATHS = ["./kg_lora_stage1_wn_notitle"] # 你的 LoRA 路径列表
COMBINED_DATA_PATH = "./data/WN18RR/combined_stage1_eval.json"
RESULT_DIR = "./enhanced_eval_results"
os.makedirs(RESULT_DIR, exist_ok=True)

def top_p_filtering(logits, top_p=0.9):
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
    h1 = 1 if preds[0] in gold_set else 0
    h10 = 1 if any(p in gold_set for p in preds[:10]) else 0
    h30 = 1 if any(p in gold_set for p in preds[:30]) else 0
    
    hits = [p for p in preds if p in gold_set]
    precision = len(hits) / len(preds) if len(preds) > 0 else 0
    recall = len(hits) / len(gold_set) if len(gold_set) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return h1, h10, h30, precision, recall, f1

def dynamic_branching_generate(model, tokenizer, prompt, gold_count, max_search=30):

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    k_base = int(gold_count * 1.2) + 1
    # k_base = int(gold_count * 1.2) + 1
    max_search = min(k_base, max_search)

    # --- Step 1: 首词分叉 ---
    outputs = model(input_ids=input_ids)
    next_logits = outputs.logits[0, -1, :]
    top_k_vals, top_k_idx = torch.topk(next_logits, k_base)
    top_k_probs = torch.softmax(top_k_vals, dim=-1)
    
    # Top-P 过滤首词
    cum_probs = torch.cumsum(top_k_probs, dim=-1)
    # mask = cum_probs <= 0.95
    mask = cum_probs <= 0.95
    mask[..., 0] = True
    
    active_beams = []
    filtered_idx = top_k_idx[mask]
    filtered_probs = top_k_probs[mask]
    
    for i in range(len(filtered_idx)):
        token_id = filtered_idx[i].unsqueeze(0).unsqueeze(0)
        active_beams.append({
            "ids": torch.cat([input_ids, token_id], dim=-1),
            "score": float(torch.log(filtered_probs[i]).item()),
            "done": False
        })
    

    active_beams = sorted(active_beams, key=lambda x: x["score"], reverse=True)[:max_search]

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
        

        unique_beams = {}
        for b in new_beams:
            text = tokenizer.decode(b["ids"][0][input_ids.shape[1]:], skip_special_tokens=True).strip()
            if text not in unique_beams or b["score"] > unique_beams[text]["score"]:
                unique_beams[text] = b
        
        active_beams = sorted(unique_beams.values(), key=lambda x: x["score"], reverse=True)[:max_search]
        if all(b["done"] for b in active_beams): break

    # 返回最终文本列表
    final_texts = []
    for b in active_beams:
        t = tokenizer.decode(b["ids"][0][input_ids.shape[1]:], skip_special_tokens=True).strip()
        if t: final_texts.append(t)
    return list(dict.fromkeys(final_texts))

def run_enhanced_test_batch(lora_path):
    timestamp = datetime.now().strftime("%m%d_%H%M")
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
        for item in tqdm(eval_data, desc=f"Enhanced Testing {model_name}"):
            q_ent, q_rel, q_dir = item['query_entity'], item['query_relation'], item['direction']
            all_known_ans = list(set(item['train_answers']) | set(item['test_answers']))
            
            prompt = f"### Instruction:\nPredict the {'tail' if q_dir=='forward' else 'head'} entities for the query.\nQuery: {q_ent} --{q_rel}--> ?\n\n### Response:\n"
            
            # 使用动态生成
            preds = dynamic_branching_generate(model, tokenizer, prompt, len(all_known_ans))

            raw_stats.append(calculate_metrics(preds, item['test_answers']))
            filt_stats.append(calculate_metrics(preds, all_known_ans))
            
            detailed_logs.append({
                "query": f"{q_ent} --{q_rel}-->",
                "preds": preds[:10], # 日志仅保留前10个
                "test_gold": item['test_answers'],
                "filt_hits": [p for p in preds if p in all_known_ans]
            })

    # 保存函数
    def save_res(path, stats_list):
        stats_arr = np.array(stats_list)
        metrics = {
            "hits@1": float(np.mean(stats_arr[:, 0])),
            "hits@10": float(np.mean(stats_arr[:, 1])),
            "hits@30": float(np.mean(stats_arr[:, 2])),
            "precision": float(np.mean(stats_arr[:, 3])),
            "recall": float(np.mean(stats_arr[:, 4])),
            "f1": float(np.mean(stats_arr[:, 5])),
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({"summary": metrics, "details": detailed_logs}, f, indent=2, ensure_ascii=False)
        return metrics

    raw_m = save_res(os.path.join(RESULT_DIR, f"enhanced_raw_{model_name}_{timestamp}.json"), raw_stats)
    filt_m = save_res(os.path.join(RESULT_DIR, f"enhanced_filt_{model_name}_{timestamp}.json"), filt_stats)

    print(f"\nResults for {model_name}:")
    print(f"Raw    | H@1: {raw_m['hits@1']:.4f} H@10: {raw_m['hits@10']:.4f} H@30: {raw_m['hits@30']:.4f}")
    print(f"Filter | H@1: {filt_m['hits@1']:.4f} H@10: {filt_m['hits@10']:.4f} H@30: {filt_m['hits@30']:.4f}")

if __name__ == "__main__":
    for p in LORA_PATHS:
        run_enhanced_test_batch(p)
