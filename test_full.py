import os
import json
import torch
import numpy as np
import random
from tqdm import tqdm
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ================= 1. 配置 =================
BASE_MODEL_PATH = "/home/25171213997/llm/Llama-3.1-8B"
LORA_PATHS = ["./kg_lora_stage1_RR"] 
#LORA_PATHS = ["./kg_lora_stage1_group"] 
COMBINED_DATA_PATH = "./data/WN18RR/combined_stage1_eval.json"
#COMBINED_DATA_PATH = "./data/fb15k-237/combined_stage1_eval.json"

RESULT_DIR = "./results_enhanced"
os.makedirs(RESULT_DIR, exist_ok=True)

def calculate_metrics(preds, gold_set):
    """计算指标"""
    if not preds: return 0, 0, 0, 0, 0
    gold_set = set(gold_set)
    h1 = 1 if preds[0] in gold_set else 0
    h3 = 1 if any(p in gold_set for p in preds[:3]) else 0
    hits = [p for p in preds if p in gold_set]
    precision = len(hits) / len(preds) if len(preds) > 0 else 0
    recall = len(hits) / len(gold_set) if len(gold_set) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return h1, h3, precision, recall, f1

def run_enhanced_test_batch(lora_path):
    timestamp = datetime.now().strftime("%m%d_%H%M")
    model_name = os.path.basename(lora_path.strip("/"))
    
    # 1. 环境加载
    tokenizer = AutoTokenizer.from_pretrained(lora_path)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, quantization_config=bnb_config, device_map="auto", torch_dtype=torch.float16
    )
    base_model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base_model, lora_path)
    model.eval()

    with open(COMBINED_DATA_PATH, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)

    raw_stats, filt_stats, detailed_logs = [], [], []

    # 2. 推理循环
    with torch.no_grad():
        for item in tqdm(eval_data, desc=f"Testing {model_name}"):
            q_ent, q_rel, q_dir = item['query_entity'], item['query_relation'], item['direction']
            train_gold = item['train_answers']
            test_gold = item['test_answers']
            all_known_ans = list(set(train_gold) | set(test_gold))


            sampled_context = random.sample(train_gold, min(len(train_gold), 15))
            known_str = ", ".join(sampled_context) if sampled_context else "None"
            direction = "tail" if q_dir == "forward" else "head"
            
            instruction = (
                f"Predict the {direction} entities for the query.\n"
                f"Query: {q_ent} --{q_rel}--> ?\n"
                f"Known existing entities: {known_str}\n"
                f"Please predict a different valid entity."
            )
            prompt = f"### Instruction:\n{instruction}\n### Response:\n"


            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            '''
            outputs = model.generate(
                **inputs, 
                max_new_tokens=48, 
                num_beams=1, 
                num_return_sequences=1,
                early_stopping=True, 
                eos_token_id=tokenizer.convert_tokens_to_ids("<eoe>"),
                pad_token_id=tokenizer.eos_token_id
            )
            '''
            outputs = model.generate(
                **inputs, 
                max_new_tokens=48, 
                do_sample=True,
                top_p=0.95,
                top_k=0,
                temperature=1.0,
                num_return_sequences=3,
                eos_token_id=tokenizer.convert_tokens_to_ids("<eoe>"),
                pad_token_id=tokenizer.eos_token_id
            )
            
            
            
            preds = []
            for output in outputs:
                gen_text = tokenizer.decode(output[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                preds.append(gen_text.replace("<eoe>", "").strip())
            preds = list(dict.fromkeys(preds))[:3]

            # 指标计算
            raw_stats.append(calculate_metrics(preds, test_gold))
            filt_stats.append(calculate_metrics(preds, all_known_ans))

            detailed_logs.append({
                "query": f"{q_ent} --{q_rel}-->",
                "context_used": sampled_context,
                "preds": preds,
                "test_gold": test_gold
            })

    #  汇总保存
    def save_res(path, stats_list, is_raw=True):
        stats_arr = np.array(stats_list)
        metrics = {
            "hits@1": float(np.mean(stats_arr[:, 0])),
            "hits@3": float(np.mean(stats_arr[:, 1])),
            "precision": float(np.mean(stats_arr[:, 2])),
            "recall": float(np.mean(stats_arr[:, 3])),
            "f1_score": float(np.mean(stats_arr[:, 4])),
        }
        res_obj = {
            "metadata": {"lora_path": lora_path, "context_limit": 15, "eval_data": COMBINED_DATA_PATH},
            "summary": metrics,
            "details": detailed_logs
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(res_obj, f, indent=2, ensure_ascii=False)
        return metrics

    raw_m = save_res(os.path.join(RESULT_DIR, f"raw_{model_name}_{timestamp}.json"), raw_stats)
    filt_m = save_res(os.path.join(RESULT_DIR, f"filt_{model_name}_{timestamp}.json"), filt_stats)

    print(f"\nModel: {model_name}\nRaw Hits@1: {raw_m['hits@1']:.4f} | Filtered Hits@1: {filt_m['hits@1']:.4f}")

if __name__ == "__main__":
    for p in LORA_PATHS:
        run_enhanced_test_batch(p)
