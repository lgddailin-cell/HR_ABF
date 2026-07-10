import os
import json
from collections import defaultdict

# ================= 配置参数 =================
DATA_PATH = "./data/WN18RR"  # 请确保目录下有那 5 个原始文件
OUTPUT_TRAIN = "./data/WN18RR/train_stage1.json"
OUTPUT_VALID = "./data/WN18RR/valid_stage1.json"
OUTPUT_TEST = "./data/WN18RR/test_stage1.json"
OUTPUT_EVAL = "./data/WN18RR/combined_stage1_eval.json"
OUTPUT_EXPANDED = "./data/WN18RR/train_stage1_expanded.json" # 包含负向约束的训练集
# ===========================================

def load_text_maps(path):
    """加载实体和关系的文本映射"""
    ent2text = {}
    with open(os.path.join(path, 'entity2text.txt'), 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2: ent2text[parts[0]] = parts[1]

    rel2text = {}
    with open(os.path.join(path, 'relation2text.txt'), 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2: rel2text[parts[0]] = parts[1]
    return ent2text, rel2text

def get_triplets(file_path):
    triplets = []
    if not os.path.exists(file_path): return triplets
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3: triplets.append(parts)
    return triplets

def run():
    # 1. 加载映射
    ent2text, rel2text = load_text_maps(DATA_PATH)
    
    # 2. 读取原始三元组
    train_tri = get_triplets(os.path.join(DATA_PATH, 'train.txt'))
    valid_tri = get_triplets(os.path.join(DATA_PATH, 'valid.txt'))
    test_tri = get_triplets(os.path.join(DATA_PATH, 'test.txt'))

    # 3. 建立全局聚合索引 (用于 Eval 的 Filtered 指标和训练的负向约束)
    # Key: (h_text, r_text, dir), Value: set(t_text)
    full_agg = defaultdict(set)
    train_agg = defaultdict(set)
    test_agg = defaultdict(set)

    def add_to_maps(triplets, target_map, is_full=True):
        for h, r, t in triplets:
            h_n, r_n, t_n = ent2text.get(h, h), rel2text.get(r, r), ent2text.get(t, t)
            target_map[(h_n, r_n, "forward")].add(t_n)
            target_map[(t_n, r_n, "backward")].add(h_n)
            if is_full:
                full_agg[(h_n, r_n, "forward")].add(t_n)
                full_agg[(t_n, r_n, "backward")].add(h_n)

    add_to_maps(train_tri, train_agg)
    add_to_maps(valid_tri, defaultdict(set)) # 仅加入 full_agg
    add_to_maps(test_tri, test_agg)

    def save_basic_split(triplets, out_path):
        data = []
        for h, r, t in triplets:
            h_n, r_n, t_n = ent2text.get(h, h), rel2text.get(r, r), ent2text.get(t, t)
            data.append({"query_entity": h_n, "query_relation": r_n, "direction": "forward", "answer": t_n})
            data.append({"query_entity": t_n, "query_relation": r_n, "direction": "backward", "answer": h_n})
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return len(data)

    print("生成基础 split 文件...")
    save_basic_split(train_tri, OUTPUT_TRAIN)
    save_basic_split(valid_tri, OUTPUT_VALID)
    save_basic_split(test_tri, OUTPUT_TEST)

    # --- 文件 4: 生成 combined_stage1_eval.json  ---
    print("生成评估聚合文件...")
    eval_data = []
    # 遍历所有在测试集中出现的查询
    for query, test_ans in test_agg.items():
        eval_data.append({
            "query_entity": query[0],
            "query_relation": query[1],
            "direction": query[2],
            "train_answers": list(train_agg.get(query, set())),
            "test_answers": list(test_ans)
        })
    with open(OUTPUT_EVAL, 'w', encoding='utf-8') as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)

    # --- 文件 5: 生成 train_stage1_expanded.json (包含负向约束) ---
    print("生成带负向约束的训练文件...")
    expanded_train = []
    for h, r, t in train_tri:
        h_n, r_n, t_n = ent2text.get(h, h), rel2text.get(r, r), ent2text.get(t, t)
        
        # 正向：目标是 t_n，约束是 train_agg[(h_n, r_n, "forward")] 里的其他
        f_others = [a for a in train_agg[(h_n, r_n, "forward")] if a != t_n]
        expanded_train.append({
            "query_entity": h_n, "query_relation": r_n, "direction": "forward",
            "answer": t_n, "train_answers": f_others
        })
        
        # 反向：目标是 h_n，约束是 train_agg[(t_n, r_n, "backward")] 里的其他
        b_others = [a for a in train_agg[(t_n, r_n, "backward")] if a != h_n]
        expanded_train.append({
            "query_entity": t_n, "query_relation": r_n, "direction": "backward",
            "answer": h_n, "train_answers": b_others
        })
        
    with open(OUTPUT_EXPANDED, 'w', encoding='utf-8') as f:
        json.dump(expanded_train, f, ensure_ascii=False, indent=2)

    print("\n所有文件处理完成！")
    print(f"1. {OUTPUT_TRAIN}, {OUTPUT_VALID}, {OUTPUT_TEST} (基础版)")
    print(f"2. {OUTPUT_EVAL} (评估专用，含 Train/Test 答案对比)")
    print(f"3. {OUTPUT_EXPANDED} (训练专用，含负向约束上下文)")

if __name__ == "__main__":
    run()
