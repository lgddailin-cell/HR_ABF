import os
import json
import torch
import random
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model

# ================= 1. 环境与路径配置 =================
MODEL_PATH = "/public/home/xdu25171213997/llm"
TRAIN_DATA = "./data/FB15k-237/train_stage1_expanded.json"
# TRAIN_DATA = "./data/WN18RR/train_stage1_expanded.json"
SAVE_DIR = "./kg_lora_237_vllm"
CHECKPOINT_DIR = "./stage1_checkpoints_237"


# ================= 2. 文件夹创建逻辑 =================
def prepare_directories():
    for path in [SAVE_DIR, CHECKPOINT_DIR]:
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            print(f"创建目录: {path}")
        else:
            print(f"目录已存在: {path}")


# ================= 3. 数据集类（无 <eoe>，用 eos_token 终止） =================
class KGStage1Dataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        print(f"Loading expanded data from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f"Successfully loaded {len(self.data)} samples.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        q_ent = item['query_entity']
        q_rel = item['query_relation']
        direction = "tail" if item['direction'] == 'forward' else "head"

        target_answer = item['answer']
        other_candidates = item['train_answers']

        if len(other_candidates) > 15:
            sampled_context = random.sample(other_candidates, 15)
        else:
            sampled_context = other_candidates

        known_str = ", ".join(sampled_context) if sampled_context else "None"

        instruction = (
            f"Predict the {direction} entities for the query.\n"
            f"Query: {q_ent} --{q_rel}--> ?\n"
            f"Known existing entities: {known_str}\n"
            f"Please predict a different valid entity."
        )

        prompt = f"### Instruction:\n{instruction}\n### Response:\n"
        # 用 tokenizer 自带的 eos_token 作为终止符，替代 <eoe>
        answer = f"{target_answer}{self.tokenizer.eos_token}"

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)

        input_ids = (prompt_ids + answer_ids)[:self.max_length]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:self.max_length]
        if len(labels) < len(input_ids):
            labels += [-100] * (len(input_ids) - len(labels))
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask
        }


# ================= 4. 训练主函数 =================
def train_stage1():
    prepare_directories()

    # 1. Tokenizer（不再添加 <eoe>，词表长度不变）
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. 加载底座模型：BF16，不再用 bitsandbytes 量化
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    # 不再 resize_token_embeddings（tokenizer 长度未变）
    model.config.use_cache = False
    model.enable_input_require_grads()

    # 3. LoRA 配置：vLLM 友好，不修改 embed_tokens / lm_head
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        # 不设置 modules_to_save —— 适配器不含 embed_tokens / lm_head
    )

    model = get_peft_model(model, peft_config)

    # 4. 训练参数：BF16 + 标准优化器
    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        num_train_epochs=3,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        optim="adamw_torch",
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="none",
    )

    dataset = KGStage1Dataset(TRAIN_DATA, tokenizer)
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("Starting Training (BF16 LoRA, no <eoe>)...")
    trainer.train()

    print(f"Saving final model to {SAVE_DIR}...")
    trainer.model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)


if __name__ == "__main__":
    train_stage1()
