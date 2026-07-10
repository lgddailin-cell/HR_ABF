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
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ================= 1. 环境与路径配置 =================
MODEL_PATH = "/home/25171213997/llm/Llama-3.1-8B"
# 使用包含逐条三元组的基础文件
TRAIN_DATA = "./data/WN18RR/train_stage1.json" 
SAVE_DIR = "./kg_lora_stage1_wn_notitle"
CHECKPOINT_DIR = "./stage1_checkpoints_wn_simple"

def prepare_directories():
    """确保输出目录存在"""
    for path in [SAVE_DIR, CHECKPOINT_DIR]:
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            print(f"创建目录: {path}")

class KGStage1Dataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=256):
        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        direction = "tail" if item['direction'] == 'forward' else "head"
        instruction = (
            f"Predict the {direction} entities for the query.\n"
            f"Query: {item['query_entity']} --{item['query_relation']}--> ?\n"
        )
        prompt = f"### Instruction:\n{instruction}\n### Response:\n"
        answer = f"{item['answer']}<eoe>" # 拼接结束符

        # 编码
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)

        input_ids = (prompt_ids + answer_ids)[:self.max_length]
        
        # 构造 Labels
        labels = ([-100] * len(prompt_ids) + answer_ids)[:self.max_length]
        
        if len(labels) < len(input_ids):
            labels += [-100] * (len(input_ids) - len(labels))

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids)
        }

# ================= 3. 训练主函数 =================
def train_stage1():
    prepare_directories()

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    tokenizer.add_special_tokens({'additional_special_tokens': ['<eoe>']})
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. 量化
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 3. 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        local_files_only=True
    )

    model.resize_token_embeddings(len(tokenizer))
    model = prepare_model_for_kbit_training(model)

    # 4. LoRA 配置
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        modules_to_save=["embed_tokens", "lm_head"]
    )
    model = get_peft_model(model, peft_config)

    # 5. 训练参数 (针对 256 长度进行优化)
    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=3,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        fp16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=2,
        optim="paged_adamw_32bit",
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="none"
    )

    dataset = KGStage1Dataset(TRAIN_DATA, tokenizer)
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("Starting Training WN18RR (Simple Mode)...")
    trainer.train()

    print(f"Saving final model to {SAVE_DIR}...")
    trainer.model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)

if __name__ == "__main__":
    train_stage1()
