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

MODEL_PATH = "/home/25171213997/llm/Llama-3.1-8B"
# 切换到聚合后的数据集
TRAIN_DATA = "./data/WN18RR/train_stage1_expanded.json"
SAVE_DIR = "./kg_lora_stage1_notitleRR"
CHECKPOINT_DIR = "./stage1_checkpoints_RR"

def prepare_directories():
    for path in [SAVE_DIR, CHECKPOINT_DIR]:
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            print(f"创建目录: {path}")
        else:
            print(f"目录已存在: {path}")

class KGStage1Dataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        """
        tokenizer: Llama-3 tokenizer
        max_length: 建议 512，以容纳 Known context
        """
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

        target_answer = item['answer']         # 当前要学习的特定三元组目标
        other_candidates = item['train_answers'] # 该查询下的其他所有训练集答案

        if len(other_candidates) > 15:
            sampled_context = random.sample(other_candidates, 15)
        else:
            sampled_context = other_candidates
        
        known_str = ", ".join(sampled_context) if sampled_context else "None"

        # 构造指令和提示词
        instruction = (
            f"Predict the {direction} entities for the query.\n"
            f"Query: {q_ent} --{q_rel}--> ?\n"
            f"Known existing entities: {known_str}\n"
            f"Please predict a different valid entity."
        )
        
        prompt = f"### Instruction:\n{instruction}\n### Response:\n"
        answer = f"{target_answer}<eoe>"

        # 5. Tokenization 处理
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


def train_stage1():
    # 执行文件夹准备
    prepare_directories()

    # 1. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    special_tokens_dict = {'additional_special_tokens': ['<eoe>']}
    tokenizer.add_special_tokens(special_tokens_dict)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. 量化配置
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

    # LoRA 配置
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        modules_to_save=["embed_tokens", "lm_head"]
    )
    model = get_peft_model(model, peft_config)

    # 5. 训练参数（根据新数据量和长度微调）
    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        per_device_train_batch_size=16,        
        gradient_accumulation_steps=4,        
        learning_rate=1e-4,
        num_train_epochs=3,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        fp16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,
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

    print("Starting Training with Knowledge Exclusion Context...")
    trainer.train()

    print(f"Saving final model to {SAVE_DIR}...")
    trainer.model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)

if __name__ == "__main__":
    train_stage1()
