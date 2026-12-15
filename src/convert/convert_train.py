"""Fine-tune a 4-bit Mistral model on verlan and standard French sentence pairs with LoRA."""

import os
from pathlib import Path
import pandas as pd
import torch
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from trl import SFTTrainer

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
NEW_TOK_FILE = RAW_DIR / "GazetteerEntries.xlsx"
CSV_FILE     = PROC_DIR / "verlan_pairs.csv"
OUT_DIR      = PROJECT_ROOT / "models" / "convert" / "latest" / "mistral-verlan-conv"
MAX_SEQ_LEN  = 768
SEED         = 42

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,garbage_collection_threshold:0.6"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

print("Loading tokenizer")
tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_auth_token=True)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

added = 0
if NEW_TOK_FILE.exists():
    vlist = (
        pd.read_excel(NEW_TOK_FILE)["verlan_form"]
        .dropna()
        .astype(str)
        .str.lower()
        .unique()
        .tolist()
    )
    to_add = [v for v in vlist if v not in tok.get_vocab()]
    added = tok.add_tokens(to_add)
    print(f"Added {added} Verlan tokens to vocab.")

print("Loading verlan_pairs.csv …")
df = pd.read_csv(CSV_FILE)

PROMPT_TMPL = (
    "### Instruction: Convert any Verlan words back to standard French.\n"
    "### Input: {src}\n"
    "### Response: {tgt}"
)

# Convert to single 'text' column for SFTTrainer (packing mode minimizes padding)
ds = Dataset.from_pandas(df)
ds = ds.map(
    lambda ex: {"text": PROMPT_TMPL.format(src=ex["src"], tgt=ex["tgt"])},
    remove_columns=list(df.columns),
)

# Guard against extremely long samples (double safety; SFT still truncates to MAX_SEQ_LEN)
def clip_len(x, hard_max=2048):
    t = x["text"]
    return {"text": t[:hard_max]}

ds = ds.map(clip_len)

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

print("Loading base model with 4-bit quantization …")
try:
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        use_auth_token=True,
    )
except Exception:

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
        use_auth_token=True,
    )

# New tokens require expanding embedding / lm_head (align to multiples of 8 for kernel efficiency)
if added > 0:
    model.resize_token_embeddings(len(tok), pad_to_multiple_of=8)

# QLoRA essential: prepare quantized model for training (norm/cast/grad settings)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

lora_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    bf16=True,
    fp16=False,
    learning_rate=1e-4,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    report_to="none",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="paged_adamw_32bit",
    dataloader_num_workers=2,
    seed=SEED,
)

print("Training the conversion adapter")
trainer = SFTTrainer(
    model=model,
    train_dataset=ds,
    tokenizer=tok,
    args=args,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    packing=True,
)

trainer.train()
trainer.model.save_pretrained(OUT_DIR)
print(f"Saved adapter to {OUT_DIR}")
