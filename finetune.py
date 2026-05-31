from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader 
# 1. Load SST-2 dataset
dataset = load_dataset("nyu-mll/glue","sst2")
print(dataset.keys())

# 2. Load tokenizer and tokenize the dataset
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
def tokenize(batch):
    return tokenizer(batch["sentence"],truncation = True, padding = "max_length", max_length = 128)
tokenized = dataset.map(tokenize,batched=True)

tokenized.set_format("torch",columns=["input_ids","label","attention_mask"])

train_loader = DataLoader(tokenized["train"],batch_size=32,shuffle=True)

# 3. Load model (AutoModelForSequenceClassification, num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")

# 4. Wrapping with LoRA 
lora = LoraConfig(r=8,lora_alpha=16,target_modules=["query","value","key","dense"])
x = get_peft_model(model,lora)
# 5. Single training loop — one epoch, print loss every 50 steps
optimizer = AdamW(x.parameters(),lr=2e-4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = x.to(device)
for i,batch in enumerate(train_loader):
    optimizer.zero_grad()
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["label"].to(device)

    output = x(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = output.loss
    loss.backward()
    optimizer.step()
    if i%50==0: print(i//50,loss)

    
model.save_pretrained("base_model_with_head/")
x.save_pretrained("lora_adapter/")