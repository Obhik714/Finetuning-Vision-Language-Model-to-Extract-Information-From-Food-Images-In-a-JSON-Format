import torch
import pickle
from trl import SFTConfig, SFTTrainer
from src.config import CHECKPOINT, MODEL_KWARGS,EPOCHS
from transformers import AutoProcessor,AutoModelForImageTextToText
from src.utils import count_parameters, convert_message_to_list_of_images

with open('data/processed/train_dataset.pkl') as f:
  train_dataset=pickle.load(f)

with open('data/processed/test_dataset.pkl') as f:
  test_dataset=pickle.load(f)

model=AutoModelForImageTextToText.from_pretrained(CHECKPOINT,**MODEL_KWARGS)
processor=AutoProcessor.from_pretrained(CHECKPOINT)

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

total_parameters,trainable_parameters,frozen_parameters=count_parameters(model)

for p in model.model.vision_model.parameters():
  p.requires_grad=False

def collate_fn(examples):
  texts=[]
  images=[]
  for example in examples:
    image=convert_message_to_list_of_images(example['messages'])
    text=processor.apply_chat_template(example['messages'],tokenize=False,add_generation_prompt=False)
    texts.append(text)
    images.append(image)
  input_batch=processor(
      text=texts,
      images=images,
      padding=True,
      return_tensors='pt'
  )
  labels=input_batch['input_ids'].clone()
  image_token_id=processor.tokenizer.convert_tokens_to_ids("<image>")
  labels[labels==image_token_id]=-100
  labels[labels==processor.tokenizer.pad_token_id]=-100
  input_batch['labels']=labels
  return input_batch

training_args = SFTConfig(
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    optim="adamw_torch_fused",
    logging_steps=25,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-4,
    bf16=True,
    save_total_limit=1,
    max_grad_norm=1.0,
    warmup_ratio=0.03,
    lr_scheduler_type="constant",
    push_to_hub=False,
    report_to="none",
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },
    dataset_text_field="",
    dataset_kwargs={"skip_prepare_dataset": True},
    load_best_model_at_end=True,
    remove_unused_columns = False
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=processor,
    data_collator=collate_fn
)

trainer.train()

trainer.save_model('models/finetuned_model')
processor.save_pretrained('models/finetuned_model')

log_history=trainer.state.log_history

train_losses=[log['loss'] for log in log_history if 'loss' in log]

val_losses=[log['eval_loss'] for log in log_history if 'eval_loss' in log]