from functools import lru_cache

from transformers import AutoTokenizer, DataCollatorForSeq2Seq

from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from datasets import load_from_disk

@lru_cache(maxsize=4)
def _get_tokenizer(model_name):
    return AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples, tokenizer, max_input_length, max_target_length):

    inputs = [
        instruction + " " + input_text
        for instruction, input_text in zip(examples["instruction"], examples["input"])
    ]

    model_inputs = tokenizer(
        inputs,
        max_length=max_input_length,
        truncation=True,
        padding="max_length",
    )
    
    targets = tokenizer(
        text_target=examples["output"],
        max_length=max_target_length,
        truncation=True,
        padding="max_length",
    )

    model_inputs["labels"] = targets["input_ids"]

    return model_inputs

def get_loader(tokenizer, data_dir, split, batch_size, max_examples=None, seed=42):
    dataset = GZtEDataset(data_dir, split)
    generator = torch.Generator().manual_seed(seed)

    if max_examples is not None:
        if max_examples < 1:
            raise ValueError("max_examples must be at least 1 or None.")
        if max_examples < len(dataset):
            indices = torch.randperm(len(dataset), generator=generator)[:max_examples].tolist()
            dataset = Subset(dataset, indices)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt"
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
        generator=generator,
    )

    return loader

class GZtEDataset(Dataset):
    def __init__(self, data_dir, split):
        dataset = load_from_disk(data_dir)

        self.data = dataset[split].with_format(
            "torch",
            columns=[
                "input_ids",
                "attention_mask",
                "labels"
            ]
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

