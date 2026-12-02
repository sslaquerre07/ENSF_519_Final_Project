import copy
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM

def freeze(model):
    for param in model.parameters():
        param.requires_grad = False

class BARTTranslator(nn.Module):
    """Zero-shot BART baseline: translate Gen Z slang into standard English
    using a frozen, non-finetuned BART model.

    The translator works on its own copy of `bart_model`, with all parameters
    frozen, so the model passed in is never changed. The input text is formatted
    using `template`. Subclasses can unfreeze layers or add adapter/LoRA parameters to train.
    """

    def __init__(self, bart_model, tokenizer, template="{}", max_length=128):
        super().__init__()
        self.bart_model = copy.deepcopy(bart_model)
        freeze(self.bart_model)
        self.tokenizer = tokenizer
        self.template = template
        self.max_length = max_length
        self.device = next(self.bart_model.parameters()).device

    def tokenize_inputs(self, texts):
        """Format and tokenize a batch of Gen Z sentences."""
        formatted_texts = [self.template.format(text) for text in texts]
        return self.tokenizer(
            formatted_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

    def forward(self, texts, target_texts=None):
        """
        args:
            texts: list of str, batch of Gen Z slang sentences
            target_texts: optional list of str, ground-truth English translations
                (used to compute cross-entropy loss if provided)
        outputs:
            Seq2SeqLMOutput containing `logits` of shape (batch_size, seq_len, vocab_size)
            and `loss` (if `target_texts` is provided)
        """
        inputs = self.tokenize_inputs(texts)

        labels = None
        if target_texts is not None:
            labels = self.tokenizer(
                text_target=target_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).input_ids.to(self.device)
            # Replace padding token id with -100 so loss ignores padding
            labels[labels == self.tokenizer.pad_token_id] = -100

        return self.bart_model(**inputs, labels=labels)

    @torch.no_grad()
    def translate(self, texts, max_new_tokens=60, num_beams=4):
        """Generate standard English translations for a batch of Gen Z sentences."""
        self.eval()
        inputs = self.tokenize_inputs(texts)
        generated_ids = self.bart_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams
        )
        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


class LoRABARTTranslator(BARTTranslator):
    """BART translator fine-tuned with LoRA adapters on attention projections."""

    def __init__(
        self,
        bart_model,
        tokenizer,
        template="{}",
        max_length=128,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=("q_proj", "v_proj"),
    ):
        super().__init__(bart_model, tokenizer, template=template, max_length=max_length)
        config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            inference_mode=False,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
        )
        self.bart_model = get_peft_model(self.bart_model, config)


class ScratchBARTTranslator(BARTTranslator):
    """Smaller BART translator trained from scratch with randomly initialized weights."""

    def __init__(
        self,
        bart_model,
        tokenizer,
        template="{}",
        max_length=128,
        d_model=256,
        num_layers=4,
        num_heads=4,
        ffn_dim=1024,
    ):
        super().__init__(bart_model, tokenizer, template=template, max_length=max_length)
        config = copy.deepcopy(self.bart_model.config)
        config.update(
            {
                "d_model": d_model,
                "encoder_layers": num_layers,
                "decoder_layers": num_layers,
                "encoder_attention_heads": num_heads,
                "decoder_attention_heads": num_heads,
                "encoder_ffn_dim": ffn_dim,
                "decoder_ffn_dim": ffn_dim,
                "max_position_embeddings": max_length,
            }
        )
        self.bart_model = AutoModelForSeq2SeqLM.from_config(config).to(self.device)
