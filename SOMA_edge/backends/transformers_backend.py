"""PyTorch + BitsAndBytes 4-bit NF4 backend for GPU tiers (Tier A / Tier B)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ..config import EdgeConfig
from .base import GenerationParams, InferenceBackend


class TransformersBackend(InferenceBackend):
    """4-bit NF4 quantized Transformers backend with optional PEFT LoRA and soft-prompt support."""

    name = "transformers"
    supports_soft_prompts = True

    def __init__(self, config: EdgeConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id, trust_remote_code=True)
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        q_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            quantization_config=q_config,
            device_map="auto",
            trust_remote_code=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
            use_kernels=False,
        )

        if config.enable_lora:
            try:
                from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

                self.model = prepare_model_for_kbit_training(self.model, use_gradient_checkpointing=True)
                lora_cfg = LoraConfig(
                    r=16,
                    lora_alpha=32,
                    target_modules=["q_proj", "v_proj"],
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.model = get_peft_model(self.model, lora_cfg)
            except Exception:
                pass

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def device(self) -> torch.device:
        return self.model.device

    def generate(
        self,
        messages: List[Dict[str, str]],
        params: GenerationParams,
        soft_prompt_embeds: Optional[Any] = None,
    ) -> str:
        encoded = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        )
        input_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        input_ids = input_ids.to(self.model.device)

        with torch.no_grad():
            if soft_prompt_embeds is not None:
                token_embeds = self.model.get_input_embeddings()(input_ids)
                sp = soft_prompt_embeds.to(device=token_embeds.device, dtype=token_embeds.dtype)
                combined = torch.cat([sp, token_embeds], dim=1)
                attn_mask = torch.ones(combined.shape[:2], device=combined.device, dtype=torch.long)
                out = self.model.generate(
                    inputs_embeds=combined,
                    attention_mask=attn_mask,
                    max_new_tokens=params.max_tokens,
                    temperature=max(0.05, params.temperature),
                    top_p=params.top_p,
                    repetition_penalty=params.repetition_penalty,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()

            out = self.model.generate(
                input_ids,
                max_new_tokens=params.max_tokens,
                temperature=max(0.05, params.temperature),
                top_p=params.top_p,
                repetition_penalty=params.repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            return self.tokenizer.decode(out[0][input_ids.shape[1] :], skip_special_tokens=True).strip()
