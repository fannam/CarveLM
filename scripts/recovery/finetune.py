"""Recovery fine-tuning of a (pruned) causal LM on WikiText with Accelerate.

    accelerate launch scripts/recovery/finetune.py --preset qwen
    accelerate launch scripts/recovery/finetune.py --preset llama --model-name my-org/pruned-llama --num-epochs 1

Presets hold the hyper-parameters previously in finetune_llama.py / finetune_qwen.py;
every field can be overridden on the command line. Weights & Biases logging is used
when ``WANDB_API_KEY`` is set in the environment (the key is never taken from
arguments or files); without it, metrics are only printed.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
from dataclasses import dataclass


@dataclass
class FinetuneConfig:
    model_name: str
    output_dir: str
    run_name: str
    wandb_project: str = "supervised_finetune_wikitext"
    dataset_name: str = "EleutherAI/wikitext_document_level"
    dataset_config: str = "wikitext-103-raw-v1"
    num_train_samples: int = 30000
    min_token_length: int = 150
    max_length: int = 256
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    learning_rate: float = 5e-5
    num_epochs: int = 5
    gradient_accumulation_steps: int = 8
    seed: int = 13
    log_every_n_steps: int = 10
    warmup_steps: int = 100
    eta_min: float = 5e-7


PRESETS: dict[str, FinetuneConfig] = {
    "llama": FinetuneConfig(
        model_name="TheGardener/Llama-0.93B-mlp",
        output_dir="llama3.2-0.93b-finetuned-wikitext-pytorch",
        run_name="Llama3.2-0.93B",
        min_token_length=200,
        learning_rate=2e-4,
        num_epochs=2,
        seed=21,
        warmup_steps=20,
        eta_min=2e-7,
    ),
    "qwen": FinetuneConfig(
        model_name="TheGardener/Qwen2.5-0.33B-base",
        output_dir="qwen2.5-0.33b-finetuned-wikitext-pytorch",
        run_name="Qwen2.5-0.33B-base",
    ),
}


# Field annotations are strings under ``from __future__ import annotations``.
_ARG_TYPES = {"str": str, "int": int, "float": float}


def parse_args(argv: list[str] | None = None) -> FinetuneConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    for field in dataclasses.fields(FinetuneConfig):
        arg_type = _ARG_TYPES[field.type]
        parser.add_argument("--" + field.name.replace("_", "-"), dest=field.name, type=arg_type, default=None)
    args = parser.parse_args(argv)
    overrides = {
        field.name: getattr(args, field.name)
        for field in dataclasses.fields(FinetuneConfig)
        if getattr(args, field.name) is not None
    }
    return dataclasses.replace(PRESETS[args.preset], **overrides)


def wandb_enabled() -> bool:
    """Log in to W&B from ``WANDB_API_KEY`` if it is set; return whether to log there."""
    wandb_key = os.getenv("WANDB_API_KEY")
    if not wandb_key:
        return False
    try:
        import wandb

        wandb.login(key=wandb_key)
    except Exception as exc:  # noqa: BLE001 - a tracker problem must not stop training
        print(f"Could not log in to W&B ({exc}); continuing without it.")
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    import torch
    from accelerate import Accelerator
    from datasets import load_dataset
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = parse_args(argv)
    best_model_dir = os.path.join(cfg.output_dir, "best_model")

    use_wandb = wandb_enabled()
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        log_with="wandb" if use_wandb else None,
    )
    if use_wandb:
        accelerator.init_trackers(
            project_name=cfg.wandb_project,
            config=dataclasses.asdict(cfg),
            init_kwargs={"wandb": {"name": cfg.run_name}},
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=torch.bfloat16)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    dataset = load_dataset(cfg.dataset_name, cfg.dataset_config)
    shuffled = dataset["train"].shuffle(seed=cfg.seed)

    def get_token_length(examples):
        return {"length": [len(ids) for ids in tokenizer(examples["page"])["input_ids"]]}

    with accelerator.main_process_first():
        with_lengths = shuffled.map(get_token_length, batched=True, num_proc=os.cpu_count())
    filtered = with_lengths.filter(lambda ex: ex["length"] > cfg.min_token_length, num_proc=os.cpu_count())
    actual_samples = min(cfg.num_train_samples, len(filtered))
    if actual_samples < cfg.num_train_samples:
        print(f"Only {actual_samples} samples > {cfg.min_token_length} tokens available.")

    train_raw = filtered.select(range(actual_samples))
    eval_raw = dataset["validation"]

    def tokenize_and_format(examples):
        tok = tokenizer(examples["page"], padding="max_length", truncation=True, max_length=cfg.max_length)
        # Padding must not contribute to the loss (pad is often eos, which is a real token).
        tok["labels"] = [
            [token if keep else -100 for token, keep in zip(ids, mask, strict=True)]
            for ids, mask in zip(tok["input_ids"], tok["attention_mask"], strict=True)
        ]
        return tok

    with accelerator.main_process_first():
        train_ds = train_raw.map(tokenize_and_format, batched=True, remove_columns=train_raw.column_names)
        eval_ds = eval_raw.map(tokenize_and_format, batched=True, remove_columns=eval_raw.column_names)
    train_ds.set_format(type="torch")
    eval_ds.set_format(type="torch")

    train_loader = DataLoader(train_ds, batch_size=cfg.per_device_train_batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=cfg.per_device_eval_batch_size)

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate)
    total_steps = cfg.num_epochs * math.ceil(len(train_loader) / cfg.gradient_accumulation_steps)
    warmup_scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: step / max(1, cfg.warmup_steps) if step < cfg.warmup_steps else 1.0,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps - cfg.warmup_steps), eta_min=cfg.eta_min
    )

    model, optimizer, train_loader, eval_loader = accelerator.prepare(model, optimizer, train_loader, eval_loader)

    best_eval_loss = float("inf")
    progress_bar = tqdm(range(total_steps), disable=not accelerator.is_local_main_process, desc="Training")
    completed_steps = 0

    for epoch in range(cfg.num_epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            with accelerator.accumulate(model):
                loss = model(**batch).loss
                total_loss += loss.detach().float()
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    (warmup_scheduler if completed_steps < cfg.warmup_steps else cosine_scheduler).step()
                    optimizer.zero_grad()
                    progress_bar.update(1)
                    completed_steps += 1
                    if completed_steps % cfg.log_every_n_steps == 0:
                        lr = optimizer.param_groups[0]["lr"]
                        accelerator.log(
                            {"train_loss_step": loss.item(), "learning_rate": lr, "step": completed_steps},
                            step=completed_steps,
                        )
                        progress_bar.set_postfix({"loss": loss.item(), "lr": lr})
            if completed_steps >= total_steps:
                break

        avg_epoch_loss = total_loss.item() / len(train_loader)
        accelerator.log({"train_loss_epoch": avg_epoch_loss, "epoch": epoch + 1})
        if accelerator.is_main_process:
            print(f"Epoch {epoch + 1} train loss: {avg_epoch_loss:.4f}")

        model.eval()
        eval_losses = []
        for batch in tqdm(eval_loader, desc="Evaluating", disable=not accelerator.is_local_main_process):
            with torch.no_grad():
                outputs = model(**batch)
            eval_losses.append(accelerator.gather(outputs.loss.repeat(batch["input_ids"].size(0))))
        eval_loss = torch.mean(torch.cat(eval_losses)[: len(eval_ds)]).item()
        perplexity = math.exp(eval_loss) if eval_loss < 100 else float("inf")
        accelerator.log({"eval_loss": eval_loss, "perplexity": perplexity, "epoch": epoch + 1})
        if accelerator.is_main_process:
            print(f"Epoch {epoch + 1} eval loss: {eval_loss:.4f}, ppl: {perplexity:.2f}")
            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                print(f"New best model (eval loss {eval_loss:.4f}); saving to {best_model_dir}")
                accelerator.unwrap_model(model).save_pretrained(best_model_dir)
                tokenizer.save_pretrained(best_model_dir)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        os.makedirs(cfg.output_dir, exist_ok=True)
        accelerator.unwrap_model(model).save_pretrained(cfg.output_dir)
        tokenizer.save_pretrained(cfg.output_dir)
        print(f"Final model saved to {cfg.output_dir}; best model in {best_model_dir}")
    if use_wandb:
        accelerator.end_training()


if __name__ == "__main__":
    main()
