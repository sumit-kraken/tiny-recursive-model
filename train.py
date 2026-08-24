"""
Training script for TRM and Baseline LLM models on logic puzzles.
"""

import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from trm.baseline import BaselineLLM
from trm.loss import TRMLoss
from trm.model import TRM, EMAModel
from trm.puzzles import PuzzleDataset


def train_epoch_trm(
    model: TRM,
    ema_model: EMAModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: TRMLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_halt = 0.0
    total_exact_match = 0
    total_token_match = 0
    total_tokens = 0
    total_samples = 0
    total_steps_executed = 0

    for batch in dataloader:
        inp = batch["input"].to(device)
        target = batch["target"].to(device)

        optimizer.zero_grad()
        out = model(inp)

        logits = out["logits"]
        halting_logits = out["halting_logits"]
        steps_executed = out["steps_executed"]
        total_steps_executed += steps_executed

        loss, ce_loss, halt_loss = criterion(logits, target, halting_logits)
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        ema_model.update()

        total_loss += loss.item() * inp.size(0)
        total_ce += ce_loss.item() * inp.size(0)
        total_halt += halt_loss.item() * inp.size(0)

        preds = torch.argmax(logits, dim=-1)
        exact_match = (preds == target).all(dim=-1).sum().item()
        token_match = (preds == target).sum().item()

        total_exact_match += exact_match
        total_token_match += token_match
        total_tokens += target.numel()
        total_samples += inp.size(0)

    return {
        "loss": total_loss / total_samples,
        "ce_loss": total_ce / total_samples,
        "halt_loss": total_halt / total_samples,
        "accuracy": total_exact_match / total_samples,
        "token_accuracy": total_token_match / total_tokens,
        "avg_supervision_steps": total_steps_executed / len(dataloader),
    }



def train_epoch_baseline(
    model: BaselineLLM,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_exact_match = 0
    total_samples = 0

    for batch in dataloader:
        inp = batch["input"].to(device)
        target = batch["target"].to(device)

        optimizer.zero_grad()
        out = model(inp)
        logits = out["logits"]

        batch_size, seq_len, vocab_size = logits.shape
        loss = criterion(logits.view(-1, vocab_size), target.view(-1))
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * inp.size(0)

        preds = torch.argmax(logits, dim=-1)
        exact_match = (preds == target).all(dim=-1).sum().item()
        total_exact_match += exact_match
        total_samples += inp.size(0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_exact_match / total_samples,
    }


def evaluate_trm(
    model: TRM,
    ema_model: EMAModel,
    dataloader: DataLoader,
    device: torch.device,
    use_ema: bool = True,
) -> Dict[str, float]:
    if use_ema:
        ema_model.apply_shadow()
    model.eval()

    total_exact_match = 0
    total_token_match = 0
    total_tokens = 0
    total_samples = 0
    total_steps_executed = 0
    start_time = time.time()

    with torch.no_grad():
        for batch in dataloader:
            inp = batch["input"].to(device)
            target = batch["target"].to(device)

            out = model(inp)
            logits = out["logits"]
            steps_executed = out["steps_executed"]
            total_steps_executed += steps_executed

            preds = torch.argmax(logits, dim=-1)
            exact_match = (preds == target).all(dim=-1).sum().item()
            token_match = (preds == target).sum().item()

            total_exact_match += exact_match
            total_token_match += token_match
            total_tokens += target.numel()
            total_samples += inp.size(0)

    elapsed_time = time.time() - start_time
    if use_ema:
        ema_model.restore()

    return {
        "accuracy": total_exact_match / total_samples,
        "token_accuracy": total_token_match / total_tokens,
        "avg_supervision_steps": total_steps_executed / len(dataloader),
        "inference_time_sec": elapsed_time,
        "samples_per_sec": total_samples / elapsed_time,
    }



def evaluate_baseline(
    model: BaselineLLM,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_exact_match = 0
    total_samples = 0
    start_time = time.time()

    with torch.no_grad():
        for batch in dataloader:
            inp = batch["input"].to(device)
            target = batch["target"].to(device)

            out = model(inp)
            logits = out["logits"]

            preds = torch.argmax(logits, dim=-1)
            exact_match = (preds == target).all(dim=-1).sum().item()
            total_exact_match += exact_match
            total_samples += inp.size(0)

    elapsed_time = time.time() - start_time

    return {
        "accuracy": total_exact_match / total_samples,
        "inference_time_sec": elapsed_time,
        "samples_per_sec": total_samples / elapsed_time,
    }
