"""
Executable script to run training and comparative benchmarking between TRM and Gemini API (or local Baseline LLM).
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluate import format_benchmark_table, plot_benchmark_comparison
from train import evaluate_baseline, evaluate_trm, train_epoch_baseline, train_epoch_trm
from trm.baseline import BaselineLLM
from trm.gemini_baseline import GeminiEvaluator, evaluate_gemini
from trm.openrouter_baseline import OpenRouterEvaluator, evaluate_openrouter
from trm.loss import TRMLoss
from trm.model import TRM, EMAModel
from trm.puzzles import MazeGenerator, PuzzleDataset, SudokuGenerator


def run_puzzle_experiment(
    puzzle_type: str = "maze",
    num_train_samples: int = 150,
    num_test_samples: int = 30,
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 1e-3,
    device_str: str = "cpu",
    use_api: bool = True,
    gemini_model: str = "gemini-flash-latest",
    openrouter_model: str = "google/gemma-4-26b-a4b-it:free",
    max_api_samples: int = 15,
):
    print(f"\n========================================================")
    print(f"   STARTING EXPERIMENT: {puzzle_type.upper()} PUZZLE (TRM vs LLM Baseline)")
    print(f"========================================================")

    device = torch.device(device_str if torch.cuda.is_available() and device_str != "cpu" else "cpu")
    print(f"Using Compute Device: {device}")

    # 1. Dataset Generation
    if puzzle_type.lower() == "maze":
        grid_size = 10
        maze_gen = MazeGenerator(size=grid_size, obstacle_prob=0.25)
        train_raw = maze_gen.generate_dataset(num_train_samples)
        test_raw = maze_gen.generate_dataset(num_test_samples)
        vocab_size = MazeGenerator.VOCAB_SIZE
        grid_shape = (grid_size, grid_size)
        seq_len = grid_size * grid_size
    elif puzzle_type.lower() == "sudoku":
        sudoku_size = 4
        sudoku_gen = SudokuGenerator(size=sudoku_size, mask_prob=0.5)
        train_raw = sudoku_gen.generate_dataset(num_train_samples)
        test_raw = sudoku_gen.generate_dataset(num_test_samples)
        vocab_size = sudoku_gen.vocab_size
        grid_shape = (sudoku_size, sudoku_size)
        seq_len = sudoku_size * sudoku_size
    else:
        raise ValueError(f"Unknown puzzle type: {puzzle_type}")

    train_ds = PuzzleDataset(train_raw, augment=True, grid_shape=grid_shape)
    test_ds = PuzzleDataset(test_raw, augment=False, grid_shape=grid_shape)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 2. Instantiate TRM (Configured per puzzle complexity)
    if puzzle_type.lower() == "sudoku":
        trm_model = TRM(
            vocab_size=vocab_size,
            dim=128,
            num_layers=2,
            num_heads=4,
            n_latent_steps=4,
            t_recursions=2,
            n_supervision_steps=4,
            max_seq_len=seq_len,
        ).to(device)
    else:
        trm_model = TRM(
            vocab_size=vocab_size,
            dim=64,
            num_layers=2,
            num_heads=4,
            n_latent_steps=2,
            t_recursions=1,
            n_supervision_steps=2,
            max_seq_len=seq_len,
        ).to(device)

    ema_trm = EMAModel(trm_model, decay=0.99)
    trm_params = trm_model.get_num_params()
    print(f"TRM Parameter Count: {trm_params:,}")


    # 3. Train TRM
    print(f"\n--- Training TRM ({epochs} Epochs) ---")
    trm_opt = torch.optim.AdamW(trm_model.parameters(), lr=lr, weight_decay=0.01)
    trm_loss_fn = TRMLoss()

    for epoch in range(1, epochs + 1):
        metrics = train_epoch_trm(trm_model, ema_trm, train_loader, trm_opt, trm_loss_fn, device)
        eval_metrics = evaluate_trm(trm_model, ema_trm, test_loader, device)
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] TRM Train Loss: {metrics['loss']:.4f} | "
            f"Test Exact Acc: {eval_metrics['accuracy']*100:.1f}% | "
            f"Test Token Acc: {eval_metrics['token_accuracy']*100:.1f}% | "
            f"Avg Sup Steps: {eval_metrics['avg_supervision_steps']:.2f}"
        )


    trm_res = evaluate_trm(trm_model, ema_trm, test_loader, device)
    trm_res["num_params"] = trm_params
    trm_res["t_recursions"] = trm_model.t_recursions
    trm_res["n_latent_steps"] = trm_model.n_latent_steps

    # 4. Evaluate Baseline LLM (OpenRouter API, Gemini API, or Local LLM Fallback)
    openrouter_evaluator = OpenRouterEvaluator(model_name=openrouter_model)
    gemini_evaluator = GeminiEvaluator(model_name=gemini_model)

    if use_api and openrouter_evaluator.is_configured():
        print(f"\n--- Evaluating OpenRouter API Baseline ({openrouter_model}) ---")
        llm_res = evaluate_openrouter(
            evaluator=openrouter_evaluator,
            dataloader=test_loader,
            puzzle_type=puzzle_type,
            grid_shape=grid_shape,
            max_samples=max_api_samples,
        )
        llm_res["model_name"] = f"OpenRouter ({openrouter_model})"
    elif use_api and gemini_evaluator.is_configured():
        print(f"\n--- Evaluating Gemini API Baseline ({gemini_model}) ---")
        llm_res = evaluate_gemini(
            evaluator=gemini_evaluator,
            dataloader=test_loader,
            puzzle_type=puzzle_type,
            grid_shape=grid_shape,
            max_samples=max_api_samples,
        )
        llm_res["model_name"] = f"Gemini ({gemini_model})"
    else:
        if use_api:
            print("\n[Notice] Neither OPENROUTER_API_KEY nor GEMINI_API_KEY detected.")
            print("Falling back to training local PyTorch Transformer baseline...")

        print(f"\n--- Training Local Transformer Baseline ({epochs} Epochs) ---")
        llm_model = BaselineLLM(
            vocab_size=vocab_size,
            dim=128,
            num_layers=3,
            num_heads=4,
            ffn_dim=512,
            max_seq_len=seq_len,
        ).to(device)
        llm_opt = torch.optim.AdamW(llm_model.parameters(), lr=lr, weight_decay=0.01)
        llm_loss_fn = nn.CrossEntropyLoss()

        for epoch in range(1, epochs + 1):
            train_epoch_baseline(llm_model, train_loader, llm_opt, llm_loss_fn, device)

        llm_res = evaluate_baseline(llm_model, test_loader, device)
        llm_res["num_params"] = llm_model.get_num_params()
        llm_res["model_name"] = "Baseline Transformer LLM"

    # 5. Final Benchmark Comparison
    print(f"\n--- Final Benchmark Evaluation ({puzzle_type.upper()}) ---")
    table_md = format_benchmark_table(trm_res, llm_res, puzzle_type.capitalize())
    print(table_md)

    plot_path = f"benchmark_{puzzle_type.lower()}.png"
    plot_benchmark_comparison(trm_res, llm_res, puzzle_type.capitalize(), save_path=plot_path)

    return {
        "puzzle_type": puzzle_type,
        "table_md": table_md,
        "plot_path": plot_path,
        "trm_res": trm_res,
        "llm_res": llm_res,
    }


def main():
    parser = argparse.ArgumentParser(description="Run TRM vs OpenRouter / Gemini Comparative Benchmark")
    parser.add_argument("--openrouter-model", type=str, default="google/gemma-4-26b-a4b-it:free", help="OpenRouter model identifier")
    parser.add_argument("--gemini-model", type=str, default="gemini-flash-latest", help="Gemini model name")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs for TRM")
    parser.add_argument("--api-samples", type=int, default=5, help="Max test samples for API evaluation")
    args = parser.parse_args()





    run_puzzle_experiment(
        puzzle_type="maze",
        num_train_samples=150,
        num_test_samples=30,
        epochs=args.epochs,
        batch_size=32,
        gemini_model=args.gemini_model,
        openrouter_model=args.openrouter_model,
        max_api_samples=args.api_samples,
    )

    run_puzzle_experiment(
        puzzle_type="sudoku",
        num_train_samples=150,
        num_test_samples=30,
        epochs=args.epochs,
        batch_size=32,
        gemini_model=args.gemini_model,
        openrouter_model=args.openrouter_model,
        max_api_samples=args.api_samples,
    )

    print("\n========================================================")
    print("      ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("========================================================")


if __name__ == "__main__":
    main()


