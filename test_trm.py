"""
Unit Tests for Tiny Recursive Model (TRM) and Comparative Suite
"""

import torch

from trm.baseline import BaselineLLM
from trm.loss import TRMLoss
from trm.model import TRM, EMAModel
from trm.puzzles import MazeGenerator, PuzzleDataset, SudokuGenerator


def test_trm_architecture():
    print("--- Testing TRM Architecture & Shapes ---")
    vocab_size = 10
    batch_size = 4
    seq_len = 16

    model = TRM(
        vocab_size=vocab_size,
        dim=64,
        num_layers=2,
        num_heads=4,
        n_latent_steps=3,
        t_recursions=2,
        n_supervision_steps=4,
        max_seq_len=seq_len,
    )

    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    out = model(x)

    logits = out["logits"]
    halting_logits = out["halting_logits"]
    steps = out["steps_executed"]

    assert logits.shape == (batch_size, seq_len, vocab_size), f"Expected logits shape (4, 16, 10), got {logits.shape}"
    assert halting_logits.shape == (batch_size,), f"Expected halting logits shape (4,), got {halting_logits.shape}"
    assert steps == 4, f"Expected 4 supervision steps executed, got {steps}"

    params = model.get_num_params()
    print(f"TRM initialization successful! Total Parameters: {params:,}")


def test_gradient_flow_and_loss():
    print("--- Testing Loss & Gradient Flow ---")
    vocab_size = 10
    batch_size = 2
    seq_len = 16

    model = TRM(
        vocab_size=vocab_size,
        dim=64,
        num_layers=2,
        num_heads=4,
        n_latent_steps=2,
        t_recursions=2,
        n_supervision_steps=2,
    )
    criterion = TRMLoss()

    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    target = torch.randint(0, vocab_size, (batch_size, seq_len))

    out = model(x)
    loss, ce_loss, halt_loss = criterion(out["logits"], target, out["halting_logits"])

    assert not torch.isnan(loss), "Loss contains NaN"
    loss.backward()

    # Verify gradients exist for backbone network
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient!"

    print("Gradient flow and TRMLoss check passed!")


def test_ema_model():
    print("--- Testing EMA Wrapper ---")
    model = TRM(vocab_size=10, dim=32, num_layers=2)
    ema = EMAModel(model, decay=0.9)

    # Mutate parameters
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)

    ema.update()
    ema.apply_shadow()
    ema.restore()
    print("EMA shadow weight updates and restoration passed!")


def test_baseline_llm():
    print("--- Testing Baseline LLM ---")
    vocab_size = 10
    baseline = BaselineLLM(vocab_size=vocab_size, dim=128, num_layers=6, num_heads=4)
    x = torch.randint(0, vocab_size, (2, 16))
    out = baseline(x)

    assert out["logits"].shape == (2, 16, vocab_size)
    print(f"Baseline LLM Parameter Count: {baseline.get_num_params():,}")


def test_puzzle_generators():
    print("--- Testing Logic Puzzle Generators ---")
    maze_gen = MazeGenerator(size=6, obstacle_prob=0.2)
    maze_data = maze_gen.generate_dataset(num_samples=5)
    assert len(maze_data) == 5
    assert maze_data[0]["input"].shape == (36,)

    sudoku_gen = SudokuGenerator(size=4, mask_prob=0.5)
    sudoku_data = sudoku_gen.generate_dataset(num_samples=5)
    assert len(sudoku_data) == 5
    assert sudoku_data[0]["input"].shape == (16,)

    dataset = PuzzleDataset(maze_data, augment=True, grid_shape=(6, 6))
    sample = dataset[0]
    assert sample["input"].shape == (36,)
    print("Maze and Sudoku puzzle datasets created and verified successfully!")


from trm.gemini_baseline import (
    maze_tensor_to_prompt,
    parse_maze_response,
    sudoku_tensor_to_prompt,
    parse_sudoku_response,
)


def test_gemini_baseline_parsing():
    print("--- Testing Gemini Baseline Prompting & Parsing ---")
    
    # 1. Test Sudoku prompt & response parser
    sudoku_inp = torch.tensor([1, 2, 0, 4, 3, 4, 1, 2, 2, 1, 4, 3, 4, 3, 2, 1])
    sudoku_prompt = sudoku_tensor_to_prompt(sudoku_inp, (4, 4))
    assert "Solve this 4x4 Sudoku" in sudoku_prompt

    mock_sudoku_res = "1 2 3 4\n3 4 1 2\n2 1 4 3\n4 3 2 1"
    parsed_sudoku = parse_sudoku_response(mock_sudoku_res, (4, 4))
    assert parsed_sudoku is not None
    assert parsed_sudoku.shape == (16,)
    assert (parsed_sudoku == torch.tensor([1, 2, 3, 4, 3, 4, 1, 2, 2, 1, 4, 3, 4, 3, 2, 1])).all()

    # 2. Test Maze prompt & response parser
    maze_inp = torch.tensor([
        3, 1, 1, 1,
        2, 2, 1, 2,
        1, 1, 1, 2,
        1, 2, 1, 4
    ])
    maze_prompt = maze_tensor_to_prompt(maze_inp, (4, 4))
    assert "Solve this 4x4 maze" in maze_prompt

    mock_maze_res = "S**.\n##*#\n..*#\n.#*G"
    parsed_maze = parse_maze_response(mock_maze_res, (4, 4))
    assert parsed_maze is not None
    assert parsed_maze.shape == (16,)
    assert parsed_maze[1].item() == 5  # Step marked with '*'

    print("Gemini Baseline prompt & parser verification passed!")


if __name__ == "__main__":
    test_trm_architecture()
    test_gradient_flow_and_loss()
    test_ema_model()
    test_baseline_llm()
    test_puzzle_generators()
    test_gemini_baseline_parsing()
    print("\nALL UNIT TESTS PASSED SUCCESSFULLY!")

