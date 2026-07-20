"""Static regression tests for bugs that change every compared method."""

import ast
from pathlib import Path


TRAINER_DIR = Path(__file__).resolve().parents[1] / "verl" / "verl" / "trainer"
TRAINERS = (
    TRAINER_DIR / "fsdp_dft_trainer.py",
    TRAINER_DIR / "fsdp_sft_trainer.py",
)


def _function(tree, name):
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )


def test_micro_batch_loss_is_normalized_before_backward():
    for trainer in TRAINERS:
        tree = ast.parse(trainer.read_text())
        compute = _function(tree, "_compute_loss_and_backward")
        assert "n_micro_batches" in [argument.arg for argument in compute.args.args]

        loss_divisions = []
        backward_calls = []
        for node in ast.walk(compute):
            if isinstance(node, ast.Assign):
                targets_loss = any(
                    isinstance(target, ast.Name) and target.id == "loss"
                    for target in node.targets
                )
                divides_by_micro_batches = (
                    isinstance(node.value, ast.BinOp)
                    and isinstance(node.value.op, ast.Div)
                    and isinstance(node.value.right, ast.Name)
                    and node.value.right.id == "n_micro_batches"
                )
                if targets_loss and divides_by_micro_batches:
                    loss_divisions.append(node.lineno)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "backward"
            ):
                backward_calls.append(node.lineno)
        assert len(loss_divisions) == 1, trainer
        assert len(backward_calls) == 1, trainer
        assert loss_divisions[0] < backward_calls[0], trainer


def test_training_step_passes_accumulation_count_into_backward_path():
    for trainer in TRAINERS:
        tree = ast.parse(trainer.read_text())
        training_step = _function(tree, "training_step")
        calls = [
            node
            for node in ast.walk(training_step)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_compute_loss_and_backward"
        ]
        assert len(calls) == 1, trainer
        keyword = next(
            item for item in calls[0].keywords if item.arg == "n_micro_batches"
        )
        assert isinstance(keyword.value, ast.Name), trainer
        assert keyword.value.id == "n_micro_batches", trainer


def test_response_mask_remains_predictor_aligned():
    for trainer in TRAINERS:
        source = trainer.read_text()
        assert 'batch.pop("loss_mask")[:, :-1]' in source, trainer
        assert 'batch.pop("loss_mask")[:, 1:]' not in source, trainer
