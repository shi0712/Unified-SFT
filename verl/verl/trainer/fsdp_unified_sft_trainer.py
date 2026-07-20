"""Canonical entrypoint for the unified SFT-family trainer.

The implementation remains in ``fsdp_dft_trainer`` to preserve compatibility
with the upstream PriFT scripts.  This module is intentionally only an alias:
there is one trainer implementation, not one copied trainer per objective.
"""

from verl.trainer.fsdp_dft_trainer import (  # noqa: F401
    FSDPSFTTrainer,
    create_sft_dataset,
    main,
    run_sft,
)


if __name__ == "__main__":
    main()
