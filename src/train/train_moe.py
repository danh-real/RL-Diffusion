# Use the modified diffusers & peft library
import sys
import os

workspace_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../custom"))
if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)
    
workspace_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src"))
if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)

from torch.utils.data import DataLoader
import torch
import lightning as L
import yaml
import os
import random
import time
import numpy as np
from datasets import load_dataset

from .data import (
    EditDataset,
    OminiDataset,
    EditDataset_with_Omini,
    EditDataset_AnyEdit
)
from .model import OminiModel
from .callbacks import TrainingCallback, TimingCallback
from .editscore_reward import EditScoreReward


def get_rank():
    try:
        rank = int(os.environ.get("LOCAL_RANK"))
    except:
        rank = 0
    return rank


def get_config():
    config_path = os.environ.get("XFL_CONFIG")
    assert config_path is not None, "Please set the XFL_CONFIG environment variable"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def init_wandb(wandb_config):
    import wandb

    try:
        wandb.init(
            project=wandb_config["project"],
            name=f'[{time.strftime("%Y%m%d-%H%M%S")}] {wandb_config["run_name"]}',
            config={},
        )
    except Exception as e:
        print("Failed to initialize WanDB:", e)


def main():
    # Initialize
    is_main_process, rank = get_rank() == 0, get_rank()
    torch.cuda.set_device(rank)
    config = get_config()
    training_config = config["train"]
    run_name = time.strftime("%Y%m%d-%H%M%S")

    seed = 666
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

    # Initialize WanDB
    wandb_config = training_config.get("wandb", None)
    if wandb_config is not None and is_main_process:
        init_wandb(wandb_config)

    print("Rank:", rank)
    if is_main_process:
        print("Config:", config)

    if 'use_offset_noise' not in config.keys():
        config['use_offset_noise'] = False

    # Initialize dataset and dataloader
    dataset_cfg = training_config["dataset"]
    dtype = dataset_cfg["type"]

    if dtype == "edit":
        dataset = EditDataset(
            load_dataset("osunlp/MagicBrush"),
            condition_size=dataset_cfg["condition_size"],
            target_size=dataset_cfg["target_size"],
            drop_text_prob=dataset_cfg["drop_text_prob"],
        )
    elif dtype == "omini":
        dataset = OminiDataset(
            json_path=dataset_cfg["json_path"],
            root_path=dataset_cfg["root_path"],
            condition_size=dataset_cfg["condition_size"],
            target_size=dataset_cfg["target_size"],
            drop_text_prob=dataset_cfg["drop_text_prob"],
            specific_task=dataset_cfg.get("specific_task"),
        )
    elif dtype == "edit_with_omini":
        omni = load_dataset("parquet", data_files=os.path.abspath(dataset_cfg["path"]), split="train")
        magic = load_dataset("osunlp/MagicBrush")
        dataset = EditDataset_with_Omini(
            magic, omni,
            condition_size=dataset_cfg["condition_size"],
            target_size=dataset_cfg["target_size"],
            drop_text_prob=dataset_cfg["drop_text_prob"],
        )
    elif dtype == "any_edit":
        dataset = EditDataset_AnyEdit(
            json_path=dataset_cfg["json_path"],
            root_path=dataset_cfg["root_path"],
            condition_size=dataset_cfg["condition_size"],
            target_size=dataset_cfg["target_size"],
            drop_text_prob=dataset_cfg["drop_text_prob"],
            specific_task=dataset_cfg["specific_task"],
        )
    else:
        raise ValueError(f"Unknown dataset type: {dtype!r}")

    print("Dataset length:", len(dataset))
    train_loader = DataLoader(
        dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=training_config["dataloader_workers"],
    )

    # RL reward model (see src/train/editscore_reward.py). Loaded once, in-process, frozen --
    # only instantiated when the config actually enables RL (rl_coeff > 0.0), so rl_config can
    # stay in the yaml for a supervised-only run without paying for the EditScore VLM load.
    rl_config = training_config.get("rl")
    reward_model = None
    if rl_config is not None and rl_config["rl_coeff"] > 0.0:
        reward_cfg = rl_config.get("reward", {})
        reward_model = EditScoreReward(
            model_id=reward_cfg.get("model_id", "Qwen/Qwen3-VL-8B-Instruct"),
            lora_id=reward_cfg.get("lora_id", "EditScore/EditScore-Qwen3-VL-8B-Instruct"),
            device=reward_cfg.get("device", "cuda:0"),
            dtype=getattr(torch, reward_cfg.get("dtype", "bfloat16")),
            k_ensemble=reward_cfg.get("k_ensemble", 1),
            aggregation=reward_cfg.get("aggregation", "min"),
        )

    # Initialize model
    trainable_model = OminiModel(
        flux_fill_id=config["flux_path"],
        lora_path=config["lora_path"],
        lora_config=training_config["lora_config"],
        device=f"cuda",
        dtype=getattr(torch, config["dtype"]),
        optimizer_config=training_config["optimizer"],
        model_config=config.get("model", {}),
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
        use_offset_noise=config["use_offset_noise"],
        rl_config=rl_config,
        reward_model=reward_model,
        accumulate_grad_batches=training_config["accumulate_grad_batches"],
        gradient_clip_val=training_config.get("gradient_clip_val", 0.5),
    )

    # Callbacks for logging and saving checkpoints
    training_callbacks = (
        [TrainingCallback(run_name, training_config=training_config)]
        if is_main_process
        else [TimingCallback(print_every_n_steps=10)]
    )

    # Initialize trainer
    # accelerator="gpu", devices=1 pins Lightning to the single GPU OminiModel/torch.cuda
    # already picked (see torch.cuda.set_device(rank) above) -- left unset, Lightning's
    # "auto" devices/strategy sees every visible GPU and spawns its own DDP subprocess (a full
    # re-execution of this script's main(), independent of and in addition to whatever process
    # count `accelerate launch` itself was given), which is how the EditScore reward model's
    # dedicated GPU ends up reclaimed by a second Flux replica.
    # RL runs use manual optimization (see model.py's rl_step docstring) so that
    # compute_full_grpo_loss can backward() each recomputed rollout step immediately instead of
    # accumulating every step's graph before one backward -- Lightning requires accumulation and
    # clipping to then be done by hand too, and hard-errors at trainer.fit() if the Trainer is
    # still configured to do them itself (see configuration_validator's
    # __verify_manual_optimization_support). The real values still apply -- just via
    # OminiModel.rl_step reading accumulate_grad_batches/gradient_clip_val off the module,
    # passed into OminiModel(...) above -- instead of via the Trainer.
    trainer = L.Trainer(
        accelerator="gpu",
        devices=[1,2,3,4],
        accumulate_grad_batches=1 if trainable_model.run_rl else training_config["accumulate_grad_batches"],
        callbacks=training_callbacks,
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=False,
        max_steps=training_config.get("max_steps", -1),
        max_epochs=training_config.get("max_epochs", -1),
        gradient_clip_val=None if trainable_model.run_rl else training_config.get("gradient_clip_val", 0.5),
    )

    setattr(trainer, "training_config", training_config)

    # Save config
    save_path = training_config.get("save_path", "./output")
    if is_main_process:
        os.makedirs(f"{save_path}/{run_name}")
        with open(f"{save_path}/{run_name}/config.yaml", "w") as f:
            yaml.dump(config, f)

    # Start training
    trainer.fit(trainable_model, train_loader)


if __name__ == "__main__":
    main()
