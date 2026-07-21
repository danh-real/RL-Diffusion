import lightning as L
from diffusers.pipelines import FluxPipeline, FluxKontextPipeline, FluxKontextInpaintPipeline
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
import torch
from peft import LoraConfig, get_peft_model_state_dict
from safetensors.torch import load_file
import os
import prodigyopt

from flux.transformer import tranformer_forward
from flux.condition import Condition
from flux.pipeline_tools import encode_images, encode_images_fill, encode_images_kontext, prepare_text_input
from .full_grpo import FullGRPOConfig, compute_full_grpo_loss


def _remap_saved_state_dict(saved_state_dict, model, adapter_name="default"):
    """Reverse get_peft_model_state_dict's adapter-name stripping against the real model keys.

    get_peft_model_state_dict strips an exact ".{adapter_name}" segment immediately before
    ".weight" (e.g. "x_embedder.lora_A.default.weight" -> "x_embedder.lora_A.weight"). This
    checks the real key set instead of assuming the key needs remapping, so it doesn't silently
    produce a malformed double-adapter key path the way peft's own set_peft_model_state_dict
    does when it blindly re-inserts ".{adapter_name}" into already-adapter-tagged keys.
    """
    model_keys = set(model.state_dict().keys())
    remapped = {}
    for k, v in saved_state_dict.items():
        if k in model_keys:
            remapped[k] = v
        else:
            prefix, last = k.rsplit(".", 1)
            candidate = f"{prefix}.{adapter_name}.{last}"
            if candidate not in model_keys:
                raise KeyError(f"Could not map saved key {k!r} to a model key")
            remapped[candidate] = v
    return remapped


class OminiModel(L.LightningModule):
    def __init__(
        self,
        flux_fill_id: str,
        lora_path: str = None,
        lora_config: dict = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model_config: dict = {},
        optimizer_config: dict = None,
        gradient_checkpointing: bool = False,
        use_offset_noise: bool = False,
        rl_config: dict = None,
        reward_model=None,
        accumulate_grad_batches: int = 1,
        gradient_clip_val: float = None,
    ):
        # Initialize the LightningModule
        super().__init__()
        self.model_config = model_config
        self.optimizer_config = optimizer_config

        # RL-based finetuning on top of the supervised flow-matching loss. `rl_config` is the
        # training_config["rl"] dict from the yaml; when None (or rl_coeff <= 0), training_step
        # falls back to plain supervised step(). Policy = the whole flow-matching trajectory
        # (SDE reformulation of the Euler sampler, see full_grpo.py), gradient reaches every
        # unfrozen LoRA weight.
        self.run_rl = (rl_config is not None and rl_config["rl_coeff"] > 0.0)
        self.rl_config = rl_config
        self.reward_model = reward_model
        if rl_config is not None:
            rl_fields = {k: v for k, v in rl_config.items() if k in FullGRPOConfig.__dataclass_fields__}
            self.rl_cfg = FullGRPOConfig(**rl_fields)
            if self.run_rl:
                assert reward_model is not None, "rl_coeff > 0.0 but no reward_model was provided"

        # full_grpo.compute_full_grpo_loss backward()s once per recomputed rollout step instead
        # of once for the whole rl_step (see its docstring for why) -- Lightning only allows
        # multiple backward() calls per step under manual optimization, which in turn requires
        # gradient accumulation/clipping to be done by hand instead of by the Trainer (see
        # rl_step). Only the RL path needs this; plain supervised runs keep Lightning's default
        # automatic optimization untouched.
        self.automatic_optimization = not self.run_rl
        self.accumulate_grad_batches = accumulate_grad_batches
        self.gradient_clip_val = gradient_clip_val

        # Kontext-dev's transformer takes only the vanilla 64 packed-latent channels and
        # conditions by appending the reference image as extra sequence tokens. Fill-dev's
        # transformer is channel-extended (384) to take noisy+masked-image+mask concatenated
        # on the channel axis instead — it needs FluxKontextInpaintPipeline's mask_processor,
        # which plain FluxKontextPipeline doesn't have. Peek the checkpoint's transformer
        # config (no weights downloaded) to pick the right pipeline class, since this model.py
        # is shared by both train.py (Fill) and train_moe.py (Kontext).
        transformer_config = FluxTransformer2DModel.load_config(flux_fill_id, subfolder="transformer")
        self.use_sequence_conditioning = transformer_config.get("in_channels") == 64
        pipeline_cls = FluxKontextPipeline if self.use_sequence_conditioning else FluxKontextInpaintPipeline

        # Load the Flux pipeline
        self.flux_kontext_pipe = pipeline_cls.from_pretrained(flux_fill_id).to(dtype=dtype).to(device)

        self.transformer = self.flux_kontext_pipe.transformer
        self.text_encoder = self.flux_kontext_pipe.text_encoder
        self.text_encoder_2 = self.flux_kontext_pipe.text_encoder_2
        if gradient_checkpointing:
            self.transformer.enable_gradient_checkpointing()
        self.transformer.train()
        # Freeze the Flux pipeline
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)
        self.flux_kontext_pipe.vae.requires_grad_(False).eval()
        self.use_offset_noise = use_offset_noise
        
        if use_offset_noise:
            print('[debug] use OFFSET NOISE.')
            
        self.lora_layers = self.init_lora(lora_path, lora_config)
        
        # Freeze the transformer
        self.transformer.requires_grad_(False)

        # Set the trainable parameters
        self.trainable_params = [p for name, p in self.lora_layers]

        # Unfreeze trainable parameters
        for p in self.trainable_params:
            p.requires_grad_(True)

        self.to(device).to(dtype)

    def init_lora(self, lora_path: str, lora_config: dict):
        assert lora_path or lora_config
        if lora_path:
            # A generic self.flux_kontext_pipe.load_lora_weights(lora_path) won't work here:
            # it infers a plain LoraConfig from tensor shapes/key names, which cannot recover
            # r/lora_alpha/target_modules exactly as trained. Rebuild the adapter from
            # lora_config (the same config the checkpoint was trained with) before loading its
            # raw weights.
            assert lora_config, "lora_config is required to rebuild the adapter shape for lora_path"
            self.transformer.add_adapter(LoraConfig(**lora_config))

            state_dict = load_file(os.path.join(lora_path, "pytorch_lora_weights.safetensors"))
            state_dict = {k.removeprefix("transformer."): v for k, v in state_dict.items()}
            state_dict = _remap_saved_state_dict(state_dict, self.transformer)
            missing, unexpected = self.transformer.load_state_dict(state_dict, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected keys loading LoRA checkpoint: {unexpected}")

            lora_layers = filter(
                lambda p: p[1].requires_grad, self.transformer.named_parameters()
            )
        else:
            self.transformer.add_adapter(LoraConfig(**lora_config))
            # TODO: Check if this is correct (p.requires_grad)
            lora_layers = filter(
                lambda p: p[1].requires_grad, self.transformer.named_parameters()
            )
        return list(lora_layers)

    def save_lora(self, path: str):
        type(self.flux_kontext_pipe).save_lora_weights(
            save_directory=path,
            transformer_lora_layers=get_peft_model_state_dict(self.transformer),
            safe_serialization=True,
        )
        if self.model_config['use_sep']:
            torch.save(self.text_encoder_2.shared, os.path.join(path, "t5_embedding.pth"))
            torch.save(self.text_encoder.text_model.embeddings.token_embedding, os.path.join(path, "clip_embedding.pth"))

    def configure_optimizers(self):
        opt_config = self.optimizer_config

        # Initialize the optimizer
        if opt_config["type"] == "AdamW":
            optimizer = torch.optim.AdamW(self.trainable_params, **opt_config["params"])
        elif opt_config["type"] == "Prodigy":
            optimizer = prodigyopt.Prodigy(
                self.trainable_params,
                **opt_config["params"],
            )
        elif opt_config["type"] == "SGD":
            optimizer = torch.optim.SGD(self.trainable_params, **opt_config["params"])
        else:
            raise NotImplementedError

        return optimizer

    def training_step(self, batch, batch_idx):
        step_loss = self.rl_step(batch, batch_idx) if self.run_rl else self.step(batch)
        self.log_loss = (
            step_loss.item()
            if not hasattr(self, "log_loss")
            else self.log_loss * 0.95 + step_loss.item() * 0.05
        )
        return step_loss

    def rl_step(self, batch, batch_idx):
        """Supervised flow-matching loss plus an RL policy-gradient term scored by EditScore
        (see full_grpo.compute_full_grpo_loss).

        Manual optimization: compute_full_grpo_loss backward()s each recomputed rollout step
        immediately (via the `backward_fn` callback below) rather than summing every step's
        graph before one backward() -- that's what keeps peak memory from scaling with the
        number of stochastic steps. Lightning requires manual accumulation/clipping to go along
        with that (see __init__ and the configuration_validator error otherwise), so both are
        done by hand here using the real accumulate_grad_batches/gradient_clip_val values
        (train_moe.py sets the Trainer's own copies to 1/None for RL runs so Lightning doesn't
        also try to apply them automatically).
        """
        opt = self.optimizers()
        accum = self.accumulate_grad_batches

        # supervised_loss = self.step(batch)
        # self.manual_backward((self.rl_cfg.supervised_coeff * supervised_loss) / accum)

        rl_loss_total, stats = compute_full_grpo_loss(
            self, batch, self.reward_model, self.rl_cfg,
            backward_fn=lambda t: self.manual_backward(t / accum),
        )
        self.last_grpo_stats = stats
        self.last_sde_steps = stats["sde_steps"]

        if (batch_idx + 1) % accum == 0:
            if self.gradient_clip_val:
                self.clip_gradients(opt, gradient_clip_val=self.gradient_clip_val, gradient_clip_algorithm="norm")
            # Snapshot the grad norms BEFORE zero_grad(): under manual optimization the step
            # happens inside training_step, so by the time callbacks.py's on_train_batch_end
            # loops over the parameters every .grad is already None (zero_grad defaults to
            # set_to_none=True) and it would report a flat 0 every step. Same convention as
            # that loop (mean and max of the per-parameter L2 norms) so the logged series is
            # comparable with the automatic-optimization/supervised runs.
            grad_norms = [
                p.grad.norm(2).item() for p in self.trainable_params if p.grad is not None
            ]
            self.last_grad_stats = (
                (sum(grad_norms) / len(grad_norms), max(grad_norms)) if grad_norms else (0.0, 0.0)
            )
            opt.step()
            opt.zero_grad()

        return rl_loss_total# + self.rl_cfg.supervised_coeff * supervised_loss.detach()

    def step(self, batch):
        imgs = batch["image"]
        cond_imgs = batch["condition"]
        condition_types = batch["condition_type"]
        prompts = batch["description"]
        position_delta = batch["position_delta"][0]

        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds, text_ids = prepare_text_input(
                self.flux_kontext_pipe, prompts
            )

            if self.use_sequence_conditioning:
                x_0, x_cond, img_ids = encode_images_kontext(self.flux_kontext_pipe, imgs, cond_imgs, prompt_embeds.dtype, prompt_embeds.device)
            else:
                x_0, x_cond, img_ids = encode_images_fill(self.flux_kontext_pipe, imgs, cond_imgs, prompt_embeds.dtype, prompt_embeds.device)

            # Prepare t and x_t
            t = torch.sigmoid(torch.randn((imgs.shape[0],), device=self.device))
            x_1 = torch.randn_like(x_0).to(self.device)

            if self.use_offset_noise:
                x_1 = x_1 + 0.1 * torch.randn(x_1.shape[0], 1, x_1.shape[2]).to(self.device).to(self.dtype)
                
            t_ = t.unsqueeze(1).unsqueeze(1)
            x_t = ((1 - t_) * x_0 + t_ * x_1).to(self.dtype)

            # Prepare guidance
            guidance = (
                torch.ones_like(t).to(self.device)
                if self.transformer.config.guidance_embeds
                else None
            )

        # Forward pass
        concat_dim = 1 if self.use_sequence_conditioning else 2
        transformer_out = self.transformer(
            hidden_states=torch.cat((x_t, x_cond), dim=concat_dim),
            timestep=t,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=img_ids,
            joint_attention_kwargs=None,
            return_dict=False,
        )
        pred = transformer_out[0]
        if self.use_sequence_conditioning:
            # extra condition tokens were appended after the target tokens; discard their
            # predictions the same way FluxKontextInpaintPipeline slices noise_pred
            pred = pred[:, : x_0.shape[1]]

        # Compute loss
        loss = torch.nn.functional.mse_loss(pred, (x_1 - x_0), reduction="mean")
        self.last_t = t.mean().item()

        return loss