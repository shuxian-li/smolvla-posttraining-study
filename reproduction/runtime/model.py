"""Assemble the historical SmolVLA model from explicit local snapshot paths."""

from pathlib import Path
import re

from .smolvla_bridge import verify_shared_objects


MODEL_REPO = "lerobot/smolvla_libero"
MODEL_REVISION = "31d453f7edd78c839a8bbc39744a292686daf0de"
VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
BASE_SHA256 = "700f87f85dbcdc27ef742b3309f39f376622a779757926afa9fdd038a9955ee3"
LANGUAGE = ".vlm.model.text_model.layers."
EXPERT = ".lm_expert.layers."
EXCLUDED = "model.vlm_with_expert.vlm.model.text_model.layers.15.self_attn.q_proj"
LORA_PROJECTION = re.compile(
    r"model\.vlm_with_expert\.(vlm\.model\.text_model|lm_expert)\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
)


def parameter_digest(module, frozen_only=True):
    """Hash model parameter names, shapes, dtypes, and bytes."""
    from .vla_language_auxiliary import parameter_digest as digest

    return digest(module, frozen_only)


def full_state(policy):
    """Export the complete 126-tensor adapter with independent CPU storage."""
    from peft import get_peft_model_state_dict

    state = get_peft_model_state_dict(policy)
    return {key: value.detach().cpu().clone().contiguous() for key, value in state.items()}


def restore(policy, state):
    """Require every adapter key, shape, dtype, and restored tensor to agree."""
    from peft import set_peft_model_state_dict
    import torch

    current = full_state(policy)
    if len(state) != 126 or current.keys() != state.keys():
        raise ValueError("Expected the complete 126-tensor SmolVLA adapter")
    if any(current[k].shape != value.shape or current[k].dtype != value.dtype for k, value in state.items()):
        raise ValueError("Adapter shape or dtype differs from the historical layout")
    status = set_peft_model_state_dict(policy, state)
    if status.unexpected_keys or any(not torch.equal(value, state[key]) for key, value in full_state(policy).items()):
        raise ValueError("Adapter did not reload exactly")


def _attach_lora(policy):
    """Match target order and the excluded projection in the original injector."""
    from peft import LoraConfig, inject_adapter_in_model
    import torch

    policy.requires_grad_(False)
    targets = [name for name, module in policy.named_modules() if LORA_PROJECTION.fullmatch(name)
               and isinstance(module, torch.nn.Linear)]
    if len(targets) != 64 or EXCLUDED not in targets:
        raise ValueError("Unexpected original language/expert projection layout")
    inject_adapter_in_model(LoraConfig(r=32, lora_alpha=16, lora_dropout=0.0,
                                      target_modules=targets, bias="none"), policy)
    for parameter in policy.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    parent_name, leaf = EXCLUDED.rsplit(".", 1)
    setattr(policy.get_submodule(parent_name), leaf, policy.get_submodule(EXCLUDED).get_base_layer())
    state = full_state(policy)
    if len(state) != 126 or sum(LANGUAGE in name for name in state) != 62:
        raise ValueError("The historical adapter layout differs")
    if any(torch.count_nonzero(value).item() for key, value in state.items() if "lora_B" in key):
        raise ValueError("A newly initialized adapter must have zero B matrices")
    if parameter_digest(policy) != BASE_SHA256:
        raise ValueError("Frozen base parameter hash differs from the historical checkpoint")


def processor_overrides(vlm_snapshot, device):
    """Bind the action tokenizer to the explicit revision as well as the decoder."""
    return {"device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": str(Path(vlm_snapshot).resolve(strict=True))}}


def load_model(policy_snapshot: Path, vlm_snapshot: Path, *, parent: Path | None = None,
               seed: int = 20261018, train: str = "frozen", n_action_steps: int = 1):
    """Return ((policy, pre, post, env_pre, env_post), shared auxiliary, tokenizer)."""
    import torch
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from .vla_language_auxiliary import SharedLanguageAuxiliary

    scope = {"language": LANGUAGE, "action": EXPERT, "frozen": None}
    if train not in scope:
        raise ValueError(f"Unknown training Tensor scope: {train}")
    if n_action_steps not in (1, 10):
        raise ValueError("The historical model uses action consumption length 1 or 10")
    policy_snapshot = Path(policy_snapshot).resolve(strict=True)
    vlm_snapshot = Path(vlm_snapshot).resolve(strict=True)
    if not torch.cuda.is_available():
        raise RuntimeError("The historical runtime requires CUDA")
    torch.manual_seed(seed)
    cfg = SmolVLAConfig.from_pretrained(str(policy_snapshot))
    cfg.device = "cuda"
    cfg.n_action_steps = n_action_steps
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(vlm_snapshot)
    policy = SmolVLAPolicy.from_pretrained(str(policy_snapshot), config=cfg, strict=True).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(policy_snapshot),
                                        preprocessor_overrides=processor_overrides(vlm_snapshot, "cuda"))
    env_cfg = LiberoEnv(task="libero_object", task_ids=[0], observation_height=256, observation_width=256)
    env_pre, env_post = make_env_pre_post_processors(env_cfg, cfg)
    _attach_lora(policy)
    if parent is not None:
        restore(policy, load_file(str(parent), device="cpu"))
    group = scope[train]
    for name, parameter in policy.named_parameters():
        parameter.requires_grad_(group is not None and group in name and "lora_" in name)
    expected = {"language": 62, "action": 64, "frozen": 0}[train]
    if sum(parameter.requires_grad for parameter in policy.parameters()) != expected:
        raise ValueError("Trainable adapter scope differs from the historical protocol")
    auxiliary = SharedLanguageAuxiliary(policy, vlm_snapshot).eval()
    verify_shared_objects(policy, auxiliary)
    tokenizer = AutoTokenizer.from_pretrained(str(vlm_snapshot), local_files_only=True)
    if len(tokenizer) != 49280 or not isinstance(tokenizer.eos_token_id, int):
        raise ValueError("Historical tokenizer identity differs")
    return (policy, pre, post, env_pre, env_post), auxiliary, tokenizer
