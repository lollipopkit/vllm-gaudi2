# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight HF config adapter for Qwen4 MoE (``qwen4_moe``) on vLLM 0.34.x."""

from transformers import Qwen4ExpConfig


class Qwen4MoeConfig(Qwen4ExpConfig):
    """Map ``qwen4_moe`` checkpoints onto ``transformers.Qwen4ExpConfig``."""

    model_type = "qwen4_moe"

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        if isinstance(text_config, dict) and text_config.get("model_type") == "qwen4_moe_text":
            text_config = {**text_config, "model_type": "qwen4_exp_text"}
        if isinstance(vision_config, dict) and vision_config.get("model_type") == "qwen4_moe_vision":
            vision_config = {**vision_config, "model_type": "qwen4_exp_vision"}
        super().__init__(text_config=text_config, vision_config=vision_config, **kwargs)
