# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests use the legacy reference profile, independent of the machine's selection."""
import os

os.environ['DUCK_MODEL_PROFILE'] = 'qwen-0.8b-q8'
for key in ('DUCK_LLM_URL', 'DUCK_LLM_MODEL', 'DUCK_QWEN_URL', 'DUCK_QWEN_MODEL', 'DUCK_MODEL_DIR'):
    os.environ.pop(key, None)
