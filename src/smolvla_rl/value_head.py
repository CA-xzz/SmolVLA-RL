# Copyright 2025-2026 The RLinf Authors.
# Copyright 2026 SmolVLA-RL contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for SmolVLA-RL; upstream references are listed in NOTICE.

"""Value head matching RLinf OpenPI's value_after_vlm configuration.

Reference: RLinf commit 8e7e8601, modules/value_head.py and openpi/tasks/rl.py.
The shared feature buffer also contains robot state for the outcome planner;
the RLinf critic consumes only its pooled VLM prefix.
"""
from torch import nn


class RlinfValueHead(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        layers = []
        width = input_dim
        for hidden in (1024, 512, 256):
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                if layer is self.mlp[-1]:
                    nn.init.normal_(layer.weight, mean=0., std=.02)
                else:
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        return self.mlp(features[..., :self.input_dim])


def make_value_head(feature_dim, architecture):
    if architecture == "rlinf":
        return RlinfValueHead(feature_dim - 8)
    raise ValueError(f"Unknown critic architecture: {architecture}")
