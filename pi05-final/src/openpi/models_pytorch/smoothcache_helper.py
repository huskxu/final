# Copyright 2022 Roblox Corporation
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

"""Core SmoothCache Helper Implementation."""

from typing import Any, Dict, List, Optional, Type, Union

import torch
import torch.nn as nn


class SmoothCacheHelper:
    def __init__(
        self,
        model: nn.Module,
        block_classes: Union[Type[nn.Module], List[Type[nn.Module]]],
        components_to_wrap: List[str],
        schedule: Dict[str, List[int]],
        *,
        verbose: bool = False,
    ):
        """
        Generalized SmoothCacheHelper to wrap specified components in specified block classes.

        Args:
            model (nn.Module): The model to wrap.
            block_classes (Type[nn.Module] or List[Type[nn.Module]]): The block class(es) to search for.
            components_to_wrap (List[str]): The names of the components within the blocks to wrap.
            schedule (Dict[str, List[int]]): Component schedule lists per timestep.
        """
        self.model = model
        self.block_classes = block_classes if isinstance(block_classes, list) else [block_classes]
        self.components_to_wrap = components_to_wrap
        self.schedule = schedule
        self.verbose = verbose

        self.original_forwards: Dict[str, Any] = {}
        self.cache: Dict[str, Any] = {}
        self.current_steps: Dict[str, int] = {}
        self.start_steps: Dict[str, Optional[int]] = {}
        self.stats: Dict[str, Dict[str, int]] = {}
        self.wrapped_names: List[str] = []

    def enable(self):
        self.reset_state()
        self.wrap_components()
        if self.verbose:
            print(
                f"[SmoothCache] wrapped {len(self.wrapped_names)} components: "
                f"{self.wrapped_names[:5]}{'...' if len(self.wrapped_names) > 5 else ''}"
            )

    def disable(self):
        self.unwrap_components()
        self.reset_state()

    def reset_state(self):
        self.current_steps = {}
        self.start_steps = {}
        self.cache.clear()
        self.stats.clear()
        self.wrapped_names = []

    def is_skip_step(self, full_name: str) -> bool:
        names = full_name.split(".")
        component_name = names[-1]
        block_index = names[-2]
        schedule_key_with_index = f"{component_name}-{block_index}"
        schedule_key_without_index = component_name

        if schedule_key_with_index in self.schedule:
            schedule_key = schedule_key_with_index
        elif schedule_key_without_index in self.schedule:
            schedule_key = schedule_key_without_index
        else:
            return False

        current_step = self.current_steps.get(full_name, 0) - 1
        schedule_list = self.schedule[schedule_key]
        if current_step < 0 or current_step >= len(schedule_list):
            return False
        return schedule_list[current_step] == 0

    def wrap_components(self):
        for block_name, block in self.model.named_modules():
            if any(isinstance(block, cls) for cls in self.block_classes):
                self.wrap_block_components(block, block_name)

    def wrap_block_components(self, block: nn.Module, block_name: str):
        for comp_name in self.components_to_wrap:
            if hasattr(block, comp_name):
                component = getattr(block, comp_name)
                full_name = f"{block_name}.{comp_name}"
                self.original_forwards[full_name] = component.forward
                wrapped_forward = self.create_wrapped_forward(full_name, component.forward)
                component.forward = wrapped_forward
                self.wrapped_names.append(full_name)
                if full_name not in self.stats:
                    self.stats[full_name] = {"calls": 0, "skip": 0, "hit": 0, "miss": 0}

    def unwrap_components(self):
        for full_name, original_forward in self.original_forwards.items():
            module = self.get_module_by_name(self.model, full_name)
            if module is not None:
                module.forward = original_forward
        self.original_forwards.clear()

    def create_wrapped_forward(self, full_name: str, original_forward):
        def wrapped_forward(*args, **kwargs):
            if full_name not in self.current_steps:
                self.current_steps[full_name] = 0
                self.start_steps[full_name] = None
                if full_name not in self.stats:
                    self.stats[full_name] = {"calls": 0, "skip": 0, "hit": 0, "miss": 0}

            self.current_steps[full_name] += 1
            self.stats[full_name]["calls"] += 1

            if self.is_skip_step(full_name):
                self.stats[full_name]["skip"] += 1
                if full_name in self.cache:
                    self.stats[full_name]["hit"] += 1
                    return self.cache[full_name]
                self.stats[full_name]["miss"] += 1
            elif full_name in self.cache:
                # Not a skip step, but cache exists from previous step.
                self.stats[full_name]["miss"] += 1

            output = original_forward(*args, **kwargs)
            self.cache[full_name] = output
            return output

        return wrapped_forward

    def get_stats(self) -> Dict[str, Dict[str, int]]:
        return self.stats

    def get_wrapped_names(self) -> List[str]:
        return list(self.wrapped_names)

    def get_module_by_name(self, model: nn.Module, full_name: str) -> Optional[nn.Module]:
        names = full_name.split(".")
        module: nn.Module = model
        for name in names:
            if hasattr(module, name):
                module = getattr(module, name)
            else:
                return None
        return module
