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

import json
import inspect
from pathlib import Path
from typing import Dict, List, Optional, Type, Union

import torch
import torch.nn as nn


def rel_l1_loss(prev_output, cur_output) -> float:
    output_diff = prev_output.float() - cur_output.float()
    numerator = torch.norm(output_diff, p=1)
    denominator = torch.norm(cur_output.float(), p=1)
    relative_l1 = numerator / denominator
    return relative_l1.cpu().item()


class CalibrationHelper:
    def __init__(
        self,
        model: nn.Module,
        block_classes: Union[Type[nn.Module], List[Type[nn.Module]]],
        components_to_wrap: List[str],
        calibration_lookahead: int = 3,
        calibration_threshold: float = 0.0,
        schedule_length: int = 50,
        log_file: str = "calibration_schedule.json",
    ):
        self.model = model
        self.block_classes = block_classes if isinstance(block_classes, list) else [block_classes]
        self.components_to_wrap = components_to_wrap

        if calibration_lookahead <= 0:
            raise ValueError("calibration_lookahead must be greater than 0.")
        self.calibration_lookahead = calibration_lookahead
        self.calibration_threshold = calibration_threshold
        self.schedule_length = schedule_length
        self.log_file = log_file

        self.original_forwards: Dict[str, Any] = {}
        self.current_steps: Dict[str, int] = {}
        self.previous_layer_outputs: Dict[str, List[Optional[torch.Tensor]]] = {}
        self.calibration_results: Dict[str, List[List[float]]] = {}
        self.enabled = False

    def enable(self):
        if self.enabled:
            return
        self.enabled = True
        self.reset_state()
        self.wrap_components()

    def disable(self):
        if not self.enabled:
            return
        self.enabled = False
        self.unwrap_components()
        generated_schedule = self.generate_schedule()

        log_path = Path(self.log_file)
        if log_path.parent:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as f:
            f.write("{\n")
            for i, (key, value) in enumerate(generated_schedule.items()):
                value_str = json.dumps(value, separators=(",", ":"))
                f.write(f'    "{key}": {value_str}')
                if i < len(generated_schedule) - 1:
                    f.write(",\n")
                else:
                    f.write("\n")
            f.write("}\n")

        self.reset_state()

    def reset_state(self):
        self.current_steps.clear()
        self.previous_layer_outputs.clear()
        self.calibration_results.clear()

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

    def unwrap_components(self):
        for full_name, original_forward in self.original_forwards.items():
            module = self.get_module_by_name(self.model, full_name)
            if module is not None:
                module.forward = original_forward
        self.original_forwards.clear()

    def create_wrapped_forward(self, full_name: str, original_forward):
        def wrapped_forward(*args, **kwargs):
            step = self.current_steps.get(full_name, 0) + 1
            self.current_steps[full_name] = step

            output = original_forward(*args, **kwargs)
            current_output = output
            if isinstance(current_output, (tuple, list)) and current_output:
                current_output = current_output[0]

            if full_name not in self.previous_layer_outputs:
                self.previous_layer_outputs[full_name] = [None] * self.calibration_lookahead
            if full_name not in self.calibration_results:
                self.calibration_results[full_name] = [[] for _ in range(self.calibration_lookahead)]

            for j in range(self.calibration_lookahead):
                prev_output = self.previous_layer_outputs[full_name][j]
                if prev_output is not None and current_output is not None:
                    error = rel_l1_loss(prev_output, current_output)
                    self.calibration_results[full_name][j].append(error)

            self.previous_layer_outputs[full_name].insert(0, current_output.detach().clone())
            if len(self.previous_layer_outputs[full_name]) > self.calibration_lookahead:
                self.previous_layer_outputs[full_name].pop()

            return output

        return wrapped_forward

    def generate_schedule(self):
        from collections import defaultdict
        import numpy as np

        component_to_rows: Dict[str, List[List[List[float]]]] = defaultdict(list)

        for full_name, sublists in self.calibration_results.items():
            if len(sublists) < self.calibration_lookahead:
                continue
            component_full = full_name.split(".")[-1]
            component_to_rows[component_full].append(sublists)

        final_schedules = {}
        for component_full, sublist_groups in component_to_rows.items():
            num_rows = len(sublist_groups[0]) if sublist_groups else 0
            averaged_rows = []
            for row_idx in range(num_rows):
                row_arrays = [sublist[row_idx] for sublist in sublist_groups]
                avg_row_list = self._average_arrays(row_arrays)
                averaged_rows.append(avg_row_list)
            schedule = self._scan_nrows_sublists(averaged_rows, self.calibration_threshold)
            final_schedules[component_full] = schedule
        return final_schedules

    def _average_arrays(self, array_list):
        if not array_list:
            return []
        max_len = max(len(arr) for arr in array_list)
        sum_vals = torch.zeros(max_len, dtype=torch.float64)
        count_vals = torch.zeros(max_len, dtype=torch.int64)
        for arr in array_list:
            for i, val in enumerate(arr):
                sum_vals[i] += val
                count_vals[i] += 1
        avg_arr = torch.zeros(max_len, dtype=torch.float64)
        for i in range(max_len):
            if count_vals[i] > 0:
                avg_arr[i] = sum_vals[i] / count_vals[i]
        return avg_arr.tolist()

    def _scan_nrows_sublists(self, row_lists, threshold):
        schedule = [None] * self.schedule_length
        i = 0
        while i < self.schedule_length:
            used = False
            for row_idx in range(len(row_lists) - 1, -1, -1):
                current_row_list = row_lists[row_idx]
                if i >= len(current_row_list):
                    continue
                if current_row_list[i] <= threshold:
                    schedule[i] = 1
                    num_skips = row_idx + 1
                    for s in range(1, num_skips + 1):
                        skip_step = i + s
                        if skip_step < self.schedule_length:
                            schedule[skip_step] = 0
                    i += num_skips + 1
                    used = True
                    break
            if not used:
                schedule[i] = 1
                i += 1
        if self.schedule_length > 0:
            schedule[0] = 1
            schedule[-1] = 1
        for x in range(self.schedule_length):
            if schedule[x] is None:
                schedule[x] = 1
        return schedule

    def get_module_by_name(self, model: nn.Module, full_name: str) -> Optional[nn.Module]:
        names = full_name.split(".")
        module: nn.Module = model
        for name in names:
            if hasattr(module, name):
                module = getattr(module, name)
            else:
                return None
        return module
