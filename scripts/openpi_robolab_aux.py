"""Auxiliary supervision appended to the action chunk: models M2 and M3 (LAB_MASTER_PLAN 14.3).

openpi trains on the 'actions' key. A RoboLab training config for M2 or M3 maps one more per-frame field of the
LeRobot dataset (written by scripts/convert_p4_to_lerobot.py) and AppendToActions concatenates it to the actions,
so the model predicts both for each of the 10 steps of a chunk:

  M2  expected_contact  the two pads' expected contact points in the gripper frame of each frame (6 numbers, m)
  M3  part_center       the centre of the requested part in the gripper frame (3 numbers, m)

The transform runs in openpi's repack stage, which only sees dataset samples (training and norm statistics), never
inference. At inference the model's output is unnormalized and LiberoOutputs keeps the first 7 dimensions, the
robot actions, so the bridge and the evaluation are unchanged. M1 uses no extra field.

This module only needs numpy: openpi's data loader starts its workers with 'spawn', so the transform is pickled
and must be importable by name in a worker; the simulation backend's tests import it too.
"""
import dataclasses

import numpy as np

AUX_FIELDS = {'expected_contact': 6, 'part_center': 3}   # LeRobot field -> numbers per frame
ROBOT_ACTION_DIM = 7                                     # what LiberoOutputs returns at inference


@dataclasses.dataclass(frozen=True)
class AppendToActions:
    """Concatenate per-frame fields (each a chunk like the actions) after the actions, in the given order."""
    keys: tuple

    def __call__(self, data):
        data = dict(data)
        actions = np.asarray(data.pop('actions'))
        parts = [actions]
        for key in self.keys:
            values = np.asarray(data.pop(key), dtype=actions.dtype)
            if values.shape != actions.shape[:-1]+(AUX_FIELDS[key],):
                raise ValueError(f'{key} has shape {values.shape}; the actions are {actions.shape}')
            parts.append(values)
        data['actions'] = np.concatenate(parts, axis=-1)
        return data
