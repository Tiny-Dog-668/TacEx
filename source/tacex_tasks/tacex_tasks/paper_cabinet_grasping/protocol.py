"""Simulator-independent cabinet extraction contract; SI units, local +X into cabinet."""
from dataclasses import dataclass, asdict
import itertools
import torch
from ..paper_grasping.protocol import CRITIC_DIMS, TACTILE_KEYS, TrialLanes, summarize

LEGACY_TASK_ID = 'TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v0'
TASK_ID = 'TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v1'
VERSION = 2
REWARD_PROTOCOLS = {1: 'cabinet_extract_three_terms_v0',
                    VERSION: 'cabinet_extract_ungated_outward_v1'}
SHELF_Z = .72
FRONT_X = .50
SIZE = (.05, .05, .06)
BOUNDS = (.56, .62, -.04, .06)
INITIAL_Q = (0., -.921443704, 0., -2.414123214, 0., 3.063475836, .785398163)
INITIAL_TCP = (.40, 0., .79)
OBS_DIMS = {'third_resnet': 256, **{k: 256 for k in TACTILE_KEYS}, 'proprio_obs': 18, **CRITIC_DIMS}

@dataclass(frozen=True)
class TaskSpec:
    object_name: str = 'Cuboid'
    modality: str = 'VTP'
    vision: str = 'Full'
    policy_variant: str = 'vtp_concat'
    reward_version: int = VERSION
    def to_dict(self):
        return asdict(self)
ALL_TASKS = {LEGACY_TASK_ID: TaskSpec(reward_version=1), TASK_ID: TaskSpec()}

def grid():
    return [(i*21+j, round(.56+i*.005, 8), round(-.04+j*.005, 8)) for i in range(13) for j in range(21)]

def schedule(rounds=1, seed=42):
    if rounds < 1:
        raise ValueError('rounds must be positive')
    return [dict(trial_index=r*273+i, round_index=r, grid_index=i, x=x, y=y, reset_seed=seed+r*273+i)
            for r in range(rounds) for i,x,y in grid()]

def corners(position, quaternion):
    """[N,3], wxyz [N,4] -> local-environment corners [N,8,3]."""
    signs = position.new_tensor(list(itertools.product((-1,1), repeat=3)))
    offsets = signs * position.new_tensor(SIZE) / 2
    v = offsets[None].expand(position.shape[0], -1, -1)
    q = quaternion[:, None, 1:].expand_as(v)
    uv = torch.cross(q, v, dim=-1)
    rotated = v + 2 * (quaternion[:, None, :1] * uv + torch.cross(q, uv, dim=-1))
    return position[:, None] + rotated

def extraction(position, quaternion, velocity, forces, reset_x):
    """Physical target forces [N,2] never enter the actor. Returns progress and success eligibility."""
    points = corners(position, quaternion)
    grasped = (forces >= 1.).all(-1)
    progress = ((reset_x-position[:,0])/(reset_x-.425)).clamp(0,1)
    eligible = ((points[:,:,0].max(-1).values < .45) &
                (points[:,:,2].min(-1).values > SHELF_Z+.01) & grasped &
                (velocity.norm(dim=-1) < .1))
    return progress, grasped, eligible, points[:,:,2].min(-1).values

class Hold:
    def __init__(self, n, device):
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.success = torch.zeros(n, dtype=torch.bool, device=device)
    def advance(self, eligible):
        self.count = torch.where(eligible, self.count+1, 0)
        new = (self.count >= 15) & ~self.success
        self.success |= new
        return new
    def reset(self, ids):
        self.count[ids] = 0
        self.success[ids] = False
