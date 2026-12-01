import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
PATCH = os.environ.get("WIRECRAFT_PATCH")

TASK = ROOT / (
    "source/isaaclab_tasks/isaaclab_tasks/direct/"
    "wirecraft/single_arm/common/tasks/insertion.py"
)

EVAL = ROOT / "scripts/wirecraft/eval_checkpoint.py"

STEP = ROOT / "source/isaaclab/isaaclab/envs/direct_rl_env.py"

if PATCH:
    TASK = Path(PATCH) / "insertion.py"
    EVAL = Path(PATCH) / "eval_checkpoint.py"


# Identity rotations for controlled synthetic states.
MATH = {
    "torch": torch,
    "quat_apply": lambda q, v: v,
    "quat_inv": lambda q: q,
    "quat_mul": lambda a, b: a
}


def compile_nodes(nodes):
    return compile(
        ast.Module(body=nodes, type_ignores=[]),
        "wirecraft_test",
        "exec"
    )


def extract_function(path, name, namespace):
    node = next(
        n for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    )

    ns = dict(namespace)
    exec(compile_nodes([node]), ns)
    return ns[name]


step_function = extract_function(
    STEP, "step",
    {"torch": torch, "VecEnvStepReturn": object}
)

grasp_function = extract_function(
    TASK, "_grasp_terms", MATH
)

eval_block = next(
    n for n in ast.walk(ast.parse(EVAL.read_text()))
    if isinstance(n, ast.If)
    and isinstance(n.test, ast.Name)
    and n.test.id == "insertion"
    and any(
        isinstance(s, ast.AugAssign)
        and isinstance(s.target, ast.Name)
        and s.target.id == "grasped_ever"
        for s in n.body
    )
)

eval_code = compile_nodes([eval_block])

reward_node = next(
    n for n in ast.walk(ast.parse(TASK.read_text()))
    if isinstance(n, ast.FunctionDef)
    and n.name == "rewards"
)

snapshot_nodes = [
    n for n in reward_node.body
    if isinstance(n, ast.If)
    and "capture_insertion_grasp_metrics"
    in ast.unparse(n.test)
]

snapshot_code = compile_nodes(snapshot_nodes)


def run_episode(scenarios):

    q = torch.tensor([[1., 0., 0., 0.]] * 2)

    env = NS(
        device="cpu",
        cfg=NS(
            action_noise_model=False,
            decimation=1,
            sim=NS(render_interval=1),
            events=False,
            observation_noise_model=False
        ),
        _sim_step_counter=0,
        common_step_counter=0,
        physics_dt=1/60,
        episode_length_buf=torch.zeros(2),
        reset_terminated=torch.zeros(2, dtype=torch.bool),
        reset_time_outs=torch.zeros(2, dtype=torch.bool),
        extras={},
        capture_insertion_grasp_metrics=True,
        connector=NS(grasp_x=0.0),
        port_local_pos=torch.zeros(2, 3),
        wire_state=NS(
            insertion_end_quat=q.clone(),
            insertion_end_pos=torch.zeros(2, 3)
        )
    )

    env.arm = NS(
        ee_quat=q.clone(),
        robot=NS(data=NS(root_quat_w=q.clone()))
    )

    env.sim = NS(
        has_gui=lambda: False,
        has_rtx_sensors=lambda: False,
        step=lambda **kw: None,
        forward=lambda: None
    )

    env.scene = NS(
        write_data_to_sim=lambda: None,
        update=lambda **kw: None
    )

    env._pre_physics_step = lambda action: None
    env._apply_action = lambda: None

    env._get_observations = lambda: {
        "policy": torch.zeros(2, 3)
    }

    task = NS(
        env=env,
        cfg=NS(
            grasp_anchor_offset_x=None,
            gripper_reward_travel=1.0
        ),
        x_axis=torch.tensor([[1., 0., 0.]] * 2),
        tilt_b=q.clone(),
        rest_w=q.clone(),
        seated=torch.zeros(2, dtype=torch.bool)
    )

    task._grasp_terms = lambda: grasp_function(task)
    env.task = task

    def get_rewards():
        _, _, _, grasped = task._grasp_terms()

        exec(snapshot_code, {
            **MATH,
            "env": env,
            "grasped": grasped,
            "port_quat": env.wire_state.insertion_end_quat,
            "arm": env.arm,
            "state": env.wire_state
        })

        return torch.zeros(2)

    env._get_rewards = get_rewards

    tracker = {
        **MATH,
        "base": env,
        "insertion": True,
        "alive": torch.ones(2, dtype=torch.bool),
        "seated_steps": torch.zeros(2),
        "grasped_ever": torch.zeros(2, dtype=torch.bool),
        "grasp_points": []
    }

    for distances, closures, done, reset_d, reset_c in scenarios:

        env.ee_local_pos = torch.tensor(
            [[d, 0., 0.] for d in distances]
        )

        env.arm.ee_pos = env.ee_local_pos
        env.arm.closure = torch.tensor(closures)

        done_mask = torch.tensor(done, dtype=torch.bool)

        env._get_dones = lambda: (
            torch.zeros(2, dtype=torch.bool),
            done_mask
        )

        def reset_idx(ids):
            env.ee_local_pos[ids, 0] = reset_d
            env.arm.closure[ids] = reset_c

        env._reset_idx = reset_idx

        result = step_function(env, torch.zeros(2, 3))

        tracker["extras"] = result[4]

        exec(eval_code, tracker)

        tracker["alive"] &= ~(result[2] | result[3])

    points = tracker["grasp_points"]

    if points:
        points = torch.cat(points)
        median = float(points.median(0).values[0] * 1000)
        count = len(points)
    else:
        median = None
        count = 0

    return (
        tracker["grasped_ever"].float().mean().item(),
        count,
        median
    )


@pytest.mark.parametrize(
    "scenarios, expected",
    [
        (
            [([.002, .012], [.6, .6], [True, False], .08, 0.)],
            (1.0, 2, 2.0)
        ),
        (
            [([.08, .012], [0., .6], [True, False], .002, .6)],
            (.5, 1, 12.0)
        ),
        (
            [([.002, .012], [.6, .6], [False, False], .08, 0.)],
            (1.0, 2, 2.0)
        ),
        (
            [([.08, .08], [0., 0.], [True, True], .08, 0.)],
            (0., 0, None)
        ),
        (
            [
                ([.08, .014], [0., .6], [False, False], .08, 0.),
                ([.002, .08], [.6, 0.], [True, False], .08, 0.),
                ([.001, .018], [.6, .6], [False, False], .08, 0.),
                ([.003, .006], [.6, .6], [False, True], .08, 0.)
            ],
            (1.0, 4, 6.0)
        )
    ],
    ids=[
        "grasp_lost_at_reset",
        "false_grasp_at_reset",
        "no_reset",
        "no_grasp",
        "parallel_multistep"
    ]
)
def test_grasp_metrics(scenarios, expected):
    actual = run_episode(scenarios)

    assert actual[:2] == expected[:2]

    if expected[2] is None:
        assert actual[2] is None
    else:
        assert actual[2] == pytest.approx(expected[2], abs=1e-5)

