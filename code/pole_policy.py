"""Verify the Go2 policy input contract."""
from math import isclose

OBSERVATIONS = (
    ("base_lin_vel", 3), ("base_ang_vel", 3), ("projected_gravity", 3),
    ("velocity_commands", 3), ("joint_pos", 12), ("joint_vel", 12), ("actions", 12),
)
JOINTS = tuple(f"{leg}_{axis}_joint" for axis in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR"))
DEFAULT_JOINT_POS = (0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5)


def verify_policy_contract(env, policy):
    """Fail on order, offset, gain or tensor-shape drift before an evaluation."""
    import torch

    manager = env.observation_manager
    actual_terms = tuple(manager.active_terms["policy"])
    actual_dims = tuple(manager.group_obs_term_dim["policy"])
    if tuple(zip(actual_terms, actual_dims)) != tuple((name, (count,)) for name, count in OBSERVATIONS):
        raise ValueError(f"Wrong Go2 observation layout: {actual_terms} {actual_dims}.")
    if env.action_manager.active_terms != ["joint_pos"]:
        raise ValueError(f"Wrong Go2 action terms: {env.action_manager.active_terms}.")
    robot = env.scene["robot"]
    joint_action = env.action_manager.get_term("joint_pos")
    if tuple(robot.joint_names) != JOINTS or tuple(joint_action._joint_names) != JOINTS:
        raise ValueError(f"Wrong Go2 joint order: {robot.joint_names}.")
    offsets = robot.data.default_joint_pos[0]
    if (joint_action.cfg.scale != 0.25 or not joint_action.cfg.use_default_offset
            or not torch.allclose(offsets, offsets.new_tensor(DEFAULT_JOINT_POS))):
        raise ValueError("Go2 action scale or default joint offsets do not match NVIDIA descriptors.")
    motor = env.cfg.scene.robot.actuators["base_legs"]
    if (motor.stiffness, motor.damping, motor.effort_limit, motor.velocity_limit) != (25.0, 0.5, 23.5, 30.0):
        raise ValueError("Go2 actuator gains or limits do not match the training environment.")
    if not isclose(env.cfg.sim.dt, 0.005) or env.cfg.decimation != 4:
        raise ValueError("Go2 policy needs a 5 ms physics tick and four-tick action decimation.")
    with torch.inference_mode():
        output = policy(torch.zeros((1, 48), device=env.device))
    if output.shape != (1, 12) or not torch.isfinite(output).all().item():
        raise ValueError("Go2 policy did not return 12 finite joint position actions.")
