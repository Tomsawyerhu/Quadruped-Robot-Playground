"""Run Unitree RL Lab's Go2 velocity export in Isaac Lab 4.5.

Deployment contract and GO2HV motor curve are from Unitree RL Lab 746ccdf.
"""

from math import tau

import torch
from isaaclab.actuators import DCMotor


class Go2HVActuator(DCMotor):
    """Use Unitree's measured drive and braking torque limits."""

    def _clip_effort(self, effort):
        speed = self._joint_vel.abs()
        limit_at_low_speed = torch.where(self._joint_vel * effort > 0., 20.2, 23.4)
        limit = limit_at_low_speed * ((30. - speed) / (30. - 13.5)).clamp(0., 1.)
        return effort.clamp(-limit, limit)


def configure_unitree_go2(cfg):
    """Match the official pose, articulation and actuator configuration."""
    robot = cfg.scene.robot
    articulation = robot.spawn.articulation_props
    articulation.enabled_self_collisions = True
    articulation.solver_position_iteration_count = 8
    articulation.solver_velocity_iteration_count = 4
    robot.spawn.rigid_props.max_depenetration_velocity = 1.
    robot.actuators["base_legs"] = robot.actuators["base_legs"].replace(
        class_type=Go2HVActuator, friction=.01, armature=0.,
    )
    cfg.actions.joint_pos.clip = {".*": (-100., 100.)}


def load_unitree_policy(env, checkpoint):
    """Adapt the checked Isaac policy observation group to Unitree's 47 inputs."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(checkpoint), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = [(node.name, node.shape, node.type) for node in session.get_inputs()]
    outputs = [(node.name, node.shape, node.type) for node in session.get_outputs()]
    if inputs != [("obs", [1, 47], "tensor(float)")] or outputs != [("actions", [1, 12], "tensor(float)")]:
        raise ValueError(f"Expected Unitree's 47-input Go2 export, got {inputs} and {outputs}.")

    def policy(obs):
        # Isaac places base linear velocity first. Unitree excludes it and inserts gait phase after the command.
        command = obs[:, 9:12]
        theta = tau * torch.remainder(env.episode_length_buf * env.step_dt, .6) / .6
        phase = torch.stack((torch.sin(theta), torch.cos(theta)), dim=-1)
        phase = torch.where(torch.linalg.vector_norm(command, dim=-1, keepdim=True) < .1, 0., phase)
        unitree_obs = torch.cat((obs[:, 3:12], phase, obs[:, 12:]), dim=-1)
        actions, = session.run(["actions"], {"obs": unitree_obs.cpu().numpy()})
        return torch.as_tensor(actions, device=obs.device)

    return policy
