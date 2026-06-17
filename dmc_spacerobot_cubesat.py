import os
from collections import deque
from typing import Any, NamedTuple

os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ.setdefault('MUJOCO_GL', 'glfw')

import dm_env
import numpy as np
from dm_control import mujoco
from dm_control.rl import control
from dm_control.suite import base
from dm_control import viewer
from dm_control.suite.wrappers import action_scale
from dm_env import StepType, specs


_DEFAULT_TIME_LIMIT = 64
_CONTROL_TIMESTEP = 1

current_dir = os.path.dirname(os.path.abspath(__file__))
_XML_PATH = os.path.join(
    current_dir, 'SpaceRobotEnv', 'assets', 'spacerobot', 'spacerobot_cubesat.xml')

if not os.path.exists(_XML_PATH):
    raise FileNotFoundError(f'XML file not found: {_XML_PATH}')


class SpaceRobotCubesat(base.Task):
    """Visual spacecraft approach/orbit task with a Cubesat target mesh."""

    def __init__(self, physics, random=None, task_mode='auto'):
        super().__init__(random=random)
        self._physics = physics
        self.task_mode = task_mode

        self._chasersat_body_id = physics.model.body('chasersat').id
        self._targetsat_body_id = physics.model.body('targetsat').id
        self._camera_id = physics.model.camera('camera').id
        self.chasersat_mass = physics.model.body_mass[self._chasersat_body_id]
        self.n = 0.00113

        self.approach_target_dist = 3.0
        self.orbit_switch_dist = 3.0
        self.orbit_target_radius = 5.0
        self.orbit_min_radius = 4.0
        self.orbit_max_radius = 6.0
        self.orbit_camera_fovy = np.deg2rad(90.0)
        self.orbit_view_key_angle = np.deg2rad(12.0)
        self.orbit_max_key_views = 30
        self.orbit_min_key_view_interval = 2
        self.orbit_radius_weight = 1.0
        self.orbit_visibility_weight = 1.0
        self.orbit_tangential_weight = 2.0
        self.orbit_coverage_weight = 1.5
        self.orbit_radial_penalty_weight = 1.0
        self._reset_task_mode_state()

    def initialize_episode(self, physics):
        physics.reset()
        self._reset_task_mode_state()

        physics.named.data.qpos['chasersat:joint'][:3] = [0.0, 0.0, 0.0]
        physics.named.data.qpos['chasersat:joint'][3:7] = [1.0, 0.0, 0.0, 0.0]
        physics.named.data.qvel['chasersat:joint'][:] = 0.0

        if self.task_mode == 'orbit':
            target_pos = [
                self.random.uniform(2.8, 3.2),
                self.random.uniform(-0.2, 0.2),
                self.random.uniform(-0.2, 0.2),
            ]
        else:
            target_pos = [
                self.random.uniform(3.0, 10.0),
                self.random.uniform(-2.0, 2.0),
                self.random.uniform(-2.0, 2.0),
            ]
        physics.named.data.qpos['targetsat:joint'][:3] = target_pos
        physics.named.data.qpos['targetsat:joint'][3:7] = [1.0, 0.0, 0.0, 0.0]
        physics.named.data.qvel['targetsat:joint'][:] = 0.0

    def get_observation(self, physics):
        obs = {}
        obs['chasersat_pos'] = physics.data.body(self._chasersat_body_id).xpos.copy()
        obs['chasersat_xmat'] = physics.data.body(self._chasersat_body_id).xmat.copy()
        obs['chasersat_lin_vel'] = physics.data.body(self._chasersat_body_id).cvel[3:].copy()
        obs['chasersat_ang_vel'] = physics.data.body(self._chasersat_body_id).cvel[:3].copy()
        obs['targetsat_pos'] = physics.data.body(self._targetsat_body_id).xpos.copy()
        obs['targetsat_xmat'] = physics.data.body(self._targetsat_body_id).xmat.copy()
        obs['target_rel_pos'] = obs['targetsat_pos'] - obs['chasersat_pos']
        obs['image_obs'] = physics.render(84, 84, camera_id=self._camera_id)
        obs['camera_xmat'] = physics.data.camera(self._camera_id).xmat.copy()
        return obs

    def _reset_task_mode_state(self):
        self._active_task_mode = 'orbit' if self.task_mode == 'orbit' else 'approach'
        self._orbit_key_view_dirs = []
        self._steps_since_orbit_key_view = self.orbit_min_key_view_interval
        self._last_orbit_reward_info = {
            'active_task_mode': self._active_task_mode,
            'orbit_reward': 0.0,
            'radius_reward': 0.0,
            'visibility_reward': 0.0,
            'tangential_reward': 0.0,
            'coverage_reward': 0.0,
            'radial_penalty': 0.0,
            'control_penalty': 0.0,
            'safety_penalty': 0.0,
            'num_orbit_key_views': 0,
        }

    @staticmethod
    def _safe_normalize(vector, eps=1e-8):
        norm = np.linalg.norm(vector)
        if norm < eps:
            return None
        return vector / norm

    @staticmethod
    def _scale_unit_interval(value, lower, upper):
        if upper <= lower:
            return 0.0
        return float(np.clip((value - lower) / (upper - lower), 0.0, 1.0))

    def _target_visible(self, physics, camera_pos, target_pos):
        camera_xmat = physics.data.camera(self._camera_id).xmat.copy().reshape(3, 3)
        camera_forward = -camera_xmat[:, 2]
        target_dir = self._safe_normalize(target_pos - camera_pos)
        if target_dir is None:
            return False
        return float(np.dot(camera_forward, target_dir)) > np.cos(self.orbit_camera_fovy / 2.0)

    def _maybe_switch_task_mode(self, dist_chasersat_targetsat):
        if self.task_mode == 'auto' and self._active_task_mode == 'approach':
            if dist_chasersat_targetsat < self.orbit_switch_dist:
                self._active_task_mode = 'orbit'

    def _approach_reward(self, physics, dist_chasersat_targetsat):
        chasersat_vel = physics.data.body(self._chasersat_body_id).cvel[3:].copy()
        chasersat_speed = np.linalg.norm(chasersat_vel)
        distance_reward = 5.0 * np.exp(-0.5 * dist_chasersat_targetsat)
        desired_speed = 0.5 * np.tanh(dist_chasersat_targetsat / 2.0)
        speed_penalty = -2.0 * (chasersat_speed - desired_speed) ** 2
        control_penalty = -3e-4 * np.sum(np.square(physics.data.ctrl.copy()))
        reward = distance_reward + speed_penalty + control_penalty

        if dist_chasersat_targetsat < self.orbit_switch_dist:
            reward += 25.0 if chasersat_speed > 0.1 else 50.0
        if self._check_collision(physics):
            reward -= 50.0
        return reward

    def _orbit_reward(self, physics, dist_chasersat_targetsat):
        chasersat_pos = physics.data.body(self._chasersat_body_id).xpos.copy()
        targetsat_pos = physics.data.body(self._targetsat_body_id).xpos.copy()
        chasersat_vel = physics.data.body(self._chasersat_body_id).cvel[3:].copy()
        targetsat_vel = physics.data.body(self._targetsat_body_id).cvel[3:].copy()
        camera_pos = physics.data.camera(self._camera_id).xpos.copy()
        collision = self._check_collision(physics)

        rel_pos = chasersat_pos - targetsat_pos
        rel_vel = chasersat_vel - targetsat_vel
        radial_dir = self._safe_normalize(rel_pos)
        if radial_dir is None:
            radial_dir = np.array([1.0, 0.0, 0.0])

        radial_speed = float(np.dot(rel_vel, radial_dir))
        tangential_vel = rel_vel - radial_speed * radial_dir
        tangential_speed = float(np.linalg.norm(tangential_vel))

        shell_half_width = max(
            self.orbit_target_radius - self.orbit_min_radius,
            self.orbit_max_radius - self.orbit_target_radius,
        )
        radius_error = abs(dist_chasersat_targetsat - self.orbit_target_radius)
        radius_reward = 1.0 - np.clip(radius_error / shell_half_width, 0.0, 1.0)
        tangential_reward = float(np.clip(tangential_speed / 0.5, 0.0, 1.0))
        radial_penalty = -float(np.clip(abs(radial_speed) / 0.5, 0.0, 1.0))

        visible = self._target_visible(physics, camera_pos, targetsat_pos)
        visibility_reward = 1.0 if visible else -1.0

        view_dir = self._safe_normalize(camera_pos - targetsat_pos)
        coverage_reward = 0.0
        if view_dir is not None and visible:
            if self._orbit_key_view_dirs:
                dots = [np.clip(np.dot(view_dir, key_dir), -1.0, 1.0)
                        for key_dir in self._orbit_key_view_dirs]
                min_view_angle = float(np.min(np.arccos(dots)))
                coverage_reward = self._scale_unit_interval(
                    min_view_angle, np.deg2rad(5.0), np.deg2rad(25.0))
            else:
                min_view_angle = np.inf

            self._steps_since_orbit_key_view += 1
            should_add_key_view = (
                len(self._orbit_key_view_dirs) < self.orbit_max_key_views and
                self._steps_since_orbit_key_view >= self.orbit_min_key_view_interval and
                (not self._orbit_key_view_dirs or min_view_angle >= self.orbit_view_key_angle)
            )
            if should_add_key_view:
                self._orbit_key_view_dirs.append(view_dir.copy())
                self._steps_since_orbit_key_view = 0
                coverage_reward += 0.5
        coverage_reward = float(np.clip(coverage_reward, 0.0, 1.0))

        control_penalty = -float(np.clip(
            3e-4 * np.sum(np.square(physics.data.ctrl.copy())), 0.0, 1.0))
        safety_penalty = 0.0
        if collision:
            safety_penalty -= 5.0
        if dist_chasersat_targetsat < self.orbit_min_radius:
            safety_penalty -= 2.0 * np.clip(
                (self.orbit_min_radius - dist_chasersat_targetsat) / shell_half_width,
                0.0, 1.0)
        if dist_chasersat_targetsat > self.orbit_max_radius:
            safety_penalty -= 2.0 * np.clip(
                (dist_chasersat_targetsat - self.orbit_max_radius) / shell_half_width,
                0.0, 1.0)
        safety_penalty = float(np.clip(safety_penalty, -5.0, 0.0))

        orbit_reward = (
            self.orbit_radius_weight * radius_reward +
            self.orbit_visibility_weight * visibility_reward +
            self.orbit_tangential_weight * tangential_reward +
            self.orbit_coverage_weight * coverage_reward +
            self.orbit_radial_penalty_weight * radial_penalty +
            control_penalty +
            safety_penalty
        )

        self._last_orbit_reward_info = {
            'active_task_mode': self._active_task_mode,
            'orbit_reward': float(orbit_reward),
            'radius_reward': float(radius_reward),
            'visibility_reward': float(visibility_reward),
            'tangential_reward': float(tangential_reward),
            'coverage_reward': float(coverage_reward),
            'radial_penalty': float(radial_penalty),
            'control_penalty': float(control_penalty),
            'safety_penalty': float(safety_penalty),
            'weighted_tangential_reward': float(self.orbit_tangential_weight * tangential_reward),
            'weighted_coverage_reward': float(self.orbit_coverage_weight * coverage_reward),
            'num_orbit_key_views': len(self._orbit_key_view_dirs),
        }
        return orbit_reward

    def get_reward(self, physics):
        chasersat_pos = physics.data.body(self._chasersat_body_id).xpos.copy()
        targetsat_pos = physics.data.body(self._targetsat_body_id).xpos.copy()
        dist_chasersat_targetsat = np.linalg.norm(chasersat_pos - targetsat_pos)

        if self._active_task_mode == 'approach' and self._is_approach_successful(dist_chasersat_targetsat):
            return self._approach_reward(physics, dist_chasersat_targetsat)

        self._maybe_switch_task_mode(dist_chasersat_targetsat)
        if self._active_task_mode == 'orbit':
            return self._orbit_reward(physics, dist_chasersat_targetsat)
        return self._approach_reward(physics, dist_chasersat_targetsat)

    def before_step(self, action, physics):
        action = np.clip(action, -1, 1)
        forces = action[:3] * 25.0
        torques = action[3:6] * 1.0

        rel_pos = physics.data.body(self._targetsat_body_id).xpos.copy() - physics.data.body(self._chasersat_body_id).xpos.copy()
        rel_vel = physics.data.body(self._targetsat_body_id).cvel[3:].copy() - physics.data.body(self._chasersat_body_id).cvel[3:].copy()
        x, y, z = rel_pos
        x_dot, y_dot, z_dot = rel_vel

        force_x = self.chasersat_mass * (3 * self.n ** 2 * x + 2 * self.n * y_dot)
        force_y = self.chasersat_mass * (-2 * self.n * x_dot)
        force_z = self.chasersat_mass * (-self.n ** 2 * z)

        physics.named.data.ctrl['x_force'] = forces[0] + force_x
        physics.named.data.ctrl['y_force'] = forces[1] + force_y
        physics.named.data.ctrl['z_force'] = forces[2] + force_z
        physics.named.data.ctrl['x_torque'] = torques[0]
        physics.named.data.ctrl['y_torque'] = torques[1]
        physics.named.data.ctrl['z_torque'] = torques[2]

    def get_termination(self, physics):
        if self._check_collision(physics):
            return 1.0
        chasersat_pos = physics.data.body(self._chasersat_body_id).xpos.copy()
        targetsat_pos = physics.data.body(self._targetsat_body_id).xpos.copy()
        dist_chasersat_targetsat = np.linalg.norm(chasersat_pos - targetsat_pos)
        if self._active_task_mode == 'approach' and self._is_approach_successful(dist_chasersat_targetsat):
            return 1.0
        return None

    def _is_approach_successful(self, dist_chasersat_targetsat):
        return dist_chasersat_targetsat <= self.approach_target_dist

    def _check_collision(self, physics):
        for i in range(physics.data.ncon):
            contact = physics.data.contact[i]
            geom1_body = physics.model.geom_bodyid[contact.geom1]
            geom2_body = physics.model.geom_bodyid[contact.geom2]
            if (
                geom1_body == self._targetsat_body_id and geom2_body == self._chasersat_body_id
            ) or (
                geom2_body == self._targetsat_body_id and geom1_body == self._chasersat_body_id
            ):
                return True
        return False


class SpaceRobotCubesatEnv(control.Environment):
    def __init__(self, xml_path=_XML_PATH, time_limit=_DEFAULT_TIME_LIMIT,
                 control_timestep=_CONTROL_TIMESTEP, n_sub_steps=None,
                 flat_observation=False, task_mode='auto'):
        physics = mujoco.Physics.from_xml_path(xml_path)
        task = SpaceRobotCubesat(physics, task_mode=task_mode)
        super().__init__(
            physics=physics,
            task=task,
            time_limit=time_limit,
            control_timestep=control_timestep,
            n_sub_steps=n_sub_steps,
            flat_observation=flat_observation,
        )


class ExtendedTimeStep(NamedTuple):
    step_type: Any
    reward: Any
    discount: Any
    observation: Any
    action: Any

    def first(self):
        return self.step_type == StepType.FIRST

    def mid(self):
        return self.step_type == StepType.MID

    def last(self):
        return self.step_type == StepType.LAST

    def __getitem__(self, attr):
        if isinstance(attr, str):
            return getattr(self, attr)
        return tuple.__getitem__(self, attr)


class ActionRepeatWrapper(dm_env.Environment):
    def __init__(self, env, num_repeats):
        self._env = env
        self._num_repeats = num_repeats

    def step(self, action):
        reward = 0.0
        discount = 1.0
        for _ in range(self._num_repeats):
            time_step = self._env.step(action)
            reward += (time_step.reward or 0.0) * discount
            discount *= time_step.discount
            if time_step.last():
                break
        return time_step._replace(reward=reward, discount=discount)

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._env.action_spec()

    def reset(self):
        return self._env.reset()

    def __getattr__(self, name):
        return getattr(self._env, name)


class FrameStackWrapper(dm_env.Environment):
    def __init__(self, env, num_frames, pixels_key='image_obs'):
        self._env = env
        self._num_frames = num_frames
        self._frames = deque([], maxlen=num_frames)
        self._pixels_key = pixels_key

        pixels_shape = env.observation_spec()[pixels_key].shape
        if len(pixels_shape) == 4:
            pixels_shape = pixels_shape[1:]
        self._obs_spec = specs.BoundedArray(
            shape=np.concatenate([[pixels_shape[2] * num_frames], pixels_shape[:2]], axis=0),
            dtype=np.uint8,
            minimum=0,
            maximum=255,
            name='observation',
        )

    def _extract_pixels(self, time_step):
        pixels = time_step.observation[self._pixels_key]
        if len(pixels.shape) == 4:
            pixels = pixels[0]
        return pixels.transpose(2, 0, 1).copy()

    def _transform_observation(self, time_step):
        assert len(self._frames) == self._num_frames
        obs = np.concatenate(list(self._frames), axis=0)
        return time_step._replace(observation=obs)

    def reset(self):
        time_step = self._env.reset()
        pixels = self._extract_pixels(time_step)
        for _ in range(self._num_frames):
            self._frames.append(pixels)
        return self._transform_observation(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        self._frames.append(self._extract_pixels(time_step))
        return self._transform_observation(time_step)

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)


class ActionDTypeWrapper(dm_env.Environment):
    def __init__(self, env, dtype):
        self._env = env
        wrapped_action_spec = env.action_spec()
        self._action_spec = specs.BoundedArray(
            wrapped_action_spec.shape,
            dtype,
            wrapped_action_spec.minimum,
            wrapped_action_spec.maximum,
            'action',
        )

    def step(self, action):
        return self._env.step(action.astype(self._env.action_spec().dtype))

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._action_spec

    def reset(self):
        return self._env.reset()

    def __getattr__(self, name):
        return getattr(self._env, name)


class ExtendedTimeStepWrapper(dm_env.Environment):
    def __init__(self, env):
        self._env = env

    def reset(self):
        return self._augment_time_step(self._env.reset())

    def step(self, action):
        return self._augment_time_step(self._env.step(action), action)

    def _augment_time_step(self, time_step, action=None):
        if action is None:
            action = np.zeros(self.action_spec().shape, dtype=self.action_spec().dtype)
        return ExtendedTimeStep(
            observation=time_step.observation,
            step_type=time_step.step_type,
            action=action,
            reward=time_step.reward or 0.0,
            discount=time_step.discount or 1.0,
        )

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)


def make(frame_stack, action_repeat, task_mode='auto'):
    env = SpaceRobotCubesatEnv(
        xml_path=_XML_PATH,
        time_limit=_DEFAULT_TIME_LIMIT,
        control_timestep=_CONTROL_TIMESTEP,
        n_sub_steps=None,
        flat_observation=False,
        task_mode=task_mode,
    )
    env = ActionDTypeWrapper(env, np.float32)
    env = ActionRepeatWrapper(env, action_repeat)
    env = action_scale.Wrapper(env, minimum=-1.0, maximum=1.0)
    env = FrameStackWrapper(env, frame_stack, pixels_key='image_obs')
    env = ExtendedTimeStepWrapper(env)
    return env


def random_policy(timestep):
    del timestep
    return np.random.uniform(low=-1.0, high=1.0, size=env.action_spec().shape)


if __name__ == '__main__':
    env = make(frame_stack=3, action_repeat=2)
    timestep = env.reset()
    
    viewer.launch(env, policy=random_policy)
    
    print('action_spec:', env.action_spec())
    print('observation_spec:', env.observation_spec())
    while not timestep.last():
        timestep = env.step(random_policy(timestep))
        print('reward:', timestep.reward, 'last:', timestep.last())
    env.close()
