from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def unpack_ad_observation(
    obs: Dict[str, Any],
    step_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Apply Open-loop CAN pose, calibration, velocity and acceleration conversions.
    Linear and angular velocities use the CAN body frame; acceleration stays world-frame.
    """
    gaussian = obs["gaussian"]
    states = obs["states"]
    navigation = obs["navigation"]
    surrounding = obs["surrounding"]

    obs_img = gaussian["image"]
    obs_info = dict(states)
    rotation = Rotation.from_euler('XYZ', states['ego_rot']).as_matrix()
    # Match Open-loop collection: 1.19 m ego height and ego_z_height=0.
    ego_reference = np.eye(4, dtype=np.float32)
    ego_reference[2, 3] = -1.19 / 2
    obs_info['ego_pos'] = np.asarray(states['ego_pos']) + rotation @ ego_reference[:3, 3]
    velocity = rotation.T @ states['velocity']
    velocity[1:] = 0
    obs_info['linear_velocity'] = velocity
    obs_info['ego_velo'] = float(abs(velocity[0]))
    # PhysicsWorld uses fixed world gravity (0, 0, -9.81).
    obs_info['linear_acceleration'] = np.asarray(states['accelerate']) + [0., 0., 9.81]
    obs_info['angular_velocity'] = rotation.T @ states['angular_velocity']
    obs_info["scene_token"] = str(step_info["scene_name"])
    obs_info["relative_timestamp"] = float(step_info["relative_timestamp"]) * 1e-6
    obs_info["timestamp"] = float(step_info["relative_timestamp"]) * 1e-6
    obs_info["current_timestamp"] = float(step_info["current_timestamp"]) * 1e-6
    obs_info["cam_params"] = {
        name: dict(camera, ego2camera=camera["ego2camera"] @ ego_reference)
        for name, camera in gaussian["camera_info"].items()
    }
    turn_signal = navigation["turn_signal"]
    if turn_signal == -1:
        command = 0
    elif turn_signal == 1:
        command = 1
    else:
        command = 2
    obs_info["command"] = command
    obs_info["route_type"] = navigation["navigating_type"]
    obs_info["location"] = navigation["location"]
    obs_info["route_waypoints"] = navigation["waypoint"]
    obs_info["target_waypoint"] = navigation["target_waypoint"]
    if "carla_style_target" in navigation:
        obs_info["carla_style_target"] = navigation["carla_style_target"]
    obs_info["surroundings"] = surrounding
    return obs_img, obs_info, navigation, surrounding
