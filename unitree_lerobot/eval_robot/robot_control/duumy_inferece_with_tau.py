"""
Unitree G1 Dummy Inference + Torque

Policy -> joint position
IK     -> feed-forward torque
"""

import numpy as np
from typing import Dict, Any
from gr00t.policy.server_client import PolicyClient
from unitree_lerobot.eval_robot.robot_control.robot_arm_ik import G1_29_ArmIK


# ==============================
# IK
# ==============================
ik = G1_29_ArmIK()


# ==============================
# Utils
# ==============================
def recursive_add_extra_dim(obs: Dict) -> Dict:
    for key, val in obs.items():
        if isinstance(val, np.ndarray):
            obs[key] = val[np.newaxis, ...]
        elif isinstance(val, dict):
            obs[key] = recursive_add_extra_dim(val)
        else:
            obs[key] = [val]
    return obs


# ==============================
# Adapter
# ==============================
class UnitreeG1Adapter:
    def __init__(self, policy_client: PolicyClient):
        self.policy = policy_client

        self.camera_keys = ["camera_0_view"]

        # ❗ left_hand removed
        self.state_keys = {
            "left_arm": 7,
            "right_arm": 7,
            "right_hand": 7,
        }

    def create_dummy_observation(self, lang_instruction: str) -> Dict[str, Any]:
        obs = {}

        obs["camera_0_view"] = np.zeros((480, 640, 3), dtype=np.uint8)
        obs["left_arm.pos"] = np.zeros(7, dtype=np.float32)
        obs["right_arm.pos"] = np.zeros(7, dtype=np.float32)
        obs["right_hand.pos"] = np.zeros(7, dtype=np.float32)

        obs["lang"] = lang_instruction
        return obs

    def obs_to_policy_inputs(self, obs: Dict[str, Any]) -> Dict:
        model_obs = {}

        model_obs["video"] = {k: obs[k] for k in self.camera_keys}

        model_obs["state"] = {}
        for key in self.state_keys.keys():
            model_obs["state"][key] = obs[f"{key}.pos"]

        model_obs["language"] = {
            "annotation.human.task_description": obs["lang"]
        }

        model_obs = recursive_add_extra_dim(model_obs)
        model_obs = recursive_add_extra_dim(model_obs)

        return model_obs

    # ⭐ safe decoder → reads only what exists
    def decode_action_chunk(self, chunk: Dict, t: int) -> Dict[str, np.ndarray]:
        action_dict = {}
        for key in chunk.keys():
            action_dict[f"{key}.pos"] = chunk[key][0][t]
        return action_dict

    def get_action(self, obs: Dict):
        model_input = self.obs_to_policy_inputs(obs)
        action_chunk, info = self.policy.get_action(model_input)

        print("\nModel returned keys:", list(action_chunk.keys()))

        any_key = next(iter(action_chunk.keys()))
        horizon = action_chunk[any_key].shape[1]

        actions_list = [
            self.decode_action_chunk(action_chunk, t)
            for t in range(horizon)
        ]

        return actions_list, info


# ==============================
# Main
# ==============================
def main():
    POLICY_HOST = "100.69.68.117"
    POLICY_PORT = 5555
    LANG = "Pick up the object and place it on the table."

    print("Connecting to GR00T...")
    policy_client = PolicyClient(host=POLICY_HOST, port=POLICY_PORT)

    if not policy_client.ping():
        print("❌ Cannot reach server")
        return

    print("✅ Connected")

    adapter = UnitreeG1Adapter(policy_client)

    obs = adapter.create_dummy_observation(LANG)

    print("\nRequesting action...")
    actions_list, info = adapter.get_action(obs)

    print(f"\n✅ Horizon = {len(actions_list)}")

    # ==============================
    # Position + Torque
    # ==============================
    for t, action in enumerate(actions_list):
        print("\n" + "=" * 60)
        print(f"Timestep {t}")
        print("=" * 60)

        # arms for IK
        left_arm = action["left_arm.pos"]
        right_arm = action["right_arm.pos"]

        q = np.concatenate([left_arm, right_arm])
        tau = ik.solve_tau(q)

        print("\nJoint Position (q) [14 DOF]:")
        print(q)

        print("\nFeed-forward Torque (tau):")
        print(tau)


if __name__ == "__main__":
    main()
