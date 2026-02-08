"""
Unitree G1 Dex3 Dummy Inference Script

This script sends dummy observations to the GR00T policy server
to test the communication and inspect what actions come back.

Based on your modality config:
- 1 camera: rs_view
- 4 state groups: left_arm (7), right_arm (7), left_hand (7), right_hand (7)
- Total: 28 joints
"""

import numpy as np
from gr00t.policy.server_client import PolicyClient
from typing import Dict, Any
import numpy as np
from unitree_lerobot.eval_robot.robot_control.robot_arm_ik import G1_29_ArmIK

# Create IK / dynamics object
ik = G1_29_ArmIK()



def recursive_add_extra_dim(obs: Dict) -> Dict:
    """
    Recursively add an extra dim to arrays or scalars.
    GR00T Policy Server expects: obs: (batch=1, time=1, ...)
    Call this function twice to achieve that.
    """
    for key, val in obs.items():
        if isinstance(val, np.ndarray):
            obs[key] = val[np.newaxis, ...]
        elif isinstance(val, dict):
            obs[key] = recursive_add_extra_dim(val)
        else:
            obs[key] = [val]  # scalar → [scalar]
    return obs


class UnitreeG1Adapter:
    """
    Adapter to convert Unitree G1 observations to GR00T VLA format
    and decode actions back.
    """
    
    def __init__(self, policy_client: PolicyClient):
        self.policy = policy_client
        
        # Camera keys (matches your modality config)
        self.camera_keys = ["camera_0_view"]
        
        # State keys for 28-joint Unitree G1 Dex3 upper body
        self.state_keys = {
            "left_arm": 7,      # 7 joints
            "right_arm": 7,     # 7 joints
            "left_hand": 7,     # 7 joints
            "right_hand": 7,    # 7 joints
        }
    
    def create_dummy_observation(self, lang_instruction: str) -> Dict[str, Any]:
        """
        Create a dummy observation matching your robot's configuration.
        
        Returns raw observation dict with:
        - Camera images
        - Joint positions for all 28 joints
        - Language instruction
        """
        obs = {}
        
        # Dummy camera image (480x640 RGB) - adjust resolution if needed
        obs["camera_0_view"] = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Dummy joint positions for left arm (7 joints)
        obs["left_arm.pos"] = np.zeros(7, dtype=np.float32)
        
        # Dummy joint positions for right arm (7 joints)
        obs["right_arm.pos"] = np.zeros(7, dtype=np.float32)
        
        # Dummy joint positions for left hand (7 joints)
        obs["left_hand.pos"] = np.zeros(7, dtype=np.float32)
        
        # Dummy joint positions for right hand (7 joints)
        obs["right_hand.pos"] = np.zeros(7, dtype=np.float32)
        
        # Language instruction
        obs["lang"] = lang_instruction
        
        return obs
    
    def obs_to_policy_inputs(self, obs: Dict[str, Any]) -> Dict:
        """
        Convert raw robot observation dict into GR00T VLA input format.
        
        Input obs structure:
        {
            "rs_view": np.array (H, W, 3),
            "left_arm.pos": np.array (7,),
            "right_arm.pos": np.array (7,),
            "left_hand.pos": np.array (7,),
            "right_hand.pos": np.array (7,),
            "lang": str
        }
        
        Output structure:
        {
            "video": {"rs_view": ...},
            "state": {
                "left_arm": (7,),
                "right_arm": (7,),
                "left_hand": (7,),
                "right_hand": (7,)
            },
            "language": {"annotation.human.task_description": str}
        }
        with (B=1, T=1) dimensions added
        """
        model_obs = {}
        
        # (1) Cameras
        model_obs["video"] = {k: obs[k] for k in self.camera_keys}
        
        # (2) State - all 4 joint groups
        model_obs["state"] = {}
        for key in self.state_keys.keys():
            model_obs["state"][key] = obs[f"{key}.pos"]
        
        # (3) Language
        model_obs["language"] = {
            "annotation.human.task_description": obs["lang"]
        }
        
        # (4) Add (B=1, T=1) dimensions
        model_obs = recursive_add_extra_dim(model_obs)
        model_obs = recursive_add_extra_dim(model_obs)
        
        return model_obs
    
    def decode_action_chunk(self, chunk: Dict, t: int) -> Dict[str, np.ndarray]:
        """
        Decode model action chunk at timestep t into robot commands.
        
        chunk structure:
        {
            "left_arm": (B, T, 7),
            "right_arm": (B, T, 7),
            "left_hand": (B, T, 7),
            "right_hand": (B, T, 7)
        }
        
        Returns:
        {
            "left_arm.pos": np.array (7,),
            "right_arm.pos": np.array (7,),
            "left_hand.pos": np.array (7,),
            "right_hand.pos": np.array (7,)
        }
        """
        action_dict = {}
        
        for key in self.state_keys.keys():
            # Extract action for timestep t: (B, T, D) -> (D,)
            action_dict[f"{key}.pos"] = chunk[key][0][t]
        
        return action_dict
    
    def get_action(self, obs: Dict) -> tuple:
        """
        Send observation to policy and get action chunk.
        
        Returns:
            (actions_list, info_dict)
            - actions_list: List of action dicts for each timestep
            - info_dict: Additional information from policy
        """
        model_input = self.obs_to_policy_inputs(obs)
        action_chunk, info = self.policy.get_action(model_input)

        print("Received action chunk structure:>>>>>>>>>>>>>>>>>>>>>>>>>>>>>",action_chunk)

        right_hand_action = action_chunk.get("right_hand")
        print("this is right hand action shape:", right_hand_action)

       


        # Determine horizon from action chunk
        any_key = next(iter(action_chunk.keys()))
        horizon = action_chunk[any_key].shape[1]  # (B, T, D) → T
        
        # Decode all timesteps
        actions_list = [
            self.decode_action_chunk(action_chunk, t) 
            for t in range(horizon)
        ]
        
        return actions_list, info


def print_dict_structure(d, indent=0):
    """Helper to print nested dict structure with shapes."""
    for key, val in d.items():
        if isinstance(val, dict):
            print("  " * indent + f"{key}:")
            print_dict_structure(val, indent + 1)
        elif isinstance(val, np.ndarray):
            print("  " * indent + f"{key}: shape={val.shape}, dtype={val.dtype}")
        elif isinstance(val, list) and len(val) > 0 and isinstance(val[0], np.ndarray):
            print("  " * indent + f"{key}: list of {len(val)} arrays, first shape={val[0].shape}")
        else:
            print("  " * indent + f"{key}: {type(val).__name__}")


def main():
    """
    Main dummy inference test.
    """
    print("=" * 80)
    print("Unitree G1 Dex3 Dummy Inference Test")
    print("=" * 80)
    
    # Configuration
    POLICY_HOST = "100.69.68.117"
    POLICY_PORT = 5555
    LANG_INSTRUCTION = "Pick up the object and place it on the table."
    
    # Initialize policy client
    print(f"\n[1] Connecting to policy server at {POLICY_HOST}:{POLICY_PORT}...")
    try:
        policy_client = PolicyClient(host=POLICY_HOST, port=POLICY_PORT)
        
        # Test connection
        if policy_client.ping():
            print("✅ Successfully connected to policy server!")
        else:
            print("❌ Failed to connect to policy server!")
            return
            
    except Exception as e:
        print(f"❌ Error connecting to policy server: {e}")
        return
    
    # Initialize adapter
    adapter = UnitreeG1Adapter(policy_client)
    
    # Create dummy observation
    print(f"\n[2] Creating dummy observation...")
    obs = adapter.create_dummy_observation(LANG_INSTRUCTION)
    print("\nDummy Observation Structure:")
    print_dict_structure(obs)
    
    # Convert to model input format
    print(f"\n[3] Converting to GR00T VLA input format...")
    model_input = adapter.obs_to_policy_inputs(obs)
    print("\nModel Input Structure:")
    print_dict_structure(model_input)
    
    # Get action from policy
    print(f"\n[4] Querying policy server...")
    try:
        actions_list, info = adapter.get_action(obs)
        
        print(f"\n✅ Received {len(actions_list)} action timesteps from policy!")
        
        # Print first few actions
        print(f"\n[5] Action Details:")
        print(f"Action horizon: {len(actions_list)} timesteps")
        print(f"\nFirst 3 actions:")
        for i, action_dict in enumerate(actions_list[:3]):
            print(f"\n  Timestep {i}:")
            for key, val in action_dict.items():
                if isinstance(val, np.ndarray):
                    print(f"    {key}: {val.shape} - {val[:3]}... (showing first 3 values)")
                else:
                    print(f"    {key}: {val}")
        
        # Print info
        print(f"\n[6] Policy Info:")
        if info:
            print_dict_structure(info)
        else:
            print("  (empty)")
        
        print("\n" + "=" * 80)
        print("✅ Dummy inference test completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error during inference: {e}")
        import traceback
        print(traceback.format_exc())


if __name__ == "__main__":
    main()