#!/usr/bin/env python3
"""
Unitree G1 Dex3 GR00T N1.6 Policy Inference Script - Right Hand Only
Simplified version with only right hand control (no left hand)
CORRECTED: Proper observation format with uint8 images
"""

import time
import numpy as np
from dataclasses import dataclass
import draccus
import threading
from collections import deque
from typing import Dict, Any
import numpy as np
from unitree_lerobot.eval_robot.robot_control.robot_arm_ik import G1_29_ArmIK

# Robot controllers
from single_cam_client import ImageClient
from single_hand import SimpleRightHandController
from robot_arm import G1_29_ArmController

# GR00T policy client
from gr00t.policy.server_client import PolicyClient

np.set_printoptions(suppress=True, precision=10)


@dataclass
class RobotConfig:
    """Configuration for G1 robot + GR00T policy"""
    # Policy server
    policy_host: str = "localhost"
    policy_port: int = 5555
    
    # Camera server
    camera_host: str = "192.168.123.164"
    camera_port: int = 5555
    
    # Task
    lang_instruction: str = "Pick up the cube and place it into the brown box"
    
    # Control
    control_rate: float =30.0  # Hz
    action_horizon: int = 15
    simulation_mode: bool = False
    
    # Image buffering
    image_buffer_size: int = 3


def recursive_add_extra_dim(data, dtype=np.float32):
    """
    Add extra dimension for GR00T format
    IMPORTANT: Keep images as uint8, only convert state to float32
    """
    if isinstance(data, dict):
        result = {}
        for key, val in data.items():
            # Special handling for video - keep as uint8
            if key == "video":
                video_dict = {}
                for vkey, vval in val.items():
                    # Keep video as uint8, just add dimension
                    if isinstance(vval, np.ndarray):
                        video_dict[vkey] = vval[np.newaxis, ...]
                    else:
                        video_dict[vkey] = [vval]
                result[key] = video_dict
            else:
                # For state and language, recurse normally
                result[key] = recursive_add_extra_dim(val, dtype)
        return result
    elif isinstance(data, np.ndarray):
        # Don't change dtype for uint8 images
        if data.dtype == np.uint8:
            return data[np.newaxis, ...]
        else:
            return data.astype(dtype)[np.newaxis, ...]
    else:
        return [data]


class ThreadedImageClient:
    """Background thread for continuous image reception"""
    
    def __init__(self, server_address: str, port: int, buffer_size: int = 3):
        self.client = ImageClient(server_address=server_address, port=port)
        self.lock = threading.Lock()
        self.image_buffer = deque(maxlen=buffer_size)
        self.frame_count = 0
        self.running = False
        self.thread = None
        
    def start(self):
        if self.running:
            print("⚠️  Image thread already running")
            return
            
        self.running = True
        self.thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.thread.start()
        print("✅ Image receiving thread started")
        
        # Wait for first image
        timeout = 5.0
        start = time.time()
        while len(self.image_buffer) == 0 and time.time() - start < timeout:
            time.sleep(0.01)
        
        if len(self.image_buffer) == 0:
            print("⚠️  No images received in 5 seconds")
        else:
            img = self.get_latest_image()
            print(f"✅ First image received (shape: {img.shape}, dtype: {img.dtype})")
    
    def _receive_loop(self):
        print("[Image Thread] Starting continuous reception...")
        while self.running:
            img = self.client.get_image_array()
            if img is not None:
                # Ensure image is uint8 RGB
                if img.dtype != np.uint8:
                    print(f"⚠️  Converting image from {img.dtype} to uint8")
                    img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                
                with self.lock:
                    self.image_buffer.append(img)
                    self.frame_count += 1
            time.sleep(0.001)  # ~1000 Hz polling
    
    def get_latest_image(self):
        """Get most recent image (uint8 RGB)"""
        with self.lock:
            if len(self.image_buffer) > 0:
                return self.image_buffer[-1]
            return None
    
    def get_fresh_image(self, max_wait: float = 2.0):
        """Wait for a new image"""
        start_count = self.frame_count
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            if self.frame_count > start_count:
                return self.get_latest_image()
            time.sleep(0.01)
        
        print("⚠️  Timeout waiting for fresh image")
        return self.get_latest_image()
    
    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)


class G1PolicyAdapter:
    """Adapter between robot and GR00T policy"""
    
    def __init__(self, policy_client):
        self.policy = policy_client
    
    def build_observation(
        self,
        arm_joints: np.ndarray,
        right_hand_joints: np.ndarray,
        camera_image: np.ndarray,
        lang_instruction: str
    ) -> Dict[str, Any]:
        """
        Build observation in GR00T N1.6 hierarchical format
        
        Parameters:
        -----------
        arm_joints: np.ndarray
            Both arms joints (14 values: 7 left + 7 right)
        right_hand_joints: np.ndarray
            Right hand joints only (7 values)
        camera_image: np.ndarray
            RGB camera image (MUST BE uint8, shape: H, W, 3)
        lang_instruction: str
            Task description
        """
        # IMPORTANT: Verify image is uint8
        if camera_image.dtype != np.uint8:
            print(f"⚠️  WARNING: Converting camera image from {camera_image.dtype} to uint8")
            if camera_image.max() <= 1.0:
                camera_image = (camera_image * 255).astype(np.uint8)
            else:
                camera_image = camera_image.astype(np.uint8)
        
        # Split arm joints
        left_arm = arm_joints[0:7].astype(np.float32)
        right_arm = arm_joints[7:14].astype(np.float32)
        
        # For left hand, use zeros since we don't have it
        left_hand = np.zeros(7, dtype=np.float32)
        
        obs = {
            "video": {
                "camera_0_view": camera_image  # MUST be uint8!
            },
            "state": {
                "left_arm": left_arm,
                "right_arm": right_arm,
                "left_hand": left_hand,  # Zero since we don't control left hand
                "right_hand": right_hand_joints.astype(np.float32),
            },
            "language": {
                "annotation.human.task_description": lang_instruction
            }
        }
        
        # Add extra dimensions for GR00T format
        # First dimension
        obs = recursive_add_extra_dim(obs)
        # Second dimension
        obs = recursive_add_extra_dim(obs)
        
        # Verify video is still uint8 after processing
        if obs["video"]["camera_0_view"].dtype != np.uint8:
            print(f"⚠️  ERROR: Video became {obs['video']['camera_0_view'].dtype} after processing!")
        
        return obs
    
    def get_action(self, obs: Dict) -> tuple:
        """Query policy for action"""
        return self.policy.get_action(obs)


class G1RobotGR00TInterface:
    """Main robot interface - Right Hand Only"""
    
    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        
        print("\n" + "="*80)
        print("Unitree G1 Robot with GR00T N1.6 - Right Hand Only")
        print("="*80 + "\n")
        
        print("[1/5] Initializing arm controller...")
        self.ark_ik = G1_29_ArmIK()

        self.arm = G1_29_ArmController(
            motion_mode=False,
            simulation_mode=cfg.simulation_mode
        )
        
        print("[2/5] Initializing right hand controller...")
        self.hand = SimpleRightHandController(
            fps=100.0,
            simulation_mode=cfg.simulation_mode
        )
        
        print(f"[3/5] Connecting to camera at {cfg.camera_host}:{cfg.camera_port}...")
        self.camera = ThreadedImageClient(
            server_address=cfg.camera_host,
            port=cfg.camera_port,
            buffer_size=cfg.image_buffer_size
        )
        self.camera.start()
        
        print(f"[4/5] Connecting to GR00T policy at {cfg.policy_host}:{cfg.policy_port}...")
        policy_client = PolicyClient(
            host=cfg.policy_host,
            port=cfg.policy_port
        )
        
        if not policy_client.ping():
            raise RuntimeError("❌ Failed to connect to policy server!")
        
        self.policy_adapter = G1PolicyAdapter(policy_client)
        
        print(f"[5/5] Initialization complete!")
        print("\n✅ All systems initialized!\n")
        print(f"Task: {cfg.lang_instruction}")
        print(f"Control rate: {cfg.control_rate} Hz\n")
        
        self.tau_zero = np.zeros(14)
    
    def get_current_robot_state(self) -> tuple:
        """Get current arm and hand states"""
        arm_joints = self.arm.get_current_dual_arm_q()  # 14 joints (both arms)
        hand_joints = self.hand.get_state()  # 7 joints (right hand only)
        return arm_joints, hand_joints
    
    def execute_actions(
        self,
        action_dict: Dict[str, np.ndarray],
        num_steps: int
    ):
        """
        Execute actions from policy
        
        Parameters:
        -----------
        action_dict: Dict containing action sequences
            - "left_arm": (1, T, 7) - left arm actions
            - "right_arm": (1, T, 7) - right arm actions
            - "left_hand": (1, T, 7) - left hand actions (ignored)
            - "right_hand": (1, T, 7) - right hand actions
        num_steps: Number of steps to execute
        """
        # Remove batch dimension
        left_arm_actions = action_dict["left_arm"][0]  # (T, 7)
        right_arm_actions = action_dict["right_arm"][0]  # (T, 7)
        right_hand_actions = action_dict["right_hand"][0]  # (T, 7)
        # Note: left_hand_actions are ignored
        
        total_steps = len(left_arm_actions)
        actual_steps = min(num_steps, total_steps)
        
        loop_interval = 1.0 / self.cfg.control_rate
        
        print(f"\n[Executing {actual_steps}/{total_steps} actions...]")
        
        for i in range(actual_steps):
            step_start = time.time()
            
            # Get actions for this step
            left_arm = left_arm_actions[i]
            right_arm = right_arm_actions[i]
            right_hand = right_hand_actions[i]
            
            # Combine arm actions (left + right)
            arm_action = np.concatenate([left_arm, right_arm], axis=0)  # (14,)
            
            # Send commands to robot
            tau = self.ark_ik.solve_tau(tau)

            self.arm.ctrl_dual_arm(arm_action, tau)
            self.hand.set_pos(right_hand)
            
            if i % 5 == 0 or i == actual_steps - 1:
                print(f"  Step {i+1}/{actual_steps}")
                print(f"    Arm: {arm_action[:3]}... (first 3)")
                print(f"    Hand: {right_hand[:3]}... (first 3)")
            
            # Maintain control rate
            elapsed = time.time() - step_start
            sleep_time = max(0, loop_interval - elapsed)
            time.sleep(sleep_time)
        
        print(f"✅ Executed {actual_steps} actions\n")
    
    def run_continuous(self):
        """Run continuous control loop"""
        print("\n" + "="*80)
        print("CONTINUOUS CONTROL - RIGHT HAND ONLY")
        print("="*80 + "\n")
        
        input("Press Enter to start (Ctrl+C to stop)...")
        
        try:
            iteration = 0
            
            while True:
                iteration += 1
                print(f"\n{'='*60}")
                print(f"ITERATION {iteration}")
                print(f"{'='*60}\n")
                
                # Step 1: Get robot state
                print("[1/4] Getting robot state...")
                arm_joints, hand_joints = self.get_current_robot_state()
                print(f"  Arm joints: {arm_joints[:4]}... (first 4)")
                print(f"  Hand joints: {hand_joints[:3]}... (first 3)")
                
                # Step 2: Get camera image
                print("[2/4] Capturing image...")
                camera_image = self.camera.get_latest_image()
                if camera_image is None:
                    print("⚠️  No camera image available, skipping...")
                    time.sleep(0.1)
                    continue
                print(f"  Image shape: {camera_image.shape}, dtype: {camera_image.dtype}")
                
                # Step 3: Build observation
                print("[3/4] Building observation...")
                obs = self.policy_adapter.build_observation(
                    arm_joints=arm_joints,
                    right_hand_joints=hand_joints,
                    camera_image=camera_image,
                    lang_instruction=self.cfg.lang_instruction
                )
                
                # Debug: Print observation structure
                print(f"  Observation structure:")
                print(f"    Video - camera_0_view: shape={obs['video']['camera_0_view'].shape}, dtype={obs['video']['camera_0_view'].dtype}")
                print(f"    State - left_arm: {obs['state']['left_arm'].shape}")
                print(f"    State - right_arm: {obs['state']['right_arm'].shape}")
                print(f"    State - left_hand: {obs['state']['left_hand'].shape}")
                print(f"    State - right_hand: {obs['state']['right_hand'].shape}")
                
                # Step 4: Query policy and execute
                print("[4/4] Querying policy...")
                action_dict, info = self.policy_adapter.get_action(obs)
                
                # Execute actions
                self.execute_actions(
                    action_dict=action_dict,
                    num_steps=self.cfg.action_horizon
                )
                
                print(f"\n✅ Iteration {iteration} complete")
                
        except KeyboardInterrupt:
            print("\n\n⚠️  Stopping...")
        finally:
            self.camera.stop()
            self.hand.stop()
            print("✅ Shutdown complete")


@draccus.wrap()
def main(cfg: RobotConfig):
    """Main entry point"""
    interface = G1RobotGR00TInterface(cfg)
    interface.run_continuous()


if __name__ == "__main__":
    main()
