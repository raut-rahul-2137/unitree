# Simple Right Hand Controller for Dex3-1
# Just import and use - no multiprocessing Arrays needed!

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_

import numpy as np
from enum import IntEnum
import time
import threading

import logging_mp

logging_mp.basic_config(level=logging_mp.INFO)
logger_mp = logging_mp.get_logger(__name__)

Dex3_Num_Motors = 7
kTopicDex3RightCommand = "rt/dex3/right/cmd"
kTopicDex3RightState = "rt/dex3/right/state"


class Dex3_1_Right_JointIndex(IntEnum):
    kRightHandThumb0 = 0
    kRightHandThumb1 = 1
    kRightHandThumb2 = 2
    kRightHandIndex0 = 3
    kRightHandIndex1 = 4
    kRightHandMiddle0 = 5
    kRightHandMiddle1 = 6


class SimpleRightHandController:
    """
    Simple Right Hand Controller - Easy to use!
    
    Usage:
        from simple_right_hand_controller import SimpleRightHandController
        
        # Initialize
        controller = SimpleRightHandController()
        
        # Get current state
        state = controller.get_state()
        
        # Set position
        controller.set_pos([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        
        # Stop when done
        controller.stop()
    """
    
    def __init__(self, fps=100.0, simulation_mode=False, kp=0.3, kd=0.1):
        """
        Initialize the right hand controller
        
        Parameters:
        -----------
        fps: float
            Control frequency (default: 100 Hz)
        simulation_mode: bool
            Use simulation mode (default: False for real robot)
        kp: float
            Proportional gain (default: 0.2)
        kd: float
            Derivative gain (default: 0.2)
        """
        logger_mp.info("Initializing SimpleRightHandController...")
        
        self.fps = fps
        self.simulation_mode = simulation_mode
        self.kp = kp
        self.kd = kd
        self.running = False
        
        # Internal state storage
        self._current_state = np.zeros(Dex3_Num_Motors)
        self._target_pos = np.zeros(Dex3_Num_Motors)
        self._state_lock = threading.Lock()
        self._target_lock = threading.Lock()
        
        # Initialize DDS
        if self.simulation_mode:
            ChannelFactoryInitialize(1)
        else:
            ChannelFactoryInitialize(0)
        
        # Initialize publisher and subscriber
        self._publisher = ChannelPublisher(kTopicDex3RightCommand, HandCmd_)
        self._publisher.Init()
        
        self._subscriber = ChannelSubscriber(kTopicDex3RightState, HandState_)
        self._subscriber.Init()
        
        # Initialize command message
        self._init_command_message()
        
        # Start background threads
        self.running = True
        
        # Thread 1: Subscribe to state
        self._state_thread = threading.Thread(target=self._state_loop, daemon=True)
        self._state_thread.start()
        
        # Wait for first state
        timeout = 5.0
        start_time = time.time()
        while not np.any(self._current_state):
            if time.time() - start_time > timeout:
                logger_mp.error("Timeout waiting for robot state!")
                break
            time.sleep(0.01)
            logger_mp.warning("Waiting for robot connection...")
        
        if np.any(self._current_state):
            logger_mp.info("Robot connected!")
        
        # Thread 2: Control loop
        self._control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self._control_thread.start()
        
        logger_mp.info("SimpleRightHandController initialized!\n")
    
    def _init_command_message(self):
        """Initialize the command message"""
        self._cmd_msg = unitree_hg_msg_dds__HandCmd_()
        
        for id in Dex3_1_Right_JointIndex:
            # Set motor mode
            motor_mode = self._create_motor_mode(id=id, status=0x01)
            self._cmd_msg.motor_cmd[id].mode = motor_mode
            self._cmd_msg.motor_cmd[id].q = 0.0
            self._cmd_msg.motor_cmd[id].dq = 0.0
            self._cmd_msg.motor_cmd[id].tau = 0.0
            self._cmd_msg.motor_cmd[id].kp = self.kp
            self._cmd_msg.motor_cmd[id].kd = self.kd
    
    def _create_motor_mode(self, id=0, status=0x01, timeout=0):
        """Create motor mode byte"""
        motor_mode = 0
        motor_mode |= id & 0x0F
        motor_mode |= (status & 0x07) << 4
        motor_mode |= (timeout & 0x01) << 7
        return motor_mode
    
    def _state_loop(self):
        """Background thread that continuously reads robot state"""
        while self.running:
            try:
                msg = self._subscriber.Read()
                if msg is not None:
                    with self._state_lock:
                        for idx, id in enumerate(Dex3_1_Right_JointIndex):
                            self._current_state[idx] = msg.motor_state[id].q
                time.sleep(0.002)  # 500 Hz polling
            except Exception as e:
                logger_mp.error(f"Error in state loop: {e}")
                time.sleep(0.01)
    
    def _control_loop(self):
        """Background thread that sends commands to robot"""
        while self.running:
            try:
                start_time = time.time()
                
                # Get target position
                with self._target_lock:
                    target = self._target_pos.copy()
                
                # Update command message
                for idx, id in enumerate(Dex3_1_Right_JointIndex):
                    self._cmd_msg.motor_cmd[id].q = target[idx]
                
                # Publish command
                self._publisher.Write(self._cmd_msg)
                
                # Maintain control frequency
                elapsed = time.time() - start_time
                sleep_time = max(0, (1.0 / self.fps) - elapsed)
                time.sleep(sleep_time)
                
            except Exception as e:
                logger_mp.error(f"Error in control loop: {e}")
                time.sleep(0.01)
    
    def get_state(self):
        """
        Get the current state of the right hand
        
        Returns:
        --------
        np.ndarray
            Array of 7 joint positions [thumb0, thumb1, thumb2, index0, index1, middle0, middle1]
        
        Example:
        --------
        >>> state = controller.get_state()
        >>> print(state)
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        """
        with self._state_lock:
            return self._current_state.copy()
    
    def set_pos(self, positions):
        """
        Set target positions for the right hand
        
        Parameters:
        -----------
        positions: list or np.ndarray
            Target joint positions (7 values)
            Can be a list, tuple, or numpy array
        
        Example:
        --------
        >>> # Set all joints to 0.5
        >>> controller.set_pos([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        >>> 
        >>> # Or use a shorter form
        >>> controller.set_pos([0.5] * 7)
        >>> 
        >>> # Set different positions for each joint
        >>> controller.set_pos([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        """
        positions = np.array(positions)
        
        if len(positions) != Dex3_Num_Motors:
            logger_mp.error(f"positions must have {Dex3_Num_Motors} values, got {len(positions)}")
            return
        
        with self._target_lock:
            self._target_pos = positions.copy()
    
    def open_hand(self):
        """
        Fully open the hand (all joints to 0)
        
        Example:
        --------
        >>> controller.open_hand()
        """
        self.set_pos([0.0] * Dex3_Num_Motors)
    
    def close_hand(self):
        """
        Fully close the hand (all joints to 1.0)
        
        Example:
        --------
        >>> controller.close_hand()
        """
        self.set_pos([1.0] * Dex3_Num_Motors)
    
    def set_finger(self, finger, position):
        """
        Set position for a specific finger
        
        Parameters:
        -----------
        finger: str
            Finger name: 'thumb', 'index', or 'middle'
        position: float or list
            Position value(s) for the finger
            - For thumb: can be float (all 3 joints) or list of 3 values
            - For index/middle: can be float (both joints) or list of 2 values
        
        Example:
        --------
        >>> # Set thumb to 0.5 (all thumb joints)
        >>> controller.set_finger('thumb', 0.5)
        >>> 
        >>> # Set thumb joints individually
        >>> controller.set_finger('thumb', [0.3, 0.5, 0.7])
        >>> 
        >>> # Set index finger to 0.8
        >>> controller.set_finger('index', 0.8)
        """
        current_target = self.get_target()
        
        if finger.lower() == 'thumb':
            if isinstance(position, (int, float)):
                current_target[0:3] = position
            else:
                current_target[0:3] = position[:3]
        elif finger.lower() == 'index':
            if isinstance(position, (int, float)):
                current_target[3:5] = position
            else:
                current_target[3:5] = position[:2]
        elif finger.lower() == 'middle':
            if isinstance(position, (int, float)):
                current_target[5:7] = position
            else:
                current_target[5:7] = position[:2]
        else:
            logger_mp.error(f"Unknown finger: {finger}. Use 'thumb', 'index', or 'middle'")
            return
        
        self.set_pos(current_target)
    
    def get_target(self):
        """
        Get the current target positions
        
        Returns:
        --------
        np.ndarray
            Array of 7 target joint positions
        
        Example:
        --------
        >>> target = controller.get_target()
        >>> print(target)
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        """
        with self._target_lock:
            return self._target_pos.copy()
    
    def is_running(self):
        """
        Check if controller is running
        
        Returns:
        --------
        bool
            True if controller is running
        """
        return self.running
    
    def stop(self):
        """
        Stop the controller and cleanup threads
        
        Example:
        --------
        >>> controller.stop()
        """
        if not self.running:
            return
        
        logger_mp.info("Stopping controller...")
        self.running = False
        
        # Wait for threads to finish
        if self._state_thread.is_alive():
            self._state_thread.join(timeout=1.0)
        if self._control_thread.is_alive():
            self._control_thread.join(timeout=1.0)
        
        logger_mp.info("Controller stopped.")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()
    
    def __del__(self):
        """Destructor"""
        self.stop()


# Convenience function for quick usage
def create_controller(fps=100.0, simulation_mode=False):
    """
    Convenience function to create a controller
    
    Parameters:
    -----------
    fps: float
        Control frequency (default: 100 Hz)
    simulation_mode: bool
        Use simulation mode (default: False)
    
    Returns:
    --------
    SimpleRightHandController
        Initialized controller instance
    
    Example:
    --------
    >>> from simple_right_hand_controller import create_controller
    >>> controller = create_controller()
    >>> controller.set_pos([0.5] * 7)
    """
    return SimpleRightHandController(fps=fps, simulation_mode=simulation_mode)
