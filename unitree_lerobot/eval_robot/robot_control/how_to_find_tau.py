import numpy as np
from unitree_lerobot.eval_robot.robot_control.robot_arm_ik import G1_29_ArmIK

# Create IK / dynamics object
ik = G1_29_ArmIK()

# Generate random joint target (14 DOF)
# range is example, you may use real joint limits
q_random = np.random.uniform(low=-1.0, high=1.0, size=14)

print("Random joint target:")
print(q_random)

# Compute torque
tau = ik.solve_tau(q_random)

print("\nFeed-forward torque:")
print(tau)
