import time
import numpy as np
from multiprocessing import Array, Lock

from robot_hand_unitree import Dex3_1_Controller   # change to your real import

# create shared memory
left_in = Array("d", 7)
right_in = Array("d", 7)

lock = Lock()

# start controller
ctrl = Dex3_1_Controller(
    left_hand_array_in=left_in,
    right_hand_array_in=right_in,
    dual_hand_data_lock=lock,
)

print("Controller started")

# example loop
while True:
    # open
    left_in[:] = [0, 0, 0, 0, 0, 0, 0]
    right_in[:] = [0, 0, 0, 0, 0, 0, 0]
    time.sleep(2)

    # close
    left_in[:] = [0.6] * 7
    right_in[:] = [0.6] * 7
    time.sleep(2)
