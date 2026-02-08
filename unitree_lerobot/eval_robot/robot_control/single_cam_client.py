import cv2
import zmq
import numpy as np
import time
import struct
from collections import deque
from multiprocessing import shared_memory


class ImageClient:
    def __init__(
        self,
        tv_img_shape=None,
        tv_img_shm_name=None,
        wrist_img_shape=None,
        wrist_img_shm_name=None,
        server_address="192.168.123.164",
        port=5555,
        Unit_Test=False,
    ):
        """
        Modular Image Client for receiving images from server.
        
        Args:
            tv_img_shape: Head camera resolution shape (H, W, C)
            tv_img_shm_name: Shared memory name for head camera
            wrist_img_shape: Wrist camera resolution shape (H, W, C)
            wrist_img_shm_name: Shared memory name for wrist camera
            server_address: IP address of image server
            port: Port number (must match server)
            Unit_Test: Enable performance metrics
        """
        self.running = True
        self._server_address = server_address
        self._port = port
        self.tv_img_shape = tv_img_shape
        self.wrist_img_shape = wrist_img_shape
        
        # Latest received image
        self.latest_image = None
        self.latest_image_rgb = None
        
        # Setup shared memory if needed
        self.tv_enable_shm = False
        if self.tv_img_shape is not None and tv_img_shm_name is not None:
            self.tv_image_shm = shared_memory.SharedMemory(name=tv_img_shm_name)
            self.tv_img_array = np.ndarray(tv_img_shape, dtype=np.uint8, buffer=self.tv_image_shm.buf)
            self.tv_enable_shm = True

        self.wrist_enable_shm = False
        if self.wrist_img_shape is not None and wrist_img_shm_name is not None:
            self.wrist_image_shm = shared_memory.SharedMemory(name=wrist_img_shm_name)
            self.wrist_img_array = np.ndarray(wrist_img_shape, dtype=np.uint8, buffer=self.wrist_image_shm.buf)
            self.wrist_enable_shm = True

        # Performance evaluation
        self._enable_performance_eval = Unit_Test
        if self._enable_performance_eval:
            self._init_performance_metrics()
        
        # Initialize connection
        self._init_connection()

    def _init_connection(self):
        """Initialize ZeroMQ connection"""
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.connect(f"tcp://{self._server_address}:{self._port}")
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)  # 1 second timeout
        print(f"[Image Client] Connected to server at {self._server_address}:{self._port}")

    def _init_performance_metrics(self):
        """Initialize performance tracking metrics"""
        self._frame_count = 0
        self._last_frame_id = -1
        self._time_window = 1.0
        self._frame_times = deque()
        self._latencies = deque()
        self._lost_frames = 0
        self._total_frames = 0

    def _update_performance_metrics(self, timestamp, frame_id, receive_time):
        """Update performance metrics for received frame"""
        latency = receive_time - timestamp
        self._latencies.append(latency)

        while self._latencies and self._frame_times and self._latencies[0] < receive_time - self._time_window:
            self._latencies.popleft()

        self._frame_times.append(receive_time)
        while self._frame_times and self._frame_times[0] < receive_time - self._time_window:
            self._frame_times.popleft()

        expected_frame_id = self._last_frame_id + 1 if self._last_frame_id != -1 else frame_id
        if frame_id != expected_frame_id:
            lost = frame_id - expected_frame_id
            if lost > 0:
                self._lost_frames += lost
                print(f"[Image Client] Lost {lost} frames (expected {expected_frame_id}, got {frame_id})")
        
        self._last_frame_id = frame_id
        self._total_frames = frame_id + 1
        self._frame_count += 1

    def _print_performance_metrics(self, receive_time):
        """Print performance metrics every 30 frames"""
        if self._frame_count % 30 == 0:
            real_time_fps = len(self._frame_times) / self._time_window if self._time_window > 0 else 0
            
            if self._latencies:
                avg_latency = sum(self._latencies) / len(self._latencies)
                max_latency = max(self._latencies)
                min_latency = min(self._latencies)
                jitter = max_latency - min_latency
            else:
                avg_latency = max_latency = min_latency = jitter = 0

            lost_frame_rate = (self._lost_frames / self._total_frames) * 100 if self._total_frames > 0 else 0

            print(f"[Image Client] FPS: {real_time_fps:.2f} | "
                  f"Latency: {avg_latency*1000:.1f}ms (±{jitter*1000:.1f}ms) | "
                  f"Loss: {lost_frame_rate:.2f}%")

    def get_image_array(self):
        """
        Get the latest image as a numpy array (RGB format).
        This function is NON-BLOCKING - returns immediately with latest available image.
        
        Returns:
            np.ndarray: RGB image array (H, W, 3) or None if no image received yet
        """
        try:
            # Try to receive new image (non-blocking due to timeout)
            message = self._socket.recv(zmq.NOBLOCK)
            receive_time = time.time()
            
            # Parse message
            if self._enable_performance_eval:
                header_size = struct.calcsize("dI")
                try:
                    header = message[:header_size]
                    jpg_bytes = message[header_size:]
                    timestamp, frame_id = struct.unpack("dI", header)
                except struct.error as e:
                    print(f"[Image Client] Header parse error: {e}")
                    return self.latest_image_rgb
            else:
                jpg_bytes = message
                timestamp = frame_id = None
            
            # Decode image
            np_img = np.frombuffer(jpg_bytes, dtype=np.uint8)
            current_image = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
            
            if current_image is not None:
                # Convert BGR to RGB for policy
                img_rgb = cv2.cvtColor(current_image, cv2.COLOR_BGR2RGB)
                self.latest_image = current_image  # BGR for display
                self.latest_image_rgb = img_rgb    # RGB for policy
                
                # Update shared memory if enabled
                if self.tv_enable_shm:
                    np.copyto(self.tv_img_array, current_image[:, :self.tv_img_shape[1]])
                if self.wrist_enable_shm:
                    np.copyto(self.wrist_img_array, current_image[:, -self.wrist_img_shape[1]:])
                
                # Update metrics
                if self._enable_performance_eval and timestamp is not None:
                    self._update_performance_metrics(timestamp, frame_id, receive_time)
                    self._print_performance_metrics(receive_time)
            
        except zmq.Again:
            # No new message available (non-blocking)
            pass
        except Exception as e:
            print(f"[Image Client] Error receiving image: {e}")
        
        return self.latest_image_rgb

    def display_image(self, window_name="Image Stream", resize_factor=0.5):
        """
        Display the latest received image in a window.
        Call this repeatedly in a loop to show live stream.
        
        Args:
            window_name: Name of display window
            resize_factor: Scale factor for display (0.5 = 50% size)
            
        Returns:
            bool: False if 'q' pressed to quit, True otherwise
        """
        if self.latest_image is not None:
            height, width = self.latest_image.shape[:2]
            new_width = int(width * resize_factor)
            new_height = int(height * resize_factor)
            resized = cv2.resize(self.latest_image, (new_width, new_height))
            
            #cv2.imshow(window_name, resized)
            
            # Check for 'q' key to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return False
        
        return True

    def run_display_loop(self, window_name="Image Stream", resize_factor=0.5):
        """
        Run a continuous loop to display images.
        Press 'q' to exit.
        
        Args:
            window_name: Name of display window
            resize_factor: Scale factor for display
        """
        print(f"[Image Client] Starting display loop. Press 'q' to quit.")
        try:
            while self.running:
                self.get_image_array()  # Update latest image
                
                if not self.display_image(window_name, resize_factor):
                    break
                    
        except KeyboardInterrupt:
            print("\n[Image Client] Interrupted by user")
        finally:
            self.close()

    def close(self):
        """Clean up resources"""
        self.running = False
        if hasattr(self, '_socket'):
            self._socket.close()
        if hasattr(self, '_context'):
            self._context.term()
        cv2.destroyAllWindows()
        print("[Image Client] Closed")


# Example usage functions
def example_inference_usage():
    """Example: Using client in an inference loop (e.g., with GROOT policy)"""
    print("=== Example: Inference Loop ===")
    
    client = ImageClient(server_address="192.168.123.164", port=5555)
    
    # Simulated inference loop
    for i in range(100):
        # Get latest image for policy
        img_array = client.get_image_array()
        
        if img_array is not None:
            print(f"Step {i}: Got image shape {img_array.shape} (RGB format)")
            # TODO: Send img_array to GROOT policy
            # action = groot_policy.predict(img_array)
        else:
            print(f"Step {i}: Waiting for first image...")
        
        time.sleep(0.1)  # Simulate inference time
    
    client.close()


def example_display_only():
    """Example: Just display incoming images"""
    print("=== Example: Display Only ===")
    
    client = ImageClient(
        server_address="192.168.123.164",
        port=5555,
        Unit_Test=True  # Show performance metrics
    )
    
    # Run display loop (blocks until 'q' pressed)
    client.run_display_loop(resize_factor=0.5)


def example_combined_usage():
    """Example: Both inference and display"""
    print("=== Example: Combined Usage ===")
    
    client = ImageClient(server_address="192.168.123.164", port=5555)
    
    try:
        while True:
            # Get image for policy
            img_array = client.get_image_array()
            
            if img_array is not None:
                # Send to policy
                print(f"Image shape: {img_array.shape}")
                # action = groot_policy.predict(img_array)
                
                # Also display it
                if not client.display_image():
                    break
            
            time.sleep(0.01)  # ~100Hz loop
            
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        client.close()


if __name__ == "__main__":
    # Choose which example to run
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        mode = "display"  # default
    
    if mode == "inference":
        example_inference_usage()
    elif mode == "display":
        example_display_only()
    elif mode == "combined":
        example_combined_usage()
    else:
        print("Usage: python image_client.py [inference|display|combined]")
        print("Defaulting to display mode...")
        example_display_only()