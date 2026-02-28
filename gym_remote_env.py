import gymnasium as gym
from gymnasium import spaces
import socket
import pickle
import numpy as np
import time

class RemoteCarlaEnv(gym.Env):
    def __init__(self, stage_config, host='127.0.0.1', port=6000):
        super(RemoteCarlaEnv, self).__init__()
        self.host = host
        self.port = port
        self.stage_config = stage_config
        
        # Define observation space (must match CarlaEnv)
        self.observation_space = spaces.Box(low=0, high=255, shape=(64, 64, 1), dtype=np.uint8)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        self.sock = None
        self._connect()
        self._init_remote(stage_config)
        
    def _connect(self):
        print(f"🔗 Connecting to CARLA Bridge at {self.host}:{self.port}...")
        for i in range(10):
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.connect((self.host, self.port))
                print("✅ Connected to Bridge.")
                return
            except ConnectionRefusedError:
                print(f"⏳ Bridge not ready, retrying ({i+1}/10)...")
                time.sleep(2)
        raise ConnectionRefusedError("Could not connect to CARLA Bridge Server")

    def _send_recv(self, cmd, params=None):
        req = {'cmd': cmd, 'params': params or {}}
        # Note: Large observations might need better framing, 
        # but 64x64x1 is only ~4KB, well within typical recv limits if handled properly.
        # We'll use a simple length-prefix if we hit issues, but pickle + sendall is a start.
        data = pickle.dumps(req)
        self.sock.sendall(data)
        
        # Receive response
        chunks = []
        # Basic loop to get all data if observation is large
        while True:
            chunk = self.sock.recv(65536)
            if not chunk: break
            chunks.append(chunk)
            if len(chunk) < 65536: # Rough heuristic for last chunk
                break
        
        res = pickle.loads(b''.join(chunks))
        if res.get('status') != 'ok':
            raise RuntimeError(f"Remote Env Error: {res.get('msg', 'unknown')}")
        return res.get('result')

    def _init_remote(self, stage_config):
        self._send_recv('init', stage_config)

    def reset(self, seed=None, options=None):
        return self._send_recv('reset', {'seed': seed, 'options': options})

    def step(self, action):
        # Action must be converted to list/tuple for pickling if it's a numpy array
        if isinstance(action, np.ndarray):
            action = action.tolist()
        return self._send_recv('step', {'action': action})

    def close(self):
        try:
            self._send_recv('close')
        finally:
            self.sock.close()
