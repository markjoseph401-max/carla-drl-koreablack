import sys
import os
import socket
import pickle
import numpy as np
import traceback

# Add CARLA egg path
egg_file = '/workspace/carla_0.9.13/PythonAPI/carla/dist/carla-0.9.13-py3.7-linux-x86_64.egg'
if os.path.exists(egg_file):
    sys.path.append(egg_file)

from carla_env import CarlaEnv

class CarlaBridgeServer:
    def __init__(self, host='127.0.0.1', port=6000):
        self.host = host
        self.port = port
        self.env = None
        
    def start(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((self.host, self.port))
            s.listen()
            print(f"🌉 CARLA Bridge Server listening on {self.host}:{self.port}")
            
            while True:
                conn, addr = s.accept()
                with conn:
                    print(f"🤝 Connected by {addr}")
                    try:
                        while True:
                            data = conn.recv(4096)
                            if not data:
                                break
                            
                            req = pickle.loads(data)
                            cmd = req.get('cmd')
                            params = req.get('params', {})
                            
                            if cmd == 'init':
                                # Stage config passed from client
                                print(f"🚀 Initializing Environment for Stage: {params.get('stage_name')}")
                                self.env = CarlaEnv(params)
                                conn.sendall(pickle.dumps({'status': 'ok'}))
                                
                            elif cmd == 'reset':
                                obs, info = self.env.reset(
                                    seed=params.get('seed'), 
                                    options=params.get('options')
                                )
                                conn.sendall(pickle.dumps({'status': 'ok', 'result': (obs, info)}))
                                
                            elif cmd == 'step':
                                action = params.get('action')
                                result = self.env.step(action)
                                # result is (obs, reward, terminated, truncated, info)
                                conn.sendall(pickle.dumps({'status': 'ok', 'result': result}))
                                
                            elif cmd == 'close':
                                if self.env:
                                    self.env.close()
                                conn.sendall(pickle.dumps({'status': 'ok'}))
                                break
                                
                            else:
                                conn.sendall(pickle.dumps({'status': 'error', 'msg': 'unknown command'}))
                                
                    except Exception as e:
                        print(f"❌ Server Bridge Error: {e}")
                        traceback.print_exc()
                        break

if __name__ == "__main__":
    server = CarlaBridgeServer()
    server.start()
