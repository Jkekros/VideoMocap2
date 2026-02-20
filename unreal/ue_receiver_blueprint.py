"""
unreal.ue_receiver_blueprint
============================
Reference Unreal Engine Blueprint / Python script for receiving
VideoMocap data inside UE.

This file is NOT executed by the Python pipeline — it is a **template**
you copy into your UE project.  It shows how to:

1. Listen on a UDP socket for VideoMocap JSON packets.
2. Parse the skeleton data.
3. Drive a skeleton / control rig in Unreal.

Usage in UE (Python):
    Place this script in  <YourProject>/Content/Python/
    Enable the "Python Editor Script" plugin.
    Run via:  UE Editor → Tools → Execute Python Script

Alternatively, use UE's built-in LiveLink plugin:
    1. Enable "Live Link" plugin in UE.
    2. Window → Live Link → Add Source → Message Bus Source
       or add a custom UDP source pointing at port 11111.
    3. The subject "VideoMocapSubject" will appear automatically
       when the Python pipeline starts streaming.
"""

UE_PYTHON_TEMPLATE = r'''
# ---- paste this into your UE project's Python/ folder ----
import unreal
import socket
import json
import threading

HOST = "0.0.0.0"
PORT = 11111
SUBJECT = "VideoMocapSubject"

_running = True

def _listener():
    """Background thread that receives VideoMocap JSON-over-UDP frames."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((HOST, PORT))
    sock.settimeout(1.0)
    unreal.log(f"VideoMocap receiver listening on {HOST}:{PORT}")

    while _running:
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        try:
            payload = json.loads(data.decode("utf-8"))
            _apply_skeleton(payload)
        except Exception as e:
            unreal.log_warning(f"VideoMocap parse error: {e}")

    sock.close()
    unreal.log("VideoMocap receiver stopped.")


def _apply_skeleton(payload):
    """
    Apply joint transforms to an in-scene skeletal mesh.

    This is a simplified example — in production you would use the
    LiveLink Animation Blueprint node or Control Rig to map joints
    to your character's bone hierarchy.
    """
    joints = payload.get("joints", [])
    for jdata in joints:
        name = jdata["name"]
        pos = jdata["position"]      # [x, y, z] in UE cm
        # TODO: look up bone by name on your SkeletalMeshComponent
        #       and set its world/component-space transform.
        pass


# Start the listener on import
_thread = threading.Thread(target=_listener, daemon=True)
_thread.start()
'''

if __name__ == "__main__":
    print(UE_PYTHON_TEMPLATE)
