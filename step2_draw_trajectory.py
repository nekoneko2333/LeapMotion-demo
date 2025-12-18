import time
import numpy as np
import open3d as o3d
import leapc_cffi as leap
from collections import deque

lib = leap.libleapc
ffi = leap.ffi

# ---------- Leap Motion ----------
connection_ptr = ffi.new("LEAP_CONNECTION*")
lib.LeapCreateConnection(ffi.NULL, connection_ptr)
connection = connection_ptr[0]
lib.LeapOpenConnection(connection)

# ---------- Open3D ----------
points = []
lines = []
idx = 0
geometry_added = False
origin = None

line_set = o3d.geometry.LineSet()

vis = o3d.visualization.Visualizer()
vis.create_window("Leap Motion 3D Drawing", 800, 600)

axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
vis.add_geometry(axis)

# 平滑窗口
smooth_buffer = deque(maxlen=5)

DRAW_THRESHOLD = 0.03  # 捏合阈值（米）

print("Pinch thumb + index to draw")

while True:
    msg = ffi.new("LEAP_CONNECTION_MESSAGE*")

    if lib.LeapPollConnection(connection, 1000, msg) == lib.eLeapRS_Success:
        if msg.type == lib.eLeapEventType_Tracking:
            frame = msg.tracking_event

            if frame.nHands > 0:
                hand = frame.pHands[0]

                index_tip = hand.digits[1].distal.next_joint
                thumb_tip = hand.digits[0].distal.next_joint

                p_index = np.array([index_tip.x, index_tip.y, index_tip.z]) / 1000.0
                p_thumb = np.array([thumb_tip.x, thumb_tip.y, thumb_tip.z]) / 1000.0

                pinch_dist = np.linalg.norm(p_index - p_thumb)

                if pinch_dist < DRAW_THRESHOLD:
                    if origin is None:
                        origin = p_index

                    p = (p_index - origin) * 2.0

                    smooth_buffer.append(p)
                    p_smooth = np.mean(smooth_buffer, axis=0)

                    points.append(p_smooth)

                    if len(points) > 1:
                        lines.append([idx - 1, idx])

                    idx += 1

                    line_set.points = o3d.utility.Vector3dVector(points)
                    line_set.lines = o3d.utility.Vector2iVector(lines)

                    if not geometry_added and len(points) > 1:
                        vis.add_geometry(line_set)
                        vis.reset_view_point(True)
                        geometry_added = True
                    elif geometry_added:
                        vis.update_geometry(line_set)

    vis.poll_events()
    vis.update_renderer()
    time.sleep(0.01)
