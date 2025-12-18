import time
import leapc_cffi as leap

lib = leap.libleapc
ffi = leap.ffi

# 1. 创建 connection 指针
connection_ptr = ffi.new("LEAP_CONNECTION*")

# 2. 创建连接（注意是两个参数）
result = lib.LeapCreateConnection(ffi.NULL, connection_ptr)
if result != lib.eLeapRS_Success:
    raise RuntimeError("LeapCreateConnection failed")

connection = connection_ptr[0]

# 3. 打开连接
lib.LeapOpenConnection(connection)

print("Waiting for Leap Motion data...")

while True:
    msg = ffi.new("LEAP_CONNECTION_MESSAGE*")

    if lib.LeapPollConnection(connection, 1000, msg) == lib.eLeapRS_Success:
        if msg.type == lib.eLeapEventType_Tracking:
            frame = msg.tracking_event

            if frame.nHands > 0:
                hand = frame.pHands[0]
                index_finger = hand.digits[1]  # 食指
                tip = index_finger.distal.next_joint

                print(f"Index finger tip: {tip.x:.1f}, {tip.y:.1f}, {tip.z:.1f}")

    time.sleep(0.01)
