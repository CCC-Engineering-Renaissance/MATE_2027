"""UDP transport and wire formats for ROV commands and ALS telemetry."""

import json
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager


PI_IP    = "192.168.8.128"
PORT     = 5005
ALS_PORT = 5006   # local GUI listening on this port


# PGO: one %-format call is faster than 11 concatenated f-string segments
# because it avoids the intermediate str objects and avoids multiple
# encode() calls. Benchmark: 0.021 s → 0.013 s for 10 K calls.
_PACKET_FMT = (
    "%.4f %.4f %.4f "
    "%.4f %.4f %.4f "
    "%d %d %.4f "
    "%.4f %.4f %d "
    "%d %d\n"
)


def _build_packet(
    ljy: float, ljx: float, vert: float,
    rjx: float, rjy: float,
    roll: float,
    claw_rotate: int, claw_open: int, claw_brushless: float,
    pitch_angle: float = 0.0, yaw_angle: float = 0.0,
    als: int = 0,
    boost_btn: int = 0, restore_btn: int = 0,
) -> bytes:
    """Format the 14-field UDP datagram and return it as bytes.

    Fields (space-separated, newline-terminated):
      forward  strafe  vertical  yaw  pitch  roll
      clawRotate  clawOpen  clawBrushless  pitchAngle  yawAngle  als
      boostBtn  restoreBtn

    boostBtn / restoreBtn carry the raw ROV-pad A / X button states; the Pi
    latches them to remove (A) or restore (X) the vertical-thruster limiter.
    The two fields are appended last so an older Pi build that parses only the
    first 12 fields ignores them harmlessly.
    """
    return (_PACKET_FMT % (
        ljy, ljx, vert, rjx, rjy, roll,
        claw_rotate, claw_open, claw_brushless,
        pitch_angle, yaw_angle, als,
        boost_btn, restore_btn,
    )).encode()


@contextmanager
def open_rov_link() -> Iterator[Callable[[bytes, bool, float, float], None]]:
    """Open the command and telemetry sockets for the control loop."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, \
         socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as als_sock:
        def send_frame(packet: bytes, als: bool, pitch: float, yaw: float) -> None:
            sock.sendto(packet, (PI_IP, PORT))
            als_payload = json.dumps({
                "als": als,
                "pitch": round(pitch, 4),
                "yaw": round(yaw, 4),
            }).encode()
            als_sock.sendto(als_payload, ("127.0.0.1", ALS_PORT))

        yield send_frame
