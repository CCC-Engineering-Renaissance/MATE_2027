"""
thruster.py – ROV laptop-side controller-input → UDP sender
============================================================
Reads two Xbox-style gamepads (ROV + Claw), applies deadzone /
smoothing, and broadcasts a 14-field UDP datagram to the Pi at
SEND_HZ frames per second.

UDP packet format (space-separated, newline-terminated):
  forward  strafe  vertical  yaw  pitch  roll
  clawRotate  clawOpen  clawBrushless  pitchAngle  yawAngle  als
  boostBtn  restoreBtn

ALS telemetry (JSON, sent to local GUI on 127.0.0.1:ALS_PORT each frame):
  { "als": bool, "pitch": float, "yaw": float }
"""

import argparse
import sys
import time

if __package__:
    from .controllers import get_controllers
    from .rov_link import PI_IP, PORT, _build_packet, open_rov_link
    from .status import StatusPrinter
else:
    from controllers import get_controllers
    from rov_link import PI_IP, PORT, _build_packet, open_rov_link
    from status import StatusPrinter

import pygame


SEND_HZ  = 100    # control packet rate to the Pi
STATUS_HZ = 20    # human-readable status print rate (decoupled from SEND_HZ)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ROV laptop-side controller-input → UDP sender")
    parser.add_argument("--rov-index", type=int, default=None,
                        help="joystick index for the ROV pad (skips the prompt)")
    parser.add_argument("--claw-index", type=int, default=None,
                        help="joystick index for the Claw pad (skips the prompt)")
    args = parser.parse_args()

    joyROV, joyClaw = get_controllers(args.rov_index, args.claw_index)

    slow_mode   = False
    slow_pushed = False
    als         = False
    als_pushed  = False

    period     = 1.0 / SEND_HZ
    last       = 0.0
    log_period = 1.0 / STATUS_HZ
    last_log   = 0.0

    status = StatusPrinter()
    status.start()

    with open_rov_link() as send_frame:
        print(f"Sending to {PI_IP}:{PORT}")
        print("Press ESC or close the window to stop.")

        while True:
            # Drain the pygame event queue (prevents Windows freeze/crash)
            pygame.event.pump()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    print("\nWindow closed. Exiting.")
                    return
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    print("\nESC pressed. Exiting.")
                    return

            # ── Slow mode: Y latches on (35 % power), B restores normal ──
            if joyROV.Y == 1 and not slow_pushed:
                slow_mode = True
            slow_pushed = (joyROV.Y == 1)
            if joyROV.B == 1:
                slow_mode = False

            # ── ALS toggle: START button edge-detect ──────────────────────
            if joyROV.START == 1 and not als_pushed:
                als = not als
            als_pushed = (joyROV.START == 1)

            scale = 0.35 if slow_mode else 0.75

            # ── ROV axes ──────────────────────────────────────────────────
            ljy = joyROV.axis("LeftJoystickY",  dz=0.10, factor=0.2)   # forward/back
            ljx = joyROV.axis("LeftJoystickX",  dz=0.10, factor=0.2)   # strafe
            lt  = joyROV.axis("LeftTrigger",    dz=0.05, factor=0.2)   # descend
            rt  = joyROV.axis("RightTrigger",   dz=0.05, factor=0.2)   # ascend
            rjy = joyROV.axis("RightJoystickY", dz=0.10, factor=0.2)   # pitch
            rjx = joyROV.axis("RightJoystickX", dz=0.10, factor=0.2)   # yaw (twist)

            # RT = ascend (+vertical), LT = descend (-vertical)
            vert = (rt - lt) * 1.0

            # ── Claw controller ───────────────────────────────────────────
            claw_rotate    = int(joyClaw.Y) - int(joyClaw.B)    # Y=+1  B=-1
            claw_open      = int(joyClaw.X) - int(joyClaw.A)
            # Brushless "spinny hook": RT spins one way, LT the other. Both
            # triggers rest at 0 and read +1 pressed, so rt - lt gives
            # [-1, +1] with 0 = stopped (same pattern as vert = rt - lt above).
            claw_brush_rt  = joyClaw.axis("RightTrigger", dz=0.05, factor=0.2)
            claw_brush_lt  = joyClaw.axis("LeftTrigger",  dz=0.05, factor=0.2)
            claw_brushless = claw_brush_rt - claw_brush_lt

            # ── Vertical-thruster boost: A removes the limiter, X restores ──
            # Raw button states; the Pi latches them (A → full power on the 4
            # vertical thrusters, X → back to the normal limit).
            boost_btn   = int(joyROV.A)
            restore_btn = int(joyROV.X)

            roll = (joyROV.RightBumper - joyROV.LeftBumper) * scale

            pitch_out = rjy * scale * -1.0
            # Side-to-side: right stick X drives yaw (twist), left stick X
            # drives strafe. yaw_out also feeds the yawAngle PID setpoint below.
            yaw_out    = rjx * scale
            strafe_out = ljx * scale

            packet = _build_packet(
                ljy  * scale,
                strafe_out,
                vert,
                yaw_out,
                pitch_out,
                roll,
                claw_rotate,
                claw_open,
                claw_brushless,
                pitch_out,
                yaw_out,
                int(als),
                boost_btn,
                restore_btn,
            )

            now = time.time()
            if now - last >= period:
                send_frame(packet, als, pitch_out, yaw_out)
                last = now
                # Status output is throttled to STATUS_HZ and routed through the
                # StatusPrinter so a slow/stalled stdout reader can never block
                # this loop (which would stop the UDP stream and stale-stop the
                # thrusters on the Pi).
                if now - last_log >= log_period:
                    status.emit(" ".join((
                        f"Fwd: {ljy * scale:.2f}",
                        f"Str: {strafe_out:.2f}",
                        f"Vert: {vert:.2f}",
                        f"Pitch: {pitch_out:.2f}",
                        f"Yaw: {yaw_out:.2f}",
                        f"Roll: {roll:.2f}",
                        f"Slow: {slow_mode}",
                        f"ALS: {als}",
                        f"Spin: {claw_rotate}",
                        f"Open: {claw_open}",
                        f"Brush: {claw_brushless:.2f}",
                    )))
                    last_log = now

            time.sleep(0.001)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as exc:
        print(f"\nthruster.py error: {exc}", file=sys.stderr)
        if sys.stdin.isatty():
            input("Press Enter to exit...")   # keeps PowerShell open to show the error
        raise SystemExit(1)
    finally:
        pygame.quit()
