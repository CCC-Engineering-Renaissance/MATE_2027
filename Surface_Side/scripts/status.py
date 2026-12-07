"""Non-blocking status output for the pilot control loop."""

import queue
import threading


class StatusPrinter:
    """Print status lines from a background thread via a bounded queue.

    Why this exists: the control loop sends UDP at SEND_HZ. If it also calls
    print() directly and the consumer of stdout stalls (e.g. the GUI reads the
    process output on its main thread and falls behind), the OS pipe buffer
    fills and print() *blocks* — which freezes the loop, stops the UDP stream,
    and makes the Pi stale-stop every thruster after 500 ms.

    Here the loop only does a non-blocking enqueue: if stdout is backed up the
    queue fills and new lines are dropped, so logging can never stall control.
    The daemon thread does the (possibly blocking) print() in isolation.
    """

    def __init__(self, maxsize: int = 256) -> None:
        self._q: "queue.Queue[str | None]" = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def emit(self, line: str) -> None:
        """Queue a line for printing; drop it if the consumer is backed up."""
        try:
            self._q.put_nowait(line)
        except queue.Full:
            pass  # never block the control loop on a stalled stdout reader

    def _run(self) -> None:
        while True:
            line = self._q.get()
            if line is None:
                return
            try:
                print(line, flush=True)
            except (BrokenPipeError, OSError):
                return
