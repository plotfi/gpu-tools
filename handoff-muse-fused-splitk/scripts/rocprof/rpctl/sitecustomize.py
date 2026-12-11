"""rocprofv3 --selected-regions control for every Python process of a server (put this dir on PYTHONPATH; only active
when RPCTL_FILE is set): a daemon thread polls RPCTL_FILE every 20 ms and calls roctxProfilerResume(0) when it
contains "1", roctxProfilerPause(0) when "0", and on "x" pauses and calls libc exit(0), which runs the C atexit
handlers where rocprofv3 writes its output (SIGTERM / SIGKILL lose the trace); PyDLL keeps the GIL so the
Python threads cannot race the teardown."""
import os

_f = os.environ.get("RPCTL_FILE")
if _f:
    import ctypes
    import threading
    import time

    def _loop(path=_f):
        lib = ctypes.CDLL(os.environ["RPCTL_ROCTX"])
        state = "0"
        while True:
            try:
                with open(path) as fh:
                    want = fh.read().strip()[:1]
            except OSError:
                want = "0"
            if want == "x":
                if state == "1":
                    lib.roctxProfilerPause(0)
                ctypes.PyDLL(None).exit(0)  # holds the GIL: Python threads stay frozen during teardown
            if want in ("0", "1") and want != state:
                (lib.roctxProfilerResume if want == "1" else lib.roctxProfilerPause)(0)
                state = want
            time.sleep(0.02)

    threading.Thread(target=_loop, daemon=True, name="rpctl").start()
