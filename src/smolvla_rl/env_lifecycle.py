"""Lifecycle helpers; importing this module does not load a renderer."""
import json
import os
import sys
from datetime import datetime, timezone


def worker_event(event, **details):
    record = {"event": event, "time": datetime.now(timezone.utc).isoformat(),
              "pid": os.getpid(), "ppid": os.getppid(), **details}
    sys.stderr.write(json.dumps(record) + "\n")
    sys.stderr.flush()


class DeferredRenderMixin:
    """Keep constructor physics/RNG work and required camera initialization.

    LIBERO callers must reset before rendering. The original hard reset remains
    intact, so fixture placement and observation initialization retain their
    original order. Only camera-free environments can skip the constructor
    renderer: camera Observable validation renders during construction.
    """
    def __init__(self, *args, **kwargs):
        self._constructing_environment = True
        try:
            super().__init__(*args, **kwargs)
        except BaseException as error:
            # A constructor may fail before the wrapper receives self.env.
            for attribute, method in (("viewer", "_destroy_viewer"), ("sim", "_destroy_sim")):
                if getattr(self, attribute, None) is not None:
                    try:
                        getattr(self, method)()
                    except BaseException as cleanup_error:
                        error.add_note(f"Constructor cleanup ({method}): {cleanup_error!r}")
            raise
        finally:
            self._constructing_environment = False

    def _reset_internal(self):
        if not self._constructing_environment or getattr(self, "use_camera_obs", False):
            return super()._reset_internal()
        enabled = self.has_offscreen_renderer
        self.has_offscreen_renderer = False
        try:
            return super()._reset_internal()
        finally:
            self.has_offscreen_renderer = enabled


class SafeWrapperMixin:
    reset_attempts = 5
    randomization_error = None

    def reset(self):
        if getattr(self, "env", None) is None:
            raise RuntimeError("Cannot reset a closed LIBERO environment")
        for attempt in range(1, self.reset_attempts + 1):
            try:
                return self.env.reset()
            except self.randomization_error as error:
                if attempt == self.reset_attempts:
                    error.add_note(f"LIBERO reset failed after {attempt} placement attempts")
                    raise
                worker_event("libero_reset_retry", attempt=attempt, error=repr(error))
        raise AssertionError("reset_attempts must be positive")

    def close(self):
        core = getattr(self, "env", None)
        self.env = None
        if core is not None:
            core.close()


def safe_libero_environment():
    """Install task subclasses only inside a dedicated, single-threaded worker.

    No files in LIBERO or robosuite are patched. Preserve task class names because
    LIBERO uses them when loading task-specific assets.
    """
    from libero.libero.envs.env_wrapper import OffScreenRenderEnv, TASK_MAPPING
    from robosuite.utils.errors import RandomizationError

    replacements = {}
    for name, task_type in list(TASK_MAPPING.items()):
        if not issubclass(task_type, DeferredRenderMixin):
            if task_type not in replacements:
                replacements[task_type] = type(task_type.__name__, (DeferredRenderMixin, task_type),
                                               {"__module__": task_type.__module__})
            TASK_MAPPING[name] = replacements[task_type]

    class SafeOffScreenRenderEnv(SafeWrapperMixin, OffScreenRenderEnv):
        randomization_error = RandomizationError

    return SafeOffScreenRenderEnv
