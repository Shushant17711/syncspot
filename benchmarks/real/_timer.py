"""Time a reproducer without any profiler: python _timer.py script.py -> prints ms per optimizer step.

Skips the first WARM steps (synchronizing after them), then synchronizes once at the end so queued GPU work is counted."""
import runpy, sys, time, torch
from torch.optim.optimizer import register_optimizer_step_post_hook

WARM = 10
marks = []
def _mark(*a):
    marks.append(None)
    if len(marks) == WARM:  # drain the warm-up queue, so only the measured steps' GPU work is timed
        torch.cuda.synchronize()
        marks[-1] = time.perf_counter()


register_optimizer_step_post_hook(_mark)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
torch.cuda.synchronize()
end = time.perf_counter()
print((end - marks[WARM - 1]) / (len(marks) - WARM) * 1000)
