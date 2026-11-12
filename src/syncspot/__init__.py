"""Find the lines in a PyTorch training loop that make the GPU wait for Python."""

from .report import Report, Site
from .session import Session, watch

__version__ = "0.1.0"
__all__ = ["watch", "Session", "Report", "Site", "__version__"]
