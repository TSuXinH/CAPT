# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import re
import math
import json
import glob
import time
import shutil
import random
import hashlib
import argparse
import zipfile
import atexit
from datetime import timedelta
from contextlib import nullcontext
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

# Keep the original acceleration defaults.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.backends.cudnn.benchmark = True
except Exception:
    pass
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

__all__ = [name for name in globals() if not name.startswith('__')]
