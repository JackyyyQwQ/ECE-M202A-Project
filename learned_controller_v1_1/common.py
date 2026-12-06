import json
from pathlib import Path

from learned_controller_v1 import data
from final_evaluation import core as final

ROOT = data.ROOT
OUT = ROOT / 'output/controller_v1_1'
ORIGINAL = ROOT / 'output/controller_deadline_sweep/2000'
BUFFER = ORIGINAL / 'experiences'
read = lambda p: json.loads(Path(p).read_text())
write = data.write_json
sha = data.sha
SEEDS = [2026, 2027, 2028]
COEFFICIENTS = [.02, .005]
RHO = read(ORIGINAL / 'rho.json')['rho']


def partitions():
    # Read the immutable manifest, but expose only development populations.
    split = read(data.OUT / 'splits.json')['partitions']
    return {p: split[p] for p in ('train', 'validation')}


class Runtime(data.FrozenRuntime):
    """Original audio inference, copy-on-write caches and a population allowlist."""
    def __init__(self):
        self.allowed = {r['filename']: r for rows in partitions().values() for r in rows}
        super().__init__()
        self.labels = {k: v for k, v in self.labels.items() if k in self.allowed}

    def clip(self, record):
        assert record == self.allowed[record['filename']], 'Non-development recording'
        destination = OUT / 'cache' / (record['filename'] + '.pkl')
        destination.parent.mkdir(parents=True, exist_ok=True)
        original = data.CACHE
        try:
            if destination.exists():
                data.CACHE = destination.parent
            clip = data.Clip(self, record)
            # Original cache is read only; write a new shard only if extended.
            clip.path = destination
            return clip
        finally:
            data.CACHE = original


def key(summary):
    return (summary['timely_boundary']['micro_f1'] or 0.,
            -summary['mean_frame_delay_ms'], -summary['pcm_bytes'])


def feasible(summary):
    return summary['mean_frame_delay_ms'] <= 850 and summary['p95_frame_delay_ms'] <= 1400


def run_folder(coefficient, seed, pilot=False):
    return OUT / ('pilot' if pilot else 'training') / str(coefficient) / str(seed)
