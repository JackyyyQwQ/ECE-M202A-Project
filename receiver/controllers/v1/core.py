"""Causal frame-decision environment, with an isolated legacy-equivalence mode."""
import copy
import hashlib
from collections import Counter

import numpy as np
from . import ROOT
from controller import choose_action, BUFFER_SAMPLES
from replay_controller_eval import FIRST, STRIDE, BATCH, RATE, PCM_COUNT, usb_bytes
from score_usb_traces import score
from usb_detect import EventReporter, CLASSES

ACTIONS = ('REPORT', 'LOOKAHEAD', 'REFINE')
SCHEMA = {
    'dimension': 61, 'dtype': 'float32', 'classes': list(CLASSES),
    'fields': {'0:10': 'current probabilities', '10:20': 'active hysteresis flags',
               '20:30': 'signed hysteresis margin', '30:40': 'same-prefix previous delta',
               '40:50': 'same-prefix next delta', '50': 'latency seconds',
               '51': 'slack seconds', '52': 'causal next arrival estimate seconds',
               '53': 'REFINE estimate seconds', '54': 'batch position /4',
               '55': 'received unreported queue /5', '56': 'remaining bytes /9000',
               '57': 'conservative PCM expiry seconds', '58': 'PCM available',
               '59': 'previous probability available', '60': 'next probability available'},
    'actions': list(ACTIONS), 'eof': 'STREAM_END observed after final FEAT packet; no horizon input',
}


def utility(counts, rho):
    tp, fp, fn = (counts.get(k, 0) for k in ('tp', 'fp', 'fn'))
    return 2 * tp - rho * (2 * tp + fp + fn)


class Environment:
    """One recording per episode. `clip` is a frozen-inference cache, never an observation.

    V1 drains already-ready feature packets at decision boundaries and after an
    optional action. Legacy mode consumes only the next packet when required.
    Firmware queues STREAM_END behind the final FEAT: replay models the marker
    at that packet's arrival, never advertises a known clip horizon in advance.
    """
    def __init__(self, clip, labels, timing, deadline=1200, rho=0., legacy=False,
                 rewards=True, budget=9000):
        self.clip, self.labels = clip, labels
        self.timing, self.deadline, self.rho = timing, deadline, rho
        self.legacy, self.rewards, self.budget = legacy, rewards, budget
        self.total = len(clip.batches) * BATCH
        assert self.total > 0
        self.reset()

    def reset(self):
        self.frame = self.arrived = self.bytes = 0
        self.refined = -1
        self.now = 0.
        self.reporter = EventReporter(CLASSES)
        self.events, self.requests, self.times, self.delays = [], [], [], []
        self.actions = Counter()
        self.invalid_requests = 0
        self.scores = None
        self.eof = False
        self.reward_sum = self.boundary_sum = 0.
        self.counts = score(self.trace(), self.labels, self.deadline)['timely_boundary'][0] if self.rewards else Counter()
        self.initial_utility = utility(self.counts, self.rho)
        self._advance()
        return self.observation(), self.mask()

    @property
    def done(self):
        return self.frame >= self.total

    def arrival(self, batch):
        return (self.timing['first_arrival_ms'] + batch * self.timing['batch_interval_ms']
                + len(self.requests) * self.timing['next_batch_contention_ms'])

    def _receive(self):
        assert self.arrived < len(self.clip.batches)
        self.now = max(self.now, self.arrival(self.arrived))
        self.now += self.timing['head_first_ms'] if self.arrived == 0 else self.timing['head_batch_ms']
        self.arrived += 1
        self.scores = self.clip.predict(self.arrived, self.refined)
        self.eof = self.arrived == len(self.clip.batches)  # received ordered STREAM_END

    def _drain(self):
        if not self.legacy:
            while self.arrived < len(self.clip.batches) and self.arrival(self.arrived) <= self.now:
                self._receive()

    def _advance(self):
        if not self.done:
            if self.frame >= self.arrived * BATCH:
                self._receive()
            self._drain()

    def interval(self):
        sample = FIRST + self.frame * STRIDE
        first = max(0, sample - 2 * STRIDE)
        captured = min(len(self.clip.pcm), int(self.now * 16))
        oldest = min(len(self.clip.pcm), int((self.now + 100) * 16)) - BUFFER_SAMPLES
        available = first >= oldest and first + PCM_COUNT <= captured
        lifetime_ms = (first + BUFFER_SAMPLES) / 16 - self.now - 100
        return first, bool(available), lifetime_ms

    def slack(self):
        return (FIRST + (self.frame + 1) * STRIDE) / 16 + self.deadline - self.now

    def mask(self):
        if self.done:
            return np.zeros(3, dtype=bool)
        first, available, _ = self.interval()
        remaining = self.budget - self.bytes
        return np.array([True, self.slack() >= 335 and not self.eof,
                         self.slack() >= 125 and available and remaining >= 9000
                         and remaining >= usb_bytes(self.frame, first)], dtype=bool)

    def observation(self):
        if self.done:
            return np.zeros(61, dtype=np.float32)
        i = self.frame
        p = self.scores[i]
        active = self.reporter.active
        previous, following = i > 0, i + 1 < self.arrived * BATCH
        first, available, lifetime = self.interval()
        # This estimate uses only the fixed calibration and completed requests.
        next_ms = 0 if self.eof else max(0., self.arrival(self.arrived) - self.now)
        state = np.concatenate((p, active, p - np.where(active, .3, .5),
            p - self.scores[i - 1] if previous else np.zeros(10),
            self.scores[i + 1] - p if following else np.zeros(10),
            [(self.now - (FIRST + (i + 1) * STRIDE) / 16) / 1000,
             self.slack() / 1000, next_ms / 1000, self.timing['refine_ms'] / 1000,
             (i % BATCH) / 4, (self.arrived * BATCH - i) / 5,
             (self.budget - self.bytes) / 9000, lifetime / 1000, available, previous, following])).astype(np.float32)
        assert state.shape == (61,) and np.isfinite(state).all()
        return state

    def snapshot(self):
        # Inference arrays are immutable cache values. Lists/state are owned copies.
        return {k: (v if k == 'scores' else copy.deepcopy(v)) for k, v in self.__dict__.items()
                if k not in ('clip', 'labels', 'timing')}

    def restore(self, snapshot):
        for k, v in snapshot.items():
            setattr(self, k, v if k == 'scores' else copy.deepcopy(v))

    def history_id(self):
        value = (self.frame, self.arrived, self.refined, self.now,
                 self.reporter.active.tolist(), self.events)
        return int.from_bytes(hashlib.blake2b(repr(value).encode(), digest_size=8).digest(), 'little')

    def trace(self):
        return {'sample_rate_hz': RATE, 'coverage_samples': [FIRST, FIRST + self.total * STRIDE],
                'events': self.events, 'requests': self.requests}

    def step(self, action, *, enforce=True, overhead_ms=0.):
        assert not self.done
        if enforce and not self.mask()[action]:
            raise ValueError(f'Illegal action {action} at frame {self.frame}')
        frame, before, charged = self.frame, self.now, 0
        previous_counts = self.counts.copy()
        self.now += overhead_ms
        self._drain()
        actual = action
        if action == 1:
            if self.arrived < len(self.clip.batches):
                self._receive()
                self._drain()
            else:
                actual = 0  # EOF safely resolves a pending wait without extra context.
        if action == 2:
            first, available, _ = self.interval()
            charge = usb_bytes(frame, first)
            if not available or charge > self.budget - self.bytes:
                if overhead_ms == 0:
                    raise ValueError('Invalid PCM retrieval')
                self.invalid_requests += 1
                actual = 0
            else:
                assert self.refined == -1  # 9000-byte V1 cap allows one request.
                self.now += self.timing['refine_ms']
                self.bytes += charge
                charged = charge
                self.requests.append((frame, first))
                self.refined = frame
                self.scores = self.clip.predict(self.arrived, self.refined)
                self._drain()
        final_time = self.now
        self.actions[ACTIONS[actual]] += 1
        # Match legacy counters, where a WAIT also contributes a REPORT.
        if self.legacy and actual == 1:
            self.actions['REPORT'] += 1
        if actual == 2:
            self.actions['REPLACED_FEATURES'] += 1
        emitted = list(self.reporter.accept(self.scores[frame], FIRST + frame * STRIDE))
        for event in emitted:
            event['host_report_ms'] = final_time
        self.events.extend(emitted)
        self.times.append(final_time)
        self.delays.append(final_time - (FIRST + (frame + 1) * STRIDE) / 16)
        if self.rewards and emitted:
            self.counts = score(self.trace(), self.labels, self.deadline)['timely_boundary'][0]
        delta = utility(self.counts, self.rho) - utility(previous_counts, self.rho)
        extra = max(0., final_time - self.report_time(frame))
        delay_cost, bytes_cost = .02 * extra / 320, .05 * charged / 9000
        reward = delta - delay_cost - bytes_cost
        self.boundary_sum += delta
        self.reward_sum += reward
        self.frame += 1
        self._advance()
        info = {'frame': frame, 'action': action, 'actual_action': actual,
                'before_ms': before, 'finalization_ms': final_time,
                'duration_ms': self.now - before, 'boundary_reward': delta,
                'counts_before': [previous_counts.get(k, 0) for k in ('tp','fp','fn')],
                'counts_after': [self.counts.get(k, 0) for k in ('tp','fp','fn')],
                'extra_delay_ms': extra, 'pcm_charge': charged,
                'delay_cost': delay_cost, 'bytes_cost': bytes_cost}
        return self.observation(), reward, self.done, self.mask(), info

    def report_time(self, frame):
        block = frame // BATCH
        return (self.timing['first_arrival_ms'] + block * self.timing['batch_interval_ms']
                + (self.timing['head_first_ms'] if block == 0 else self.timing['head_batch_ms']))


def baseline_action(env, policy, guard=0):
    margin = np.abs(env.scores[env.frame] - np.where(env.reporter.active, .3, .5)).min()
    _, available, _ = env.interval()
    if policy == 'report':
        return 0
    if policy == 'lookahead-one-batch':
        return int(env.frame // BATCH + 1 == env.arrived and not env.eof)
    if policy == 'uncertainty-refine':
        return 2 if margin < .15 and available and env.budget - env.bytes >= 9000 else 0
    action, _ = choose_action(margin, env.slack() - guard, available,
        env.budget - env.bytes if policy == 'adaptive' else 0, False)
    return ACTIONS.index(action) if action != 'LOOKAHEAD' or not env.eof else 0
