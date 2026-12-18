"""Single-machine routing. Only verified, direct score changes earn credit."""
from collections import Counter, OrderedDict, deque
import math
import time

from v23_periodic import _center, _index, _same

ARMS = ('periodic', 'seam', 'cut', 'forge', 'replay')


class YieldPolicy:
    """Reallocate exploratory slots only. Other slots keep v23.1 coverage.

    Cost is GPU wall time + worker seconds divided by the corresponding pool
    size. This estimates resource use, not actual elapsed time on a shared PC.
    """
    def __init__(self, forge=False):
        self.forge = forge
        self.pulls = Counter()
        self.cost = Counter()
        self.gain = Counter()
        self.extras = Counter()
        self.turn = 0
        self.events = deque()

    def record(self, arm, seconds=0., gain=0., pull=False):
        if arm not in ARMS or not all(math.isfinite(v) and v>=0 for v in (seconds,gain)):
            return
        now = time.monotonic()
        self.events.append((now,arm,seconds,gain,int(pull)))
        self.pulls[arm] += int(pull)
        self.cost[arm] += seconds
        self.gain[arm] += gain
        while self.events[0][0] < now-3600:
            _,k,s,g,p = self.events.popleft()
            self.pulls[k] -= p
            self.cost[k] = max(0., self.cost[k]-s)
            self.gain[k] = max(0., self.gain[k]-g)

    def credit(self, meta, report, n):
        # A concurrent publication may have caused a reload after our write.
        if (meta.get('valid') != [1000, 1000] or n not in report['wins']
                or not report.get('sha256') or report['sha256'] != meta.get('sha256')):
            return
        tag = meta.get('improvements',{}).get(str(n),'').split(':')[-1]
        vals = meta.get('gains',{}).get(str(n),[])
        if tag.startswith('v23_') and len(vals)==2:
            self.record(tag[4:],gain=min(map(float,vals)))

    def choose(self, replay_ready):
        self.turn += 1
        # Every fourth extra slot samples the less-tested generator. Even a
        # single lucky outcome cannot displace the rest of the ordinary cycle.
        arms = [a for a in ARMS if (self.forge or a != 'forge')
                and (replay_ready or a != 'replay')]
        if self.turn % 4 == 1:
            arm = min(arms,key=lambda a:(self.pulls[a],self.extras[a],a))
        else:
            def index(a):
                # Reward in millionths of score per estimated resource-second.
                mean = 1e6 * self.gain[a] / (20. + self.cost[a])
                bonus = .006 * math.sqrt(math.log(2+sum(self.pulls.values()))/(1+self.pulls[a]))
                return mean+bonus
            arm = max(arms,key=index)
        self.extras[arm] += 1
        return arm

    def summary(self):
        return {a:[self.pulls[a],round(self.cost[a],2),round(self.gain[a]*1e6,5)]
                for a in ARMS}


class ClosedLayouts:
    """A small per-size cache of non-improving completed CPU inputs.

    Never suppress a proxy win, a better proxy, a changed champion, a worker
    error, or the explicit replay arm. Centers and angles must agree under D4.
    """
    def __init__(self):
        self.by_n = OrderedDict()

    def add(self, n, L, proxy, q):
        if not math.isfinite(proxy) or not math.isfinite(L):
            return
        if n not in self.by_n:
            self.by_n[n] = deque(maxlen=8)
        self.by_n[n].append((L,proxy,_index(_center(q)[0])))
        self.by_n.move_to_end(n)
        if len(self.by_n)>220:
            self.by_n.popitem(last=False)

    def duplicate(self, n, L, proxy, q):
        if proxy < L or n not in self.by_n:
            return False
        # All inputs here are screened, finite float64 poses.
        center = _center(q)[0]
        return any(old==L and proxy>=prev and _same(center,idx,.0015,angle_threshold=.0015)
                   for old,prev,idx in self.by_n[n])

    def clear(self):
        self.by_n.clear()
