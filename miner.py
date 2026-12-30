"""FalconMiner Stratum V1 session and CUDA scheduler."""

import asyncio
import json
import math
import os
import secrets
import sqlite3
import ssl
import sys
import time
from statistics import median
from collections import deque
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import cuda
from version import NAME, VERSION

POOLS = {
    "sha3-256t": "stratum+tcp://stratum.codefalcon.dev:8758",
    "bc3hash": "stratum+tcp://stratum.codefalcon.dev:8757",
}
TICKERS = {"sha3-256t": "FJAR", "bc3hash": "BC3"}
GATEWAY = "stratum+tcp://127.0.0.1:3333"
DIFF1 = 65535 << 208
MAX = (1 << 256) - 1


def block_target(bits):
    """Decode the network target in a Stratum job, independently of share difficulty."""
    compact = int(bits, 16)
    exponent, mantissa = compact >> 24, compact & 0x007FFFFF
    if len(bits) != 8 or compact & 0x00800000 or not 1 <= exponent <= 34:
        raise ValueError("Invalid block target")
    value = (mantissa << (8 * exponent)) >> 24
    if not 0 < value <= MAX:
        raise ValueError("Invalid block target")
    return value


class BlockStore:
    """Store only unique accepted proof digests; no addresses or pool credentials."""

    def __init__(self, path=None):
        if path is None:
            if sys.platform == "win32":
                base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            else:
                base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
            path = base / "FalconMiner" / "blocks.sqlite3"
        self.path = path

    def counts(self, algo=None, proof=None):
        totals = dict.fromkeys(TICKERS, 0)
        if proof is None and not self.path.exists():
            return totals, 0
        if proof is not None and algo not in TICKERS:
            raise ValueError("Missing block algorithm")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
            # Older clients still write proof-only rows. Never infer their coin from a profile.
            legacy = 0
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='blocks'").fetchone():
                legacy = db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]
            db.execute("CREATE TABLE IF NOT EXISTS coin_blocks ("
                       "algo TEXT NOT NULL, proof BLOB NOT NULL, PRIMARY KEY (algo, proof))")
            if proof is not None:
                db.execute("INSERT OR IGNORE INTO coin_blocks VALUES (?, ?)", (algo, proof))
            totals.update(db.execute("SELECT algo, COUNT(*) FROM coin_blocks GROUP BY algo"))
            return totals, legacy


class RollingRate:
    """Time-weighted rate over up to 60 s; trim the oldest partial interval."""

    def __init__(self):
        self.samples = deque()
        self.total = 0
        self.last = None
        self.value = 0.0

    def add(self, start, end, n):
        if not self.samples:
            self.samples.append((start, self.total))
        self.total += n
        if self.last is not None and end - self.last < 1:
            return self.value
        self.last = end
        self.samples.append((end, self.total))
        cutoff = end - 60
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        t, count = self.samples[0]
        if t < cutoff:
            following, cumulative = self.samples[1]
            count += (cumulative - count) * (cutoff - t) / (following - t)
            t = cutoff
        self.value = (self.total - count) / max(1e-6, end - t)
        return self.value


def endpoint(url):
    p = urlsplit(url if "://" in url else "stratum+tcp://" + url)
    if (
        not p.hostname
        or not p.port
        or p.username is not None
        or p.path not in ("", "/")
        or p.query
        or p.fragment
        or p.scheme not in ("stratum+tcp", "stratum+ssl", "stratum+tls")
    ):
        raise ValueError("Use stratum+tcp://host:port or stratum+ssl://host:port")
    return p.hostname, p.port, p.scheme != "stratum+tcp"


def difficulty(value, *, exclusive=False):
    d = Decimal(str(value))
    if not d.is_finite() or not Decimal("1e-90") <= d <= Decimal("1e80"):
        raise ValueError("Invalid difficulty")
    a, b = d.as_integer_ratio()
    # FalconLink checks proof < threshold; CUDA compares proof <= target.
    target = DIFF1 * b // a - int(exclusive)
    if target < 0:
        raise ValueError("Invalid gateway difficulty")
    return min(MAX, target).to_bytes(32, "little")


def digest(data):
    return sha256(sha256(data).digest()).digest()


def prefix(job, extra):
    _, prev, first, last, branches, version, bits, clock, *_ = job
    root = digest(bytes.fromhex(first + extra + last))
    for branch in branches:
        root = digest(root + bytes.fromhex(branch))
    previous = b"".join(bytes.fromhex(prev[i : i + 8])[::-1] for i in range(0, 64, 8))
    data = bytes.fromhex(version)[::-1] + previous + root + bytes.fromhex(bits + clock)[::-1]
    if len(data) != 76 or len(prev) != 64 or any(len(v) != 8 for v in (version, bits, clock)):
        raise ValueError("Invalid mining.notify")
    return data


class BatchTuner:
    """Time live scans independently per GPU, without reserving extra nonces."""

    @classmethod
    def for_device(cls, bc, name, device):
        return cls(bc, name, cuda.sm_count(device) if bc else 0)

    def __init__(self, bc, name="", sms=0):
        self.fast_start = bc and name.strip().endswith("RTX 5090")
        self.wave = 0
        self.sizes = (
            2048, 4096, 5440, 8192, 10880, 16384, 21760, 30720, 32768, 43520,
            49152, 61440, 65536, 87040, 98304, 104448, 130560, 139264, 174080,
            196608, 217600, 278528
        ) if bc else (
            1 << 20, 1 << 21, 1 << 22, 1 << 23, 1 << 24, 1 << 25, 1 << 26
        )
        if self.fast_start:
            # 6, 7 and 8 warps per SM across 170 SMs. Keep smaller fallbacks.
            self.sizes = (2048, 4096, 5440, 8192, 10880, 16384, 21760, 32640, 38080, 43520,
                          54400, 65280, 76160, 87040, 108800, 136000, 163200, 190400, 217600,
                          261120, 304640, 348160)
        elif bc and 1 <= sms <= 170:
            # The grouped CUDA stages process 8 candidates per thread, 256 threads per block.
            self.wave = sms * 8 * 256
            smaller = {n for n in self.sizes if n < self.wave}
            self.sizes = tuple(sorted(smaller)) + tuple(range(self.wave, 348161, self.wave))
        self.restart()

    def restart(self):
        self.batch = self.sizes[-1] if self.fast_start else (self.wave or self.sizes[0])
        self.best = None
        self.peak_rate = 0.0
        self.locked = False
        self.warmup = 2
        self.samples = []
        self.slow_since = None
        self.ceiling = None

    def choose(self, limit):
        # Reopen the search after a change in pool difficulty unlocks larger grids.
        ceiling = next((n for n in reversed(self.sizes) if n <= limit), 0)
        if self.ceiling != ceiling:
            if self.fast_start or self.wave:
                self.restart()
                self.batch = min(self.batch, ceiling or self.sizes[0])
            elif self.batch > limit or (self.locked and self.batch == self.ceiling):
                self.restart()
            self.ceiling = ceiling
        return min(self.batch, limit)

    def observe(self, n, elapsed, now, limit):
        if n != self.batch or elapsed <= 0:
            return
        if self.warmup:
            self.warmup -= 1
            return
        self.samples.append(elapsed)
        if len(self.samples) < 5 or sum(self.samples) < 0.15:
            return
        duration = median(self.samples)
        self.samples.clear()
        rate = n / duration
        if self.locked:
            if rate >= self.best[0] * 0.85:
                self.slow_since = None
            elif self.slow_since is None:
                self.slow_since = now
            elif now - self.slow_since >= 30:
                self.restart()
                return "retuning after sustained slowdown"
            return

        report = f"batch {n}: {rate:,.0f} H/s, {duration * 1000:.1f} ms"
        if self.wave and self.best is None and duration > 0.5 and n > self.sizes[0]:
            self.batch = self.sizes[self.sizes.index(n) - 1]
            return report
        if self.wave and n < self.wave:
            # A pool cap or a slow first wave already ruled out larger launches.
            self.best = rate, n
            self.locked = True
            return report + f" / selected {n}"
        if self.fast_start:
            # Descend through the measured range. If even that is too slow,
            # keep stepping down until a responsive launch is available.
            if duration <= 0.5:
                self.peak_rate = max(self.peak_rate, rate)
                if rate * 1.02 >= self.peak_rate:
                    self.best = rate, n
            index = self.sizes.index(n)
            if index and (n > 261120 or self.best is None):
                self.batch = self.sizes[index - 1]
                return report
            self.best = self.best or (rate, n)
            self.locked = True
            self.batch = self.best[1]
            return report + f" / selected {self.batch}"

        # Prefer shorter work when speeds are within measurement noise.
        if self.best is None or (duration <= 0.5 and rate > self.best[0] * 1.02):
            self.best = rate, n
        index = self.sizes.index(n) + 1
        if duration < 0.5 and index < len(self.sizes) and self.sizes[index] <= limit:
            self.batch = self.sizes[index]
        else:
            self.locked = True
            self.batch = self.best[1]
            report += f" / selected {self.batch}"
        return report


class Miner:
    def __init__(self, block_path=None):
        self.names = cuda.devices()
        self.task = None
        self.events = deque(maxlen=40)
        self.store = BlockStore(block_path)
        try:
            self.block_counts, legacy = self.store.counts()
            if legacy:
                self.log(f"Unassigned blocks from older versions: {legacy} (not included in coin totals)")
        except (OSError, sqlite3.Error):
            self.block_counts = dict.fromkeys(TICKERS)
            self.log("Lifetime block counter unavailable")
        self.history = deque(maxlen=120)
        self.reset()
        self.state = "Ready"

    def reset(self):
        self.history.clear()
        self.meters = [RollingRate() for _ in self.names]
        self.rates = [0.0] * len(self.names)
        self.selected = []
        self.tuners = {}
        self.batch_shares = {}
        self.accepted_work = 0.0
        self.recent_work = deque()
        self.final_window = (0.0, 0, 0.0)
        self.final_accepted_hps = 0.0
        self.accepted = self.rejected = self.latency = 0
        self.falconlink = False
        self.url = self.algo = ""
        self.started = None

    def log(self, message):
        entry = time.strftime("%H:%M:%S  ") + message
        self.events.appendleft(entry)
        print(entry, flush=True)

    def update_rates(self):
        # Include downtime in the rolling average; do not jump to zero on a retry.
        now = time.monotonic()
        for device in self.selected:
            meter = self.meters[device]
            if meter.last is not None and now - meter.last >= 2:
                self.rates[device] = meter.add(now, now, 0)

    def accepted_hps(self):
        """Pool-acknowledged work per session second, including reconnect downtime."""
        if self.started is None:
            return self.final_accepted_hps
        elapsed = time.monotonic() - self.started
        return self.accepted_work / elapsed if elapsed > 0 else 0.0

    def prune_work(self, now):
        while self.recent_work and self.recent_work[0][0] <= now - 120:
            self.recent_work.popleft()

    def accepted_window(self):
        """H/s, number of acknowledgements and seconds in the trailing window."""
        if self.started is None:
            return self.final_window
        now = time.monotonic()
        self.prune_work(now)
        seconds = min(120.0, max(0.0, now - self.started))
        work = math.fsum(value for _, value in self.recent_work)
        return (work / seconds if seconds else 0.0, len(self.recent_work), seconds)

    def finish_rates(self):
        self.final_window = self.accepted_window()
        self.final_accepted_hps = self.accepted_hps()
        self.started = None

    @property
    def blocks(self):
        return self.block_counts.get(self.algo)

    def snapshot(self):
        return {
            "names": self.names,
            "rates": list(self.rates),
            "selected": self.selected,
            "blocks": self.blocks,
            "block_counts": self.block_counts.copy(),
            "accepted": self.accepted,
            "accepted_hps": self.accepted_hps(),
            "accepted_window": self.accepted_window(),
            "rejected": self.rejected,
            "latency": self.latency,
            "state": self.state,
            "running": bool(self.task and not self.task.done()),
            "url": self.url,
            "algo": self.algo,
            "events": list(self.events),
            "version": VERSION,
            "uptime": int(time.monotonic() - self.started) if self.started else 0,
            "history": list(self.history),
            "pools": POOLS,
            "gateway": GATEWAY,
            "falconlink": self.falconlink,
        }

    def start(self, algo, url, user, password, devices, falconlink=False):
        if self.task and not self.task.done():
            raise ValueError("Stop the current session first")
        algo = algo.lower()
        if algo not in POOLS or not user.strip():
            raise ValueError("Select a supported algorithm and enter a wallet or username")
        if devices == "all":
            ids = list(range(len(self.names)))
        else:
            ids = [int(i) for i in devices.split(",")]
        if len(set(ids)) != len(ids) or any(i not in range(len(self.names)) for i in ids):
            raise ValueError("Invalid GPU selection")
        url = url or (GATEWAY if falconlink else POOLS[algo])
        address = endpoint(url)
        self.reset()
        self.falconlink = falconlink
        if falconlink:
            self.log(f"FalconLink {TICKERS[algo]} / gateway accepts may include local-only shares")
        self.algo, self.url, self.selected = algo, url, ids
        self.tuners = {i: BatchTuner.for_device(algo == "bc3hash", self.names[i], i) for i in ids}
        self.started = time.monotonic()
        self.state = "Connecting"
        self.task = asyncio.create_task(self.run(address, user.strip(), password))

    async def stop(self):
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.state = "Stopped"
        self.rates = [0.0] * len(self.names)
        self.finish_rates()

    async def run(self, address, user, password):
        host, port, secure = address
        delay = 1
        while True:
            self.state = "Connecting"
            self.log(f"{self.algo} / {host}:{port} / GPU {self.selected}")
            try:
                ctx = ssl.create_default_context() if secure else None
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port, ssl=ctx, limit=2**20), 12
                )
                connected = time.monotonic()
                try:
                    await self.session(reader, writer, user, password)
                finally:
                    writer.close()
            except (RuntimeError, PermissionError) as exc:
                self.state = "Error"
                self.rates = [0.0] * len(self.names)
                self.log(str(exc))
                self.finish_rates()
                return
            except (
                OSError,
                asyncio.TimeoutError,
                ValueError,
                TypeError,
                LookupError,
                ArithmeticError,
            ) as exc:
                if self.state == "Mining" and time.monotonic() - connected >= 60:
                    delay = 1
                self.state = "Reconnecting"
                self.log(f"{exc or type(exc).__name__} / retry in {delay}s")
                await asyncio.sleep(delay)
                delay = min(30, delay * 2)

    async def session(self, reader, writer, user, password):
        job = None
        generation = 0
        subscribed = authorized = False
        target = difficulty(1, exclusive=self.falconlink)
        pending = {}
        serial = 2
        seen = deque(maxlen=128)
        ready = asyncio.Event()
        last = time.monotonic()

        def send(i, method, params):
            writer.write(
                (json.dumps({"id": i, "method": "mining." + method, "params": params}) + "\n").encode()
            )

        def assign(params, force=False):
            nonlocal job, generation
            if force or params[8]:
                generation += 1
            # One nonce allocator shared by all cards on the event loop.
            network = block_target(params[6])
            effective = max(network, int.from_bytes(target, "little")).to_bytes(32, "little")
            job = {
                "params": params,
                "target": effective,
                "assigned_target": target,
                # Freeze the assigned pool target, not the easier of pool and network.
                "share_work": (1 << 256) / (1 + int.from_bytes(target, "little")),
                "network": network,
                "pos": 0,
                "extra": secrets.randbits(size * 8),
            }
            job["generation"] = generation
            if authorized:
                ready.set()

        async def receive():
            nonlocal subscribed, authorized, target, ex1, size, last
            while True:
                line = await asyncio.wait_for(reader.readline(), 180 if authorized else 20)
                if not line:
                    if pending:
                        raise ConnectionError(f"Pool closed after submit ({len(pending)} unanswered)")
                    raise ConnectionError("Pool disconnected")
                msg = json.loads(line, parse_float=Decimal)
                if not isinstance(msg, dict):
                    raise TypeError("Invalid Stratum message")
                method, args = msg.get("method"), msg.get("params", [])
                i, result = msg.get("id"), msg.get("result")
                now = time.monotonic()
                if method in ("client.get_version", "mining.ping"):
                    reply = NAME if method == "client.get_version" else "pong"
                    writer.write((json.dumps({"id": i, "result": reply, "error": None}) + "\n").encode())
                elif method == "mining.set_difficulty":
                    target = difficulty(args[0], exclusive=self.falconlink)
                    self.log(f"Share difficulty {args[0]}")
                elif method == "mining.set_target":
                    target = int(args[0], 16).to_bytes(32, "little")
                elif method == "mining.notify":
                    if not subscribed:
                        raise ValueError("Job before subscription")
                    key = json.dumps(args[:8])
                    # A fixed-difficulty authorization can reissue the same job.
                    changed = self.falconlink and job and job["assigned_target"] != target
                    if key not in seen or (changed and args[8]):
                        seen.append(key)
                        assign(args)
                elif method == "mining.set_extranonce" or i == 1:
                    if i == 1 and not result:
                        raise ConnectionError("Subscription refused")
                    ex1, size = args[:2] if method else result[1:3]
                    if not 0 <= size <= 32:
                        raise ValueError("Invalid extranonce size")
                    bytes.fromhex(ex1)
                    if not subscribed:
                        subscribed = True
                        self.latency = round((now - last) * 1000)
                        last = now
                        send(2, "authorize", [user, password])
                    elif job:
                        assign(job["params"], force=True)
                elif i == 2:
                    if result is not True:
                        raise PermissionError("Authorization refused. Check username and password.")
                    authorized = True
                    self.state = "Waiting for job"
                    self.log("Authorized")
                    if job:
                        ready.set()
                elif i in pending:
                    sent, candidate, gpu, batch, work = pending.pop(i)
                    self.latency = round((now - sent) * 1000)
                    ok = result is True and not msg.get("error")
                    if ok:
                        self.accepted_work += work
                        self.prune_work(now)
                        self.recent_work.append((now, work))
                    self.accepted += int(ok)
                    self.rejected += int(not ok)
                    counts = self.batch_shares.setdefault((gpu, batch), [0, 0])
                    counts[0 if ok else 1] += 1
                    self.log(("Accepted" if ok else "Rejected") + f" / {self.latency} ms"
                             f" / GPU {gpu} batch {batch}: {counts[0]} accepted, {counts[1]} rejected")
                    if ok and candidate is not None:
                        try:
                            self.block_counts, _ = self.store.counts(self.algo, candidate)
                            self.log(f"{TICKERS[self.algo]} block found / lifetime {self.blocks}")
                        except (OSError, sqlite3.Error):
                            self.log(f"{TICKERS[self.algo]} block found / could not save lifetime count")
                elif method == "client.reconnect":
                    raise ConnectionError("Pool requested reconnect")

        async def worker(device):
            nonlocal serial
            bc = self.algo == "bc3hash"
            tuner = self.tuners[device]
            retry = []
            while True:
                await ready.wait()
                current = job
                params = current["params"]
                if retry and retry[-1][0] is not current:
                    retry.clear()
                rescan = bool(retry)
                if rescan:
                    _, extra, pos, n = retry.pop()
                else:
                    pos = current["pos"]
                    if pos == 1 << 32:
                        current["extra"] = (current["extra"] + 1) % (1 << (8 * size))
                        pos = 0
                        current["rounds"] = current.get("rounds", 0) + 1
                        if current["rounds"] >= 1 << (8 * size):
                            ready.clear()
                            continue
                    # Keep the expected result count well below the 64-slot buffer.
                    limit = (16 << 256) // (1 + int.from_bytes(current["target"], "little"))
                    n = min(tuner.choose(limit), (1 << 32) - pos)
                    current["pos"] = pos + n
                    extra = current["extra"].to_bytes(size, "big").hex()
                header = prefix(params, ex1 + extra) + pos.to_bytes(4, "little")
                self.state = "Mining"
                start = time.monotonic()
                tick = time.perf_counter()
                answer = await asyncio.to_thread(cuda.scan, device, bc, header, current["target"], n)
                elapsed = time.perf_counter() - tick
                end = time.monotonic()
                self.rates[device] = self.meters[device].add(start, end, n)
                if not rescan and answer.count <= 64:
                    report = tuner.observe(n, elapsed, end, limit)
                    if report:
                        self.log(f"GPU {device} auto / {report}")
                if current["generation"] != generation:
                    continue
                if answer.count > 64:
                    # Re-scan both halves before sending any share from this range.
                    half = n // 2
                    retry.extend([(current, extra, pos + half, n - half), (current, extra, pos, half)])
                    continue
                for index, nonce in enumerate(answer.nonce[: answer.count]):
                    if len(pending) >= 256:
                        raise ConnectionError("Too many unanswered shares")
                    serial += 1
                    proof = bytes(answer.proofs[index])
                    candidate = proof if int.from_bytes(proof, "little") <= current["network"] else None
                    pending[serial] = time.monotonic(), candidate, device, n, current["share_work"]
                    send(serial, "submit", [user, params[0], extra, params[7], f"{nonce:08x}"])
                await writer.drain()

        ex1, size = "", 0
        send(1, "subscribe", [NAME])
        tasks = [asyncio.create_task(receive())] + [
            asyncio.create_task(worker(i)) for i in self.selected
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
