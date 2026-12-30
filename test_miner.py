import asyncio
import hashlib
import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cuda
from miner import BatchTuner, DIFF1, Miner, RollingRate, block_target, difficulty, endpoint, prefix
from version import VERSION

JOB = [
    "7",
    bytes(range(32)).hex(),
    "0102",
    "abcd",
    ["cd" * 32],
    "20000000",
    "1d00ffff",
    "65aa34bb",
    True,
]


class TestTuner(unittest.TestCase):
    def test_bc3_wave_selection(self):
        with patch("cuda.sm_count", return_value=68) as sm:
            tuner = BatchTuner.for_device(True, "RTX 3080", 1)
            sm.assert_called_once_with(1)
        for n, duration in [(139264, 0.19), (278528, 0.378)]:
            for _ in range(7 if n == 139264 else 5):
                self.assertEqual(tuner.choose(1 << 26), n)
                tuner.observe(n, duration, 1, 1 << 26)
        self.assertTrue(tuner.locked)
        self.assertEqual(tuner.batch, 139264)
        self.assertEqual(tuner.choose(20000), 16384)
        self.assertEqual(tuner.choose(1 << 26), 139264)

    def test_bc3_wave_latency_and_fallback(self):
        tuner = BatchTuner(True, "RTX 4060", 24)
        self.assertEqual(tuner.batch, 49152)
        for _ in range(7):
            tuner.observe(tuner.choose(100000), .6, 1, 100000)
        self.assertEqual(tuner.batch, 43520)
        for _ in range(5):
            tuner.observe(tuner.choose(100000), .4, 1, 100000)
        self.assertTrue(tuner.locked)
        self.assertEqual(tuner.batch, 43520)
        self.assertEqual(BatchTuner(True, "GPU", 0).batch, 2048)
        self.assertEqual(BatchTuner(False, "GPU", 24).batch, 1 << 20)
        self.assertEqual(BatchTuner(True, "RTX 5090", 170).batch, 348160)

    def test_5090_fast_start(self):
        name = "NVIDIA GeForce RTX 5090"
        tuner = BatchTuner(True, name)
        for size, duration in [(348160, 0.130), (304640, 0.126), (261120, 0.123)]:
            for _ in range(7 if size == 348160 else 5):
                self.assertEqual(tuner.choose(1 << 26), size)
                tuner.observe(size, duration, 1, 1 << 26)
        self.assertTrue(tuner.locked)
        self.assertEqual(tuner.batch, 348160)
        self.assertEqual(tuner.choose(18000), 16384)
        self.assertEqual(tuner.choose(1 << 26), 348160)
        self.assertEqual(BatchTuner(False, name).batch, 1 << 20)
        self.assertEqual(BatchTuner(True, name + " Laptop GPU").batch, 2048)

    def test_5090_latency_fallback(self):
        tuner = BatchTuner(True, "RTX 5090")
        for n, duration in [(348160, .65), (304640, .60), (261120, .52), (217600, .41)]:
            for _ in range(7 if n == 348160 else 5):
                self.assertEqual(tuner.batch, n)
                tuner.observe(n, duration, 1, 1 << 26)
        self.assertTrue(tuner.locked)
        self.assertEqual(tuner.batch, 217600)

    def test_select_and_retune(self):
        for bc in (False, True):
            tuner = BatchTuner(bc)
            first, second, third = tuner.sizes[:3]
            for _ in range(10):
                tuner.observe(first - 1, 0.001, 0, first)
            self.assertEqual(tuner.warmup, 2)
            for n, duration in [(first, 0.1), (second, 0.15), (third, 0.35)]:
                while tuner.batch == n and not tuner.locked:
                    tuner.observe(n, duration, 1, third)
            self.assertTrue(tuner.locked)
            self.assertEqual(tuner.batch, second)
            for now in [2, 31, 33]:
                for _ in range(5):
                    tuner.observe(second, 0.3, now, third)
            self.assertFalse(tuner.locked)
            self.assertEqual(tuner.batch, first)

    def test_latency_guard(self):
        tuner = BatchTuner(True)
        for duration in [0.4] * 7 + [0.55] * 5:
            tuner.observe(tuner.batch, duration, 1, 1 << 26)
        self.assertTrue(tuner.locked)
        self.assertEqual(tuner.batch, 2048)

    def test_pool_limit(self):
        tuner = BatchTuner(True)
        self.assertEqual(tuner.choose(16), 16)
        for _ in range(7):
            tuner.observe(tuner.choose(2048), 0.1, 1, 2048)
        self.assertTrue(tuner.locked)
        tuner.choose(8192)
        self.assertFalse(tuner.locked)


class TestMiner(unittest.IsolatedAsyncioTestCase):
    async def test_accepted_window(self):
        miner = Miner()
        miner.started = 100
        miner.recent_work.extend([(101, 1200), (102, 2400)])
        with patch("miner.time.monotonic", return_value=110):
            self.assertEqual(miner.accepted_window(), (360, 2, 10))
        with patch("miner.time.monotonic", return_value=221):
            self.assertEqual(miner.accepted_window(), (20, 1, 120))
            await miner.stop()
        self.assertEqual(miner.snapshot()["accepted_window"], (20, 1, 120))
        miner.reset()
        self.assertEqual(miner.accepted_window(), (0, 0, 0))

    async def test_accepted_session_clock(self):
        miner = Miner()
        self.assertEqual(miner.accepted_hps(), 0)
        miner.started = 100
        miner.accepted_work = 12000
        miner.state = "Reconnecting"
        with patch("miner.time.monotonic", return_value=100):
            self.assertEqual(miner.accepted_hps(), 0)
        with patch("miner.time.monotonic", return_value=160):
            self.assertEqual(miner.accepted_hps(), 200)
        with patch("miner.time.monotonic", return_value=220):
            await miner.stop()
        self.assertEqual(miner.snapshot()["accepted_hps"], 100)
        miner.reset()
        self.assertEqual(miner.accepted_work, 0)
        self.assertEqual(miner.accepted_hps(), 0)

    async def test_out_of_order_work_across_jobs(self):
        # Acknowledge one submission per job, newest first, including a duplicate reply.
        miner = Miner()
        first = (1 << 236) - 1
        second = (1 << 234) - 1
        done = asyncio.Event()

        async def pool(reader, writer):
            def send(**msg):
                writer.write((json.dumps(msg) + "\n").encode())

            try:
                await reader.readline()
                send(id=1, result=[[], "01020304", 8])
                await reader.readline()
                send(id=2, result=True)
                ids = []
                for job, target in [("a", first), ("b", second)]:
                    send(method="mining.set_target", params=[f"{target:064x}"])
                    send(method="mining.notify", params=[job, *JOB[1:]])
                    while True:
                        msg = json.loads(await reader.readline())
                        if msg["params"][1] == job:
                            ids.append(msg["id"])
                            break
                for i in (ids[1], ids[1], ids[0]):
                    send(id=i, result=True)
                await reader.read()
            finally:
                writer.close()
                done.set()

        async with await asyncio.start_server(pool, "127.0.0.1", 0) as server:
            addr = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
            miner.start("sha3-256t", addr, "wallet.rig", "x", "0")
            try:
                async def received():
                    while miner.accepted < 2:
                        await asyncio.sleep(0.01)
                await asyncio.wait_for(received(), 10)
                self.assertEqual(miner.accepted, 2)
                self.assertEqual(miner.accepted_work, (1 << 20) + (1 << 22))
                self.assertEqual(miner.accepted_window()[1], 2)
            finally:
                await miner.stop()
                await asyncio.wait_for(done.wait(), 2)

    def test_rolling_rate(self):
        meter = RollingRate()
        self.assertEqual(meter.add(0, 1, 100), 100)
        self.assertEqual(meter.add(1, 1.5, 200), 100)
        self.assertEqual(meter.add(1.5, 2, 0), 150)
        for t in range(2, 62):
            meter.add(t, t + 1, 500)
        self.assertEqual(meter.value, 500)
        self.assertEqual(meter.add(62, 122, 0), 0)

    def test_bc3_reference_batches(self):
        # SHA-256 of all 64 BC3 proofs in nonce order from the v0.1.5 kernel.
        vectors = [
            (bytes(range(76)), 0, "75f15ab911f1728743428e41135f2fa5bf9034cc932c8f3b1f566a63c1036698"),
            (b"\xff" * 76, 2**32 - 64, "ca27594e4ef772dc6cec14f3f8416f68f61ca6ac2c24c63e2c715dc312b05e64"),
        ]
        for header, start, expected in vectors:
            result = cuda.scan(0, True, header + start.to_bytes(4, "little"), b"\xff" * 32, 64)
            self.assertEqual(result.count, 64)
            proofs = dict(zip(result.nonce, map(bytes, result.proofs)))
            self.assertEqual(sorted(proofs), list(range(start, start + 64)))
            ordered = b"".join(proofs[n] for n in sorted(proofs))
            self.assertEqual(hashlib.sha256(ordered).hexdigest(), expected)
            for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 63):
                first = start + 64 - n
                tail = cuda.scan(0, True, header + first.to_bytes(4, "little"), b"\xff" * 32, n)
                self.assertEqual(tail.count, n)
                self.assertEqual(dict(zip(tail.nonce[:n], map(bytes, tail.proofs[:n]))),
                                 {i: proofs[i] for i in range(first, first + n)})

    def test_bc3_partial_block(self):
        # Cross the 2048-candidate sm_120 block boundary with one extra nonce.
        header = bytes(range(76))
        start = 2**32 - 2049
        target = ((1 << 250) - 1).to_bytes(32, "little")

        def scan_range(offset, n):
            msg = header + (start + offset).to_bytes(4, "little")
            result = cuda.scan(0, True, msg, target, n)
            self.assertLessEqual(result.count, 64)
            hits = dict(zip(result.nonce[:result.count], map(bytes, result.proofs[:result.count])))
            self.assertEqual(len(hits), result.count)
            return hits

        hits = scan_range(0, 2049)
        self.assertEqual(hits, {**scan_range(0, 1025), **scan_range(1025, 1024)})
        self.assertTrue(hits)
        full = cuda.scan(0, True, header + start.to_bytes(4, "little"), b"\xff" * 32, 2049)
        self.assertEqual(full.count, 2049)

    def test_bc3_chunk_boundary(self):
        # Include a one-candidate tail and check that the first sample survives.
        n = 348160 + 1
        header = bytes(range(76))
        start = 2**32 - n
        msg = header + start.to_bytes(4, "little")
        result = cuda.scan(0, True, msg, b"\xff" * 32, n)
        self.assertEqual(result.count, n)
        first = cuda.scan(0, True, msg, bytes(32), 1)
        self.assertEqual(bytes(result.sample), bytes(first.sample))
        target = ((1 << 242) - 1).to_bytes(32, "little")
        def hits(offset, count):
            msg = header + (start + offset).to_bytes(4, "little")
            answer = cuda.scan(0, True, msg, target, count)
            self.assertLessEqual(answer.count, 64)
            return sorted(zip(answer.nonce[:answer.count], map(bytes, answer.proofs[:answer.count])))
        self.assertEqual(hits(0, n), hits(0, 170000) + hits(170000, n - 170000))

    def test_network_target_and_proofs(self):
        self.assertEqual(block_target("1d00ffff"), DIFF1)
        self.assertEqual(block_target("1c1c9b34"), 0x1C9B34 << 200)
        with self.assertRaises(ValueError):
            block_target("1d80ffff")
        for bc in (True, False):
            answer = cuda.scan(0, bc, bytes(80), bytes([255]) * 32, 3)
            self.assertEqual(answer.count, 3)
            for index, nonce in enumerate(answer.nonce[:3]):
                sample = cuda.scan(0, bc, bytes(76) + nonce.to_bytes(4, "little"), bytes(32), 1)
                self.assertEqual(bytes(answer.proofs[index]), bytes(sample.sample))

    async def test_lifetime_blocks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "counter.sqlite3"
            miner = Miner(path)
            empty = {"bc3hash": 0, "sha3-256t": 0}
            self.assertEqual(miner.block_counts, empty)
            proof = bytes(range(32))
            db = sqlite3.connect(path)
            with db:
                db.execute("CREATE TABLE blocks (proof BLOB PRIMARY KEY)")
                db.execute("INSERT INTO blocks VALUES (?)", (proof,))
            db.close()
            self.assertEqual(miner.store.counts(), (empty, 1))
            for _ in range(2):
                counts, legacy = miner.store.counts("bc3hash", proof)
                self.assertEqual(counts, {"bc3hash": 1, "sha3-256t": 0})
                self.assertEqual(legacy, 1)
            miner.store.counts("sha3-256t", proof)
            self.assertEqual(Miner(path).block_counts, {"bc3hash": 1, "sha3-256t": 1})

    def test_falconlink(self):
        # Fixture generated with FalconLink-Gateway 0.14.3 ClassicJob.notify/proof.
        job = [
            "4",
            "03020100070605040b0a09080f0e0d0c13121110171615141b1a19181f1e1d1c",
            "616263",
            "78797a",
            [bytes(range(32)).hex()],
            "20000000",
            "1d00ffff",
            "6553f100",
            True,
        ]
        header = prefix(job, bytes(range(12)).hex()) + bytes.fromhex("01234567")
        sample = cuda.scan(0, False, header, bytes(32), 1).sample
        self.assertEqual(
            bytes(sample).hex(), "ebfd66fb47cb124da94222f247a6b646c7f6bb3777b8457d58c3015bea7e65e6"
        )

    def test_config(self):
        self.assertEqual(endpoint("stratum+tls://[::1]:42"), ("::1", 42, True))
        self.assertEqual(int.from_bytes(difficulty("0.5"), "little"), DIFF1 * 2)
        for url in ("https://pool.codefalcon.dev", "stratum2+tcp://host:50", "host:0"):
            with self.assertRaises(ValueError):
                endpoint(url)
        miner = Miner()
        for algo, devices in [("unsupported", "0"), ("bc3hash", "-1"), ("sha3-256t", "0,0")]:
            with self.assertRaises(ValueError):
                miner.start(algo, "", "account", "x", devices)

    def test_target(self):
        header = bytes(range(80))
        h = header
        for _ in range(3):
            h = hashlib.sha3_256(h).digest()
        lower = (int.from_bytes(h, "little") - 1).to_bytes(32, "little")
        self.assertEqual(cuda.scan(0, False, header, lower, 1).count, 0)
        self.assertEqual(cuda.scan(0, False, header, h, 1).count, 1)

    async def test_bc3_gateway_reissued_job(self):
        # Gateway v0.16 can send a job before authorization and reissue it
        # with a fixed local difficulty but an unchanged upstream exponent.
        miner = Miner()
        seen = asyncio.get_running_loop().create_future()

        async def gateway(reader, writer):
            try:
                await reader.readline()
                def send(**msg):
                    writer.write((json.dumps(msg) + "\n").encode())

                send(id=1, result=[[], "01020304", 8])
                send(method="mining.set_difficulty", params=[0.0008])
                send(method="mining.notify", params=JOB)
                auth = json.loads(await reader.readline())
                seen.set_result(auth["params"])
                send(id=2, result=True)
                send(method="mining.set_difficulty", params=[0.01])
                send(method="mining.notify", params=JOB)
                await reader.read()
            finally:
                writer.close()

        async with await asyncio.start_server(gateway, "127.0.0.1", 0) as server:
            addr = "127.0.0.1:" + str(server.sockets[0].getsockname()[1])
            with patch("cuda.scan", wraps=cuda.scan) as scan:
                miner.start("bc3hash", addr, "wallet.rig", "d=0.01", "0", falconlink=True)
                try:
                    self.assertEqual(await asyncio.wait_for(seen, 3), ["wallet.rig", "d=0.01"])
                    expected = (DIFF1 * 100 - 1).to_bytes(32, "little")
                    for _ in range(500):
                        if scan.called and scan.call_args.args[3] == expected:
                            break
                        await asyncio.sleep(0.01)
                    self.assertTrue(miner.snapshot()["falconlink"])
                    self.assertTrue(scan.call_args.args[1])
                    self.assertEqual(scan.call_args.args[3], expected)
                finally:
                    await miner.stop()

    async def exercise(self, bc, blocks=False):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "test.sqlite3"
        miner = Miner(path)
        job_params = JOB.copy()
        if blocks:
            job_params[6] = "2100ffff"
        ready = asyncio.get_running_loop().create_future()
        target = (1 << (246 if bc else 236)) - 1
        shares = set()

        async def pool(reader, writer):
            def send(**msg):
                writer.write((json.dumps(msg) + "\n").encode())

            try:
                sub = json.loads(await reader.readline())
                self.assertEqual(sub["method"], "mining.subscribe")
                self.assertEqual(sub["params"], [f"FalconMiner-v{VERSION}"])
                send(id=1, result=[[], "01020304", 8])
                send(method="mining.set_target", params=[f"{target:064x}"])
                send(method="mining.notify", params=job_params)
                auth = json.loads(await reader.readline())
                self.assertEqual(auth["params"], ["wallet.rig", "x"])
                send(id=2, result=True)
                while line := await reader.readline():
                    msg = json.loads(line)
                    self.assertEqual(msg["method"], "mining.submit")
                    user, job, extra, clock, nonce = msg["params"]
                    self.assertEqual((user, job, clock, len(extra)), ("wallet.rig", "7", JOB[7], 16))
                    self.assertNotIn((extra, nonce), shares)
                    shares.add((extra, nonce))
                    if not bc:
                        data = prefix(job_params, "01020304" + extra) + bytes.fromhex(nonce)[::-1]
                        for _ in range(3):
                            data = hashlib.sha3_256(data).digest()
                        self.assertLessEqual(
                            int.from_bytes(data, "little"), max(target, block_target(job_params[6]))
                        )
                    if len(shares) == 1:
                        # A pending job retains its original target until the next notify.
                        send(method="mining.set_difficulty", params=[2])
                    send(id=msg["id"], result=len(shares) != 1)
                    if len(shares) >= 2 and not ready.done():
                        ready.set_result(True)
                        if blocks:
                            await reader.read()
                            break
            except (AssertionError, OSError, ValueError, LookupError, TypeError) as exc:
                if not ready.done():
                    ready.set_exception(exc)
            finally:
                writer.close()

        async with await asyncio.start_server(pool, "127.0.0.1", 0) as server:
            addr = "127.0.0.1:" + str(server.sockets[0].getsockname()[1])
            miner.start(
                "bc3hash" if bc else "sha3-256t", addr, "wallet.rig", "x", "0" if bc or blocks else "all"
            )
            try:
                await asyncio.wait_for(ready, 15)
                for _ in range(150):
                    if miner.accepted and all(miner.rates[i] for i in miner.selected):
                        break
                    await asyncio.sleep(0.02)
                self.assertTrue(miner.accepted)
                self.assertEqual(miner.accepted_work, miner.accepted * ((1 << 256) / (target + 1)))
                self.assertGreater(miner.snapshot()["accepted_hps"], 0)
                self.assertEqual(miner.rejected, 1)
                self.assertEqual(sum(a for a, _ in miner.batch_shares.values()), miner.accepted)
                self.assertEqual(sum(r for _, r in miner.batch_shares.values()), miner.rejected)
                self.assertTrue(all(miner.rates[i] for i in miner.selected))
            finally:
                await miner.stop()
            self.assertFalse(miner.snapshot()["running"])
            self.assertEqual(Miner(path).block_counts, {"bc3hash": 0, "sha3-256t": int(blocks)})
            if blocks:
                self.assertTrue(any("FJAR block found" in e for e in miner.events))

    async def test_rejected_block_not_counted(self):
        await self.exercise(False, blocks=True)

    async def test_disconnect_during_submit(self):
        async def pool(reader, writer):
            await reader.readline()
            for message in (
                {"id": 1, "result": [[], "01020304", 8]},
                {"method": "mining.set_target", "params": ["ff" * 32]},
                {"method": "mining.notify", "params": JOB},
                {"id": 2, "result": True},
            ):
                writer.write((json.dumps(message) + "\n").encode())
            await reader.readline()
            await reader.readline()
            writer.close()

        async with await asyncio.start_server(pool, "127.0.0.1", 0) as server:
            miner = Miner()
            miner.start(
                "bc3hash", f"127.0.0.1:{server.sockets[0].getsockname()[1]}", "wallet.rig", "x", "0"
            )
            try:
                for _ in range(150):
                    if miner.state == "Reconnecting":
                        break
                    await asyncio.sleep(0.02)
                self.assertEqual(miner.state, "Reconnecting")
                self.assertTrue(any("unanswered" in entry for entry in miner.events))
                self.assertEqual(miner.accepted + miner.rejected, 0)
                self.assertEqual(miner.accepted_work, 0)
            finally:
                await miner.stop()

    async def test_fjar_all(self):
        await self.exercise(False)

    async def test_bc3_one(self):
        await self.exercise(True)
