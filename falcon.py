"""FalconMiner desktop and command-line entry point."""

import argparse
import asyncio
import os
import sys
import time

from miner import BatchTuner, POOLS, TICKERS, Miner
from version import NAME


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="FalconMiner / NVIDIA CUDA")
    parser.add_argument("--version", action="version", version=NAME)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Run offline CUDA auto-tuning")
    parser.add_argument("-a", "--algo", choices=POOLS, type=str.lower)
    parser.add_argument("-o", "--url", help="Stratum V1 endpoint (default: CodeFalcon)")
    parser.add_argument("-u", "--user", help="wallet.worker or pool username; starts mining")
    parser.add_argument("-p", "--password", default=os.getenv("FALCON_PASSWORD", "x"))
    parser.add_argument("--devices", help="all, 0 or 0,2")
    parser.add_argument(
        "--falconlink", action="store_true",
        help="BC3 or FJAR via gateway (127.0.0.1:3333; override with -o). Select TIDES/Surge there.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="Open the desktop miner (Windows default)")
    mode.add_argument("--headless", dest="gui", action="store_false", help="CLI only (Linux default)")
    parser.set_defaults(gui=sys.platform == "win32")
    args = parser.parse_args(argv)
    if not args.gui or args.user or args.falconlink or args.url:
        args.algo = args.algo or "sha3-256t"
    if not args.gui or args.user:
        args.devices = args.devices or "all"
    if args.benchmark:
        if args.user or args.url or args.falconlink or args.list_devices or args.self_test:
            parser.error("--benchmark runs offline; use only -a and --devices")
        args.gui = False
        args.devices = args.devices or "all"
        args.algo = args.algo or "sha3-256t"
    if not (args.gui or args.user or args.list_devices or args.self_test or args.benchmark):
        parser.error("Use -u WALLET.worker for CLI mining or --gui for the desktop app")
    return args


async def cli(miner, args):
    miner.start(
        args.algo,
        args.url or "",
        args.user,
        args.password,
        args.devices,
        falconlink=args.falconlink,
    )
    source = "gateway " if args.falconlink else ""
    try:
        while not miner.task.done():
            done, _ = await asyncio.wait([miner.task], timeout=5)
            if not done:
                miner.update_rates()
                recent, count, seconds = miner.accepted_window()
                print(
                    " | ".join(f"GPU {i}: {miner.rates[i]:,.1f} H/s" for i in miner.selected),
                    f" | 60s avg | {miner.accepted} accepted / {miner.rejected} rejected"
                    f" | {source}accepted work (session est.): {miner.accepted_hps():,.1f} H/s"
                    f" | rig (60s): {sum(miner.rates):,.1f} H/s"
                    f" | {source}accepted work ({int(seconds)}s, {count} shares): {recent:,.1f} H/s"
                    f" | {TICKERS[miner.algo]} lifetime blocks: {miner.blocks if miner.blocks is not None else '--'}",
                    flush=True,
                )
        await miner.task
        raise SystemExit(1)
    finally:
        await miner.stop()


def benchmark(args):
    import cuda

    names = cuda.devices()
    ids = range(len(names)) if args.devices == "all" else list(map(int, args.devices.split(",")))
    if any(i not in range(len(names)) for i in ids):
        raise ValueError("Invalid GPU selection")
    for i in ids:
        print(f"{NAME} / {names[i]} / {args.algo} / offline", flush=True)
        cuda.selftest(i)
        bc = args.algo == "bc3hash"
        tuner = BatchTuner.for_device(bc, names[i], i)
        pos = 0
        while not tuner.locked:
            n = tuner.batch
            header = bytes(72) + pos.to_bytes(4, "little") + bytes(4)
            start = time.perf_counter()
            cuda.scan(i, bc, header, bytes(32), n)
            end = time.perf_counter()
            report = tuner.observe(n, end - start, end, 1 << 26)
            if report:
                print(report, flush=True)
            pos += 1


def main():
    if sys.platform == "win32" and sys.stdout is None and len(sys.argv) > 1:
        # The packaged GUI has no console. Reuse the invoking terminal for CLI runs.
        import ctypes

        if ctypes.windll.kernel32.AttachConsole(-1):
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = sys.stdout
    args = parse_args()
    if args.benchmark:
        return benchmark(args)
    if args.gui and not (args.list_devices or args.self_test):
        try:
            from desktop import launch
        except ImportError as error:
            raise SystemExit(f"Desktop mode requires Tk (python3-tk): {error}")
        launch(args)
        return
    import cuda

    miner = Miner()
    print(NAME)
    for i, name in enumerate(miner.names):
        print(f"[{i}] {name}")
        if args.self_test:
            cuda.selftest(i)
    if not (args.list_devices or args.self_test):
        asyncio.run(cli(miner, args))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error))
