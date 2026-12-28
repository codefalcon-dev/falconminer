"""FalconMiner desktop and command-line entry point."""

import argparse
import asyncio
import os
import sys

from miner import GATEWAY, POOLS, Miner
from version import NAME


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="FalconMiner / NVIDIA CUDA")
    parser.add_argument("--version", action="version", version=NAME)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("-a", "--algo", choices=POOLS, type=str.lower)
    parser.add_argument("-o", "--url", help="Stratum V1 endpoint (default: CodeFalcon)")
    parser.add_argument("-u", "--user", help="wallet.worker or pool username; starts mining")
    parser.add_argument("-p", "--password", default=os.getenv("FALCON_PASSWORD", "x"))
    parser.add_argument("--devices", help="all, 0 or 0,2")
    parser.add_argument("--falconlink", action="store_true", help="FJAR via gateway; override with -o")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="Open the desktop miner (Windows default)")
    mode.add_argument("--headless", dest="gui", action="store_false", help="CLI only (Linux default)")
    parser.set_defaults(gui=sys.platform == "win32")
    args = parser.parse_args(argv)
    if not args.gui or args.user or args.falconlink or args.url:
        args.algo = args.algo or "sha3-256t"
    if not args.gui or args.user:
        args.devices = args.devices or "all"
    if args.falconlink and args.algo != "sha3-256t":
        parser.error("FalconLink-Gateway supports FJAR, not BC3Hash")
    if not (args.gui or args.user or args.list_devices or args.self_test):
        parser.error("Use -u WALLET.worker for CLI mining or --gui for the desktop app")
    return args


async def cli(miner, args):
    miner.start(
        args.algo,
        args.url or (GATEWAY if args.falconlink else ""),
        args.user,
        args.password,
        args.devices,
    )
    try:
        while not miner.task.done():
            done, _ = await asyncio.wait([miner.task], timeout=5)
            if not done:
                miner.update_rates()
                print(
                    " | ".join(f"GPU {i}: {miner.rates[i]:,.1f} H/s" for i in miner.selected),
                    f" | 60s avg | {miner.accepted} accepted / {miner.rejected} rejected"
                    f" | lifetime blocks: {miner.blocks if miner.blocks is not None else '--'}",
                    flush=True,
                )
        await miner.task
        raise SystemExit(1)
    finally:
        await miner.stop()


def main():
    args = parse_args()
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
