"""Desktop smoke tests; CLI-only installations need no Tk."""

import contextlib
import io
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from falcon import parse_args


class ModeTests(unittest.TestCase):
    def test_falconlink_cli(self):
        opts = ["--headless", "--falconlink", "-u", "wallet.rig"]
        self.assertEqual(parse_args(opts).algo, "sha3-256t")
        args = parse_args(opts + ["-a", "bc3hash", "-o", "localhost:3344", "-p", "d=0.01"])
        self.assertTrue(args.falconlink)
        self.assertEqual((args.algo, args.url, args.password), ("bc3hash", "localhost:3344", "d=0.01"))

    def test_defaults(self):
        with patch.object(sys, "platform", "linux"):
            self.assertFalse(parse_args(["-u", "wallet.rig"]).gui)
            self.assertTrue(parse_args(["--gui"]).gui)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args([])
        with patch.object(sys, "platform", "win32"):
            self.assertTrue(parse_args([]).gui)
            self.assertFalse(parse_args(["--headless", "-u", "wallet.rig"]).gui)


class WindowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "blocks.sqlite3"

    def open_app(self, *args):
        try:
            import tkinter as tk

            from desktop import Desktop
            from miner import Miner
        except ImportError:
            self.skipTest("Tk not installed")
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("No desktop display")
        root.withdraw()
        app = Desktop(root, Miner(self.path), parse_args(["--gui", *args]))
        self.addCleanup(self.shutdown, app)
        return app

    def shutdown(self, app):
        if not app.closing:
            app.close()
            app.root.mainloop()

    def test_coin_blocks(self):
        app = self.open_app()
        app.miner.block_counts = {"bc3hash": 2, "sha3-256t": 5}
        snapshot = app.miner.snapshot()
        for ticker, expected in [("BC3", "2"), ("FJAR", "5"), ("BC3", "2")]:
            app.algo_buttons[ticker].invoke()
            self.assertIn(ticker, app.block_title["text"])
            self.assertEqual(str(app.values[3]["text"]), expected)
            app.render(snapshot)
            self.assertEqual(str(app.values[3]["text"]), expected)

    def test_bc3_gateway_profile(self):
        app = self.open_app("-a", "bc3hash", "--falconlink")
        from desktop import LINK
        from miner import GATEWAY

        self.assertIn(LINK, app.connection["values"])
        self.assertEqual(app.url.get(), GATEWAY)
        self.assertIn("BC3", app.hint["text"])
        app.url.set("stratum+tcp://localhost:3344")
        app.algo_buttons["FJAR"].invoke()
        app.mode.set(LINK)
        app.change_route()
        self.assertEqual(app.url.get(), GATEWAY)
        self.shutdown(app)
        app = self.open_app("-a", "bc3hash")
        self.assertEqual(app.mode.get(), LINK)
        self.assertEqual(app.url.get(), "stratum+tcp://localhost:3344")

    def test_profiles(self):
        app = self.open_app()
        from desktop import CUSTOM

        def switch(ticker):
            app.algo_buttons[ticker].invoke()

        self.assertEqual(app.password_entry.cget("show"), "")
        for ticker in ("FJAR", "BC3"):
            self.assertEqual(app.algo_buttons[ticker]["text"], ticker)
            self.assertTrue(app.algo_buttons[ticker]["image"])

        app.user.set("first.rig")
        app.password.set("not-for-disk")
        app.save_button.invoke()
        app.user.set("second.rig")
        app.mode.set(CUSTOM)
        app.change_route()
        app.url.set("stratum+tcp://example.org:1111")
        for i, (_, checked) in enumerate(app.checks):
            checked.set(i == 0)
        switch("BC3")
        self.assertEqual(app.user.get(), "")
        self.assertNotIn("first.rig", app.wallet["values"])
        app.user.set("third.rig")
        app.select_all()
        switch("FJAR")
        self.assertEqual(app.password.get(), "not-for-disk")
        self.assertEqual(app.user.get(), "second.rig")
        self.assertEqual(app.url.get(), "stratum+tcp://example.org:1111")
        self.assertEqual(app.wallet["values"], ("second.rig", "first.rig"))
        self.assertEqual(sum(v.get() for _, v in app.checks), 1)
        app.wallet.current(1)
        app.forget_button.invoke()
        switch("BC3")
        self.assertTrue(all(v.get() for _, v in app.checks))
        self.shutdown(app)
        data = self.path.with_name("settings.json").read_text()
        self.assertNotIn("not-for-disk", data)
        self.assertNotIn("first.rig", data)
        app = self.open_app()
        self.assertEqual(app.current_algo, "bc3hash")
        self.assertEqual(app.user.get(), "third.rig")
        self.assertIsNone(app.miner.task)
        switch("FJAR")
        self.assertEqual(app.wallet["values"], ("second.rig",))
        self.assertEqual(sum(v.get() for _, v in app.checks), 1)

    def test_controls_and_shutdown(self):
        app = self.open_app("--devices", "0")
        root = app.root
        from desktop import CUSTOM, DIRECT, LINK
        from miner import GATEWAY, POOLS

        def wait_for(predicate):
            deadline = time.monotonic() + 5
            while not predicate():
                root.update()
                time.sleep(0.02)
                self.assertLess(time.monotonic(), deadline)

        try:
            self.assertFalse(app.running)
            self.assertEqual(sum(var.get() for _, var in app.checks), 1)
            app.mode.set(LINK)
            app.change_route()
            self.assertEqual(app.url.get(), GATEWAY)
            app.algo_buttons["BC3"].invoke()
            self.assertEqual(app.mode.get(), DIRECT)
            self.assertEqual(app.url.get(), POOLS["bc3hash"])
            app.mode.set(CUSTOM)
            app.change_route()
            app.url.set("127.0.0.1:1")
            app.user.set("wallet.rig")
            coin = app.algo_buttons["BC3"]
            self.assertTrue(coin.instate(["selected", "!disabled"]))
            app.action.invoke()
            wait_for(lambda: app.running)
            self.assertTrue(coin.instate(["selected", "disabled"]))
            for choice in app.algo_buttons.values():
                image = str(choice.icon)
                spec = tuple(map(str, root.tk.splitlist(choice["image"])))
                self.assertEqual(spec, (image, "disabled", image))
            app.algo_buttons["FJAR"].invoke()
            self.assertEqual(app.current_algo, "bc3hash")
            self.assertEqual(app.miner.selected, [0])
            app.action.invoke()
            wait_for(lambda: not app.running)
            self.assertTrue(coin.instate(["selected", "!disabled"]))
            app.all.invoke()
            self.assertTrue(all(var.get() for _, var in app.checks))
        finally:
            self.shutdown(app)
        self.assertTrue(app.loop.is_closed())
