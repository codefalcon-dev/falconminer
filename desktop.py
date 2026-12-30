"""Native Tk window. The miner owns a separate asyncio loop, never the UI thread."""

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cuda
from miner import GATEWAY, POOLS, TICKERS, Miner, endpoint
from version import NAME, VERSION

DARK, PANEL, FIELD, LINE = "#050d15", "#0c1b28", "#07131e", "#203b4c"
WHITE, MUTED, CYAN, GREEN, AMBER = "#edf8ff", "#94afc2", "#51f5ff", "#57efb9", "#ffb36b"
FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
MONO = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"
ASSETS = Path(__file__).with_name("static")
DIRECT, LINK, CUSTOM = "CodeFalcon Pool", "FalconLink-Gateway", "Custom Stratum"
ALGOS = {ticker: algo for algo, ticker in TICKERS.items()}


class Profiles:
    """Per-user desktop state, never bundled with the application."""

    def __init__(self, path):
        self.path = path
        self.active = "sha3-256t"
        self.data = {}
        self.error = None
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("active") in POOLS:
                self.active = saved["active"]
            for algo in POOLS:
                profile = saved.get(algo, {})
                if not isinstance(profile, dict):
                    raise TypeError
                for field in ("addresses", "devices"):
                    values = profile.get(field, [])
                    if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
                        raise TypeError
                for field in ("user", "mode", "custom", "gateway"):
                    if not isinstance(profile.get(field, ""), str):
                        raise TypeError
                self.data[algo] = profile
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError):
            self.error = "Cannot read settings. Existing file left unchanged."

    def save(self):
        if self.error:
            raise OSError(self.error)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = json.dumps({"active": self.active, **self.data}, indent=2)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as temp:
            name = Path(temp.name)
        try:
            name.write_text(data, encoding="utf-8")
            os.replace(name, self.path)
        finally:
            name.unlink(missing_ok=True)


def rate(value):
    for unit in ("H/s", "kH/s", "MH/s", "GH/s", "TH/s"):
        if value < 1000 or unit == "TH/s":
            return f"{value:.2f} {unit}" if value else "0 H/s"
        value /= 1000


def label(parent, text, size=13, color=WHITE, bold=False, **opts):
    return tk.Label(
        parent,
        text=text,
        fg=color,
        bg=parent["bg"],
        bd=0,
        padx=0,
        pady=0,
        font=(FONT, -size, "bold" if bold else "normal"),
        anchor="w",
        **opts,
    )


def panel(parent):
    return tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=LINE, padx=16, pady=12)


def button(parent, text, command, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=(FONT, -14, "bold"),
        bg=CYAN if primary else LINE,
        fg=DARK if primary else CYAN,
        activebackground="#a1faff",
        activeforeground=DARK,
        cursor="hand2",
        bd=0,
        highlightthickness=0,
        relief="flat",
        padx=15,
        pady=7,
    )


class Desktop:
    def __init__(self, root, miner, args):
        self.root, self.miner = root, miner
        self.profiles = Profiles(miner.store.path.with_name("settings.json"))
        self.device_keys = cuda.device_keys(miner.names)
        self.current_algo = args.algo or self.profiles.active
        self.passwords = {}
        self.initial_password = args.password
        self.initial_devices = args.devices or "all"
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.run_loop, name="FalconMiner")
        self.closing = self.running = False
        self.operation = self.polling = None
        self.history = []
        self.controls, self.checks, self.rates = [], [], []
        self.last_log = None
        root.title(NAME + "    /    CodeFalcon")
        root.configure(bg=DARK)
        root.minsize(880, 640)
        root.geometry(f"1060x{min(780, max(640, root.winfo_screenheight() - 90))}")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        self.icon = tk.PhotoImage(master=root, file=str(ASSETS / "codefalcon.png"))
        root.iconphoto(True, self.icon)
        self.theme()
        self.header()
        self.stats()
        body = tk.Frame(root, bg=DARK)
        body.grid(row=2, column=0, sticky="nsew", padx=19, pady=(0, 16))
        body.columnconfigure(0, weight=9, uniform="columns")
        body.columnconfigure(1, weight=11, uniform="columns")
        body.rowconfigure(0, weight=1)
        left = panel(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.settings(left, args)
        right = tk.Frame(body, bg=DARK)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.monitor(right, args)
        self.restore_profile(args)
        if self.profiles.error:
            self.hint.configure(text=self.profiles.error, fg=AMBER)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.thread.start()
        if args.user:
            self.toggle()
        self.refresh()

    def run_loop(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.run_until_complete(self.loop.shutdown_default_executor())
            self.loop.close()

    def theme(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        # Keep logo pixels intact: classic Tk buttons stipple disabled images.
        style.configure(
            "Coin.TButton", font=(FONT, -14, "bold"), background="#000000",
            padding=(8, 4), borderwidth=2, relief="raised", anchor="center",
        )
        border = [("selected", CYAN), ("!disabled", "active", MUTED), ("", LINE)]
        style.map(
            "Coin.TButton",
            background=[("", "#000000")],
            foreground=[("selected", CYAN), ("disabled", MUTED), ("", WHITE)],
            bordercolor=border, lightcolor=border, darkcolor=border,
        )
        style.configure(
            "TCombobox",
            fieldbackground=FIELD,
            background=LINE,
            foreground=WHITE,
            arrowcolor=CYAN,
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
            padding=6,
            insertcolor=CYAN,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", FIELD), ("disabled", PANEL)],
            foreground=[("disabled", MUTED), ("readonly", WHITE)],
            selectbackground=[("readonly", FIELD)],
            selectforeground=[("readonly", WHITE)],
        )
        style.configure("Vertical.TScrollbar", background=LINE, troughcolor=FIELD, arrowcolor=MUTED)
        for name, value in (
            ("background", FIELD),
            ("foreground", WHITE),
            ("selectBackground", CYAN),
            ("selectForeground", DARK),
        ):
            self.root.option_add("*TCombobox*Listbox." + name, value)

    def header(self):
        top = tk.Canvas(self.root, height=90, bg="#06111b", highlightthickness=0)
        top.grid(row=0, column=0, sticky="ew")
        try:
            from PIL import Image, ImageTk

            # Blend the banner into the header instead of displaying a hard-edged tile.
            with Image.open(ASSETS / "falcon-night.webp") as picture:
                picture.thumbnail((570, 260))
                width, height = picture.size
                alpha = Image.new("L", (width, 1))
                alpha.putdata(
                    [int(255 * min(1, x / 185, (width - x - 1) / 112) ** 2) for x in range(width)]
                )
                backdrop = Image.new("RGB", picture.size, top["bg"])
                backdrop.paste(picture, mask=alpha.resize((width, height)))
                self.art = ImageTk.PhotoImage(backdrop, master=self.root)
            art = top.create_image(0, -38, anchor="ne", image=self.art)
            top.bind("<Configure>", lambda e: top.coords(art, e.width - 123, -38))
        except (ImportError, OSError):
            pass  # Optional artwork; the Linux window only requires Tk.
        self.logo = self.icon.subsample(3)
        top.create_image(18, 15, anchor="nw", image=self.logo)
        x = top.create_text(88, 34, anchor="w", text="Falcon", font=(FONT, -32, "bold"), fill=WHITE)
        top.create_text(
            top.bbox(x)[2] - 2, 34, anchor="w", text="Miner", font=(FONT, -32, "bold"), fill=CYAN
        )
        top.create_text(
            90,
            65,
            anchor="w",
            text=f"CODEFALCON   /   CUDA   /   v{VERSION}",
            font=(MONO, -12, "bold"),
            fill=MUTED,
        )
        self.status = label(self.root, "Ready", 14, CYAN, True)
        self.status.configure(bg="#06111b")
        self.status.place(relx=1, x=-24, y=44, anchor="e")

    def stats(self):
        bar = tk.Frame(self.root, bg=DARK)
        bar.grid(row=1, column=0, sticky="ew", padx=19, pady=12)
        self.values = []
        for i, (name, color) in enumerate(
            zip(
                (
                    "HASHRATE  /  60 S",
                    "ACCEPTED",
                    "REJECTED",
                    "BLOCKS",
                    "RESPONSE",
                    "UPTIME",
                ),
                (CYAN, GREEN, AMBER, "#f5d382", WHITE, WHITE),
            )
        ):
            bar.columnconfigure(i, weight=(16, 10, 10, 13, 10, 11)[i], uniform="stats")
            box = panel(bar)
            box.configure(padx=10)
            box.grid(row=0, column=i, sticky="ew", padx=(0 if not i else 4, 0 if i == 5 else 4))
            title = label(box, name, 11, MUTED, True)
            title.pack(fill="x")
            if name == "BLOCKS":
                self.block_title = title
            elif name == "ACCEPTED":
                self.accepted_title = title
            val = label(box, "--", 20, color, True)
            val.pack(fill="x", pady=(3, 0))
            self.values.append(val)

    def settings(self, parent, args):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(12, weight=1)
        label(parent, "Mining settings", 19, WHITE, True).grid(row=0, sticky="w")

        def field(row, title, value, options=None, editable=False):
            label(parent, title, 12, MUTED, True).grid(row=row, sticky="w", pady=(8, 3))
            var = tk.StringVar(master=self.root, value=value)
            if options is not None:
                widget = ttk.Combobox(
                    parent,
                    textvariable=var,
                    values=options,
                    state="normal" if editable else "readonly",
                    font=(FONT, -14),
                    width=12,
                )
                if not editable:
                    widget.bind("<<ComboboxSelected>>", self.change_route)
            else:
                widget = tk.Entry(
                    parent,
                    textvariable=var,
                    bg=FIELD,
                    fg=WHITE,
                    width=12,
                    insertbackground=CYAN,
                    disabledforeground=MUTED,
                    disabledbackground=FIELD,
                    readonlybackground=FIELD,
                    font=(MONO, -14),
                    bd=0,
                    highlightthickness=1,
                    highlightbackground=LINE,
                    highlightcolor=CYAN,
                )
            widget.grid(row=row + 1, sticky="ew", ipady=0 if options is not None else 6)
            self.controls.append(widget)
            return var, widget

        label(parent, "Algorithm", 12, MUTED, True).grid(row=1, sticky="w", pady=(8, 3))
        selector = tk.Frame(parent, bg=PANEL)
        selector.grid(row=2, sticky="ew")
        self.algo_buttons = {}
        for col, (ticker, algo) in enumerate(ALGOS.items()):
            selector.columnconfigure(col, weight=1, uniform="coins")
            choice = ttk.Button(
                selector, text=ticker, style="Coin.TButton", cursor="hand2",
                command=lambda value=algo: self.select_algo(value),
            )
            path = ASSETS / f"{ticker.lower()}.png"
            try:
                from PIL import Image, ImageTk
            except ImportError:
                icon = tk.PhotoImage(master=self.root, file=str(path))
                choice.icon = icon.subsample(max(1, round(icon.width() / 24)))
            else:
                with Image.open(path) as icon:
                    icon.thumbnail((24, 24), Image.LANCZOS)
                    choice.icon = ImageTk.PhotoImage(icon, master=self.root)
            choice.configure(image=(choice.icon, "disabled", choice.icon), compound="left")
            choice.grid(row=0, column=col, sticky="ew", padx=(0, 4) if not col else (4, 0))
            self.algo_buttons[ticker] = choice
            self.controls.append(choice)

        mode = LINK if args.falconlink else CUSTOM if args.url else DIRECT
        self.mode, self.connection = field(3, "Connection", mode, [DIRECT, LINK, CUSTOM])
        self.url, self.url_entry = field(5, "Stratum URL", "")
        self.user, self.wallet = field(7, "Wallet.worker or username", "", [], editable=True)
        self.wallet.bind("<Return>", lambda _: self.save_profile(show=True))
        tools = tk.Frame(parent, bg=PANEL)
        tools.grid(row=7, sticky="e", pady=(4, 1))
        self.save_button = button(tools, "Save", lambda: self.save_profile(show=True))
        self.forget_button = button(tools, "Forget", self.forget)
        for tool in (self.save_button, self.forget_button):
            tool.configure(font=(FONT, -12, "bold"), padx=9, pady=1)
            tool.pack(side="left", padx=(5, 0))
        self.password, self.password_entry = field(9, "Pool password", args.password)
        self.hint = label(parent, "", 12, MUTED, wraplength=335, justify="left")
        self.hint.grid(row=11, sticky="ew", pady=(7, 0))
        self.action = button(parent, "Start mining", self.toggle, True)
        self.action.grid(row=13, sticky="ew", pady=(5, 0))

    def restore_profile(self, args=None):
        profile = self.profiles.data.get(self.current_algo, {})
        self.urls = {LINK: profile.get("gateway", GATEWAY), CUSTOM: profile.get("custom", "")}
        mode = profile.get("mode", DIRECT)
        if args and (args.user or args.url or args.falconlink):
            mode = LINK if args.falconlink else CUSTOM if args.url else DIRECT
            if args.url:
                self.urls[mode] = args.url
        self.mode.set(mode)
        self.previous = None
        self.wallet.configure(values=profile.get("addresses", []))
        self.user.set(args.user if args and args.user else profile.get("user", ""))
        self.password.set(self.passwords.get(self.current_algo, self.initial_password if args else "x"))
        saved = profile.get("devices")
        for i, (_, checked) in enumerate(self.checks):
            if saved is None or (args and args.devices is not None):
                checked.set(self.initial_devices == "all" or str(i) in self.initial_devices.split(","))
            else:
                checked.set(self.device_keys[i] in saved)
        self.change_route()
        if saved and not any(var.get() for _, var in self.checks):
            self.hint.configure(text="Saved GPUs unavailable. Select a graphics card.", fg=AMBER)

    def save_profile(self, show=False, active=None):
        algo = self.current_algo
        profile = self.profiles.data.get(algo, {})
        user = self.user.get().strip()
        addresses = list(profile.get("addresses", []))
        if user:
            addresses = [user] + [item for item in addresses if item != user]
        self.wallet.configure(values=addresses)
        if self.previous in self.urls:
            self.urls[self.previous] = self.url.get().strip()
        self.passwords[algo] = self.password.get()
        selected = [self.device_keys[i] for i, (_, var) in enumerate(self.checks) if var.get()]
        # Keep selections for cards temporarily hidden from this process.
        selected += [key for key in profile.get("devices", []) if key not in self.device_keys]
        record = {"addresses": addresses, "user": user, "devices": selected, "mode": self.previous}
        for mode, field in ((CUSTOM, "custom"), (LINK, "gateway")):
            try:
                endpoint(self.urls[mode])
            except ValueError:
                continue  # Do not persist malformed URLs or embedded credentials.
            record[field] = self.urls[mode]
        self.profiles.data[algo] = record
        self.profiles.active = active or algo
        try:
            self.profiles.save()
        except OSError:
            self.hint.configure(text="Settings could not be saved.", fg=AMBER)
            return False
        if show:
            self.hint.configure(text="Profile saved locally. Password not saved.", fg=GREEN)
        return True

    def forget(self):
        profile = self.profiles.data.get(self.current_algo, {})
        user = self.user.get().strip()
        addresses = profile.get("addresses", [])
        if user not in addresses:
            self.hint.configure(text="Select a saved address to forget.", fg=AMBER)
            return
        addresses.remove(user)
        self.user.set(addresses[0] if addresses else "")
        if self.save_profile():
            self.hint.configure(text="Address removed from this profile.", fg=GREEN)

    def show_blocks(self):
        self.block_title.configure(text=f"{TICKERS[self.current_algo]}  /  BLOCKS")
        count = self.miner.block_counts[self.current_algo]
        self.values[3].configure(text=count if count is not None else "--")

    def select_algo(self, algo):
        if self.running or algo == self.current_algo:
            return
        self.save_profile(active=algo)
        self.current_algo = algo
        self.restore_profile()

    def change_route(self, event=None):
        algo = self.current_algo
        self.show_blocks()
        for ticker, choice in self.algo_buttons.items():
            selected = ALGOS[ticker] == algo
            choice.state(["selected" if selected else "!selected"])
        if self.previous in self.urls:
            self.urls[self.previous] = self.url.get()
        routes = [DIRECT, LINK, CUSTOM]
        self.connection.configure(values=routes)
        if self.mode.get() not in routes:
            self.mode.set(DIRECT)
        self.previous = mode = self.mode.get()
        self.url.set(POOLS[algo] if mode == DIRECT else self.urls[mode])
        self.url_entry.configure(state="readonly" if mode == DIRECT else "normal")
        self.hint.configure(
            fg=MUTED,
            text={
                LINK: f"{TICKERS[algo]}: use the gateway miner port and payout address. Choose TIDES or Surge on the gateway.",
                CUSTOM: "Stratum V1: stratum+tcp://host:port or stratum+ssl://host:port.",
                DIRECT: "Connect directly to CodeFalcon. Never enter a private key or seed phrase.",
            }[mode],
        )

    def monitor(self, parent, args):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=3)
        parent.rowconfigure(1, weight=2)
        parent.rowconfigure(2, weight=2)
        chart = panel(parent)
        chart.grid(row=0, column=0, sticky="nsew")
        self.peak = label(chart, "", 12, MUTED)
        self.peak.pack(side="top", anchor="e")
        label(chart, "60 s average  /  2 min", 14, WHITE, True).place(x=0, y=0)
        self.graph = tk.Canvas(chart, bg=PANEL, height=56, highlightthickness=0)
        self.graph.pack(fill="both", expand=True, pady=(10, 0))
        self.graph.bind("<Configure>", self.draw)
        cards = panel(parent)
        cards.grid(row=1, column=0, sticky="nsew", pady=10)
        cards.columnconfigure(0, weight=1)
        cards.rowconfigure(1, weight=1)
        label(cards, "Graphics cards", 16, WHITE, True).grid(row=0, column=0, sticky="w")
        self.all = button(cards, "Select all", self.select_all)
        self.all.configure(font=(FONT, -12, "bold"), pady=2, padx=8)
        self.all.grid(row=0, column=0, sticky="e")
        view = tk.Canvas(cards, bg=PANEL, height=62, highlightthickness=0)
        view.grid(row=1, column=0, sticky="nsew", pady=(5, 0))
        scroll = ttk.Scrollbar(cards, command=view.yview)
        view.configure(yscrollcommand=scroll.set)
        rows = tk.Frame(view, bg=PANEL)
        rows.columnconfigure(0, weight=1)
        item = view.create_window(0, 0, anchor="nw", window=rows)

        def resize(event):
            view.itemconfigure(item, width=event.width)
            view.configure(scrollregion=view.bbox("all"))
            if rows.winfo_reqheight() > event.height:
                scroll.grid(row=1, column=1, sticky="ns")
            else:
                scroll.grid_remove()

        view.bind("<Configure>", resize)
        for i, name in enumerate(self.miner.names):
            selected = tk.BooleanVar(master=self.root)
            box = tk.Checkbutton(
                rows,
                text=f"{i}   {name}",
                variable=selected,
                anchor="w",
                bg=PANEL,
                fg=WHITE,
                activebackground=PANEL,
                activeforeground=CYAN,
                selectcolor=FIELD,
                disabledforeground=MUTED,
                font=(FONT, -13),
                bd=0,
                highlightthickness=0,
                pady=5,
            )
            box.grid(row=i, column=0, sticky="ew")
            speed = label(rows, "Idle", 13, CYAN, True)
            speed.grid(row=i, column=1, sticky="e")
            self.rates.append(speed)
            self.checks.append((box, selected))
        events = panel(parent)
        events.grid(row=2, column=0, sticky="nsew")
        heading = tk.Frame(events, bg=PANEL)
        heading.pack(fill="x")
        label(heading, "Session activity", 16, WHITE, True).pack(side="left")
        self.pool_rate = label(heading, "", 13, GREEN, True)
        self.pool_rate.pack(side="right")
        self.log = tk.Text(
            events,
            height=3,
            width=18,
            bg=PANEL,
            fg=MUTED,
            bd=0,
            highlightthickness=0,
            state="disabled",
            font=(MONO, -12),
            wrap="word",
        )
        self.log.pack(fill="both", expand=True, pady=(6, 0))

    def select_all(self):
        for _, var in self.checks:
            var.set(True)

    def submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    async def start(self, params):
        self.miner.start(*params)

    def toggle(self):
        if self.operation or self.closing:
            return
        if self.running:
            self.operation = self.submit(self.miner.stop())
        else:
            ids = ",".join(str(i) for i, (_, var) in enumerate(self.checks) if var.get())
            if not ids or not self.url.get().strip():
                self.hint.configure(text="Select a GPU and enter a Stratum URL.", fg=AMBER)
                return
            self.change_route()
            self.save_profile()
            self.operation = self.submit(
                self.start(
                    (
                        self.current_algo,
                        self.url.get().strip(),
                        self.user.get(),
                        self.password.get(),
                        ids,
                        self.mode.get() == LINK,
                    )
                )
            )
        self.action.configure(state="disabled")

    async def snapshot(self):
        if self.miner.started and time.monotonic() >= self.next_sample:
            self.miner.update_rates()
            self.miner.history.append(sum(self.miner.rates))
            self.next_sample = time.monotonic() + 1
        return self.miner.snapshot()

    next_sample = 0

    def refresh(self):
        if self.closing:
            return
        if self.operation and self.operation.done():
            try:
                self.operation.result()
            except ValueError as exc:
                self.hint.configure(text=str(exc), fg=AMBER)
            self.operation = self.polling = None
        if self.polling and self.polling.done():
            self.render(self.polling.result())
            self.polling = None
        if not self.polling:
            self.polling = self.submit(self.snapshot())
        self.refresh_timer = self.root.after(120, self.refresh)

    def render(self, s):
        self.status.configure(
            text=s["state"],
            fg=GREEN if s["state"] == "Mining" else AMBER if s["state"] == "Error" else CYAN,
        )
        running = s["running"]
        if running != self.running:
            self.running = running
            for choice in self.algo_buttons.values():
                choice.configure(cursor="arrow" if running else "hand2")
            for widget in [
                *self.controls,
                self.save_button,
                self.forget_button,
                self.all,
                *(box for box, _ in self.checks),
            ]:
                widget.configure(
                    state="disabled"
                    if running
                    else "readonly"
                    if isinstance(widget, ttk.Combobox) and widget is not self.wallet
                    else "normal"
                )
            if not running:
                self.change_route()
            self.action.configure(
                text="Stop mining" if running else "Start mining", bg=AMBER if running else CYAN
            )
        if not self.operation:
            self.action.configure(state="normal")
        h, remainder = divmod(s["uptime"], 3600)
        m, sec = divmod(remainder, 60)
        blocks = s["block_counts"][self.current_algo]
        values = [
            rate(sum(s["rates"])),
            s["accepted"],
            s["rejected"],
            blocks if blocks is not None else "--",
            f"{s['latency']} ms" if s["latency"] else "--",
            f"{h:02}:{m:02}:{sec:02}",
        ]
        for widget, val in zip(self.values, values):
            widget.configure(text=val)
        for i, widget in enumerate(self.rates):
            widget.configure(text=rate(s["rates"][i]) if running and i in s["selected"] else "Idle")
        if self.history != s["history"]:
            self.history = s["history"]
            self.draw()
        estimate = rate(s["accepted_hps"]) if s["accepted"] else "--"
        recent, count, seconds = s["accepted_window"]
        self.accepted_title.configure(text="GW ACCEPTED" if s["falconlink"] else "ACCEPTED")
        source = "Gateway" if s["falconlink"] else "Accepted"
        self.pool_rate.configure(
            text=f"{source}: {estimate} session  /  {rate(recent)} ({int(seconds)}s, {count} shares)"
        )
        if self.last_log != s["events"]:
            self.last_log = s["events"]
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.insert(
                "end", "\n".join(self.last_log) or "CUDA ready. Select a pool and graphics cards."
            )
            self.log.configure(state="disabled")

    def draw(self, event=None):
        g = self.graph
        g.delete("all")
        w, h = g.winfo_width(), g.winfo_height()
        for i in range(5):
            g.create_line(0, i * (h - 1) / 4, w, i * (h - 1) / 4, fill=LINE)
        for i in range(11):
            g.create_line(i * w / 10, 0, i * w / 10, h, fill=LINE)
        peak = max(self.history, default=0)
        self.peak.configure(text="Peak   " + rate(peak))
        if not peak:
            g.create_text(w / 2, h / 2, text="Waiting for hashrate", fill=MUTED, font=(FONT, -13))
            return
        points = [
            (w - 3 - (len(self.history) - 1 - i) * (w - 6) / 119, h - 2 - v * (h - 10) / peak)
            for i, v in enumerate(self.history)
        ]
        if len(points) > 1:
            g.create_polygon([*points, (w - 3, h), (points[0][0], h)], fill="#104050")
            g.create_line(points, fill=CYAN, width=2)
        x, y = points[-1]
        g.create_oval(x - 3, y - 3, x + 3, y + 3, fill=CYAN, outline="")

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.root.after_cancel(self.refresh_timer)
        self.save_profile()
        self.action.configure(state="disabled", text="Closing...")
        self.submit(self.miner.stop()).add_done_callback(
            lambda _: self.loop.call_soon_threadsafe(self.loop.stop)
        )
        self.wait_for_shutdown()

    def wait_for_shutdown(self):
        if self.thread.is_alive():
            self.root.after(30, self.wait_for_shutdown)
        else:
            self.root.destroy()


def launch(args):
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit(f"Desktop display unavailable: {exc}. Use --headless -u WALLET.worker.")
    root.withdraw()
    try:
        app = Desktop(root, Miner(), args)
    except (RuntimeError, OSError, ValueError) as exc:
        messagebox.showerror("FalconMiner", str(exc), parent=root)
        root.destroy()
        return
    root.deiconify()
    try:
        root.mainloop()
    finally:
        if not app.closing:
            app.close()
            app.thread.join()
