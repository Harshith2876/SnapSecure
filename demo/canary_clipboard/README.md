# Canary clipboard trap

Shows a planted clipboard **honeytoken (canary)** catching a clipboard scraper
the instant the scraper exfiltrates it. Everything runs on `127.0.0.1`; nothing
leaves the machine.

## How it's wired into SnapSecure

This is integrated into the product, not a side script. When you start SnapSecure
with **`python run.py`** (the single entrypoint), one process runs:

- the **clipboard honeypot engine** in [`core/clipboard.py`](../../core/clipboard.py),
  which now plants a **unique** canary each time it arms — a `CNRY-<uuid4 hex>`
  token wrapped in a believable `sk-ant-live-…` decoy key — and **registers it
  with the trap**. (It arms automatically when the workstation goes idle ≥ 35s,
  or on demand via `force_arm_canary()`.)
- the **trap registry + alert** in [`core/canary_trap.py`](../../core/canary_trap.py),
  shared in-process, so the planter and the detector use the same registry with
  no HTTP hop between them.
- the **trap endpoints** in [`app.py`](../../app.py) under `/internal/trap/*`.

A scraper that harvests a planted canary and submits it to `/internal/trap/submit`
trips the trap: the server logs the incident (token, user id, timestamps, source
IP, user agent), fires the alert, and returns a bland `200` so the attacker sees
nothing unusual. An unknown token gets a silent `404`.

It reuses SnapSecure's own clipboard helpers (no `pyperclip`, no new dependency),
and the clipboard guard leaves its own planted canary untouched so the bait is
actually grabbable.

## This folder (the demonstration tools)

| File | What it does |
|---|---|
| `plant.py` | `plant_clipboard_canary(user_id)` — registers a canary with the running trap and writes the decoy to the clipboard. |
| `scraper_demo.py` | Simulated attacker: reads the clipboard once, sends **only** `CNRY-` tokens to the trap, refuses any non-localhost target. |
| `run_demo.sh` | Runs the whole thing end to end against `python run.py`. |

The trap itself lives in `core/canary_trap.py` + `app.py` + `core/clipboard.py`.

## Run it live (one command)

```bash
bash demo/canary_clipboard/run_demo.sh
```

Run it on a desktop session (the plant/scraper use the real clipboard, and
`run.py` starts the clipboard guard).

## Run it step by step

```bash
# 1. Start SnapSecure — this alone brings up the trap (web app + clipboard honeypot)
.venv/Scripts/python.exe run.py

# 2. Plant a canary on the clipboard for a user
.venv/Scripts/python.exe -m demo.canary_clipboard.plant --user-id alice

# 3. Run the simulated scraper (the attacker)
.venv/Scripts/python.exe -m demo.canary_clipboard.scraper_demo

# 4. See what the trap caught
curl -s http://127.0.0.1:5000/internal/trap/incidents
```

(Or skip step 2 and just leave the workstation idle for ~35s — the honeypot engine
plants and registers a canary on its own.)

## Presenter script (≈5 lines)

1. "SnapSecure is running. Its clipboard honeypot plants a fake API key — a
   *canary* — and quietly registers it with the trap, tagged to Alice." *(step 2)*
2. "Now here's malware that scrapes the clipboard, like a lot of info-stealers do." *(step 3)*
3. "It grabs only the canary — it has no idea it's bait — and ships it to its 'C2'."
4. "The server answers a boring `200`, so the attacker thinks it worked. But the
   trap just logged an incident and fired the alert." *(step 4)*
5. "We now know a scraper is active, which user/machine it hit, and when — and no
   real data ever left the box."

## Safety / scope

- **Localhost only.** Both tools refuse any target host but `127.0.0.1`/`localhost`/`::1`.
- **Only the canary is ever sent.** The scraper filters the clipboard to `CNRY-`
  tokens and sends nothing else — not your real clipboard contents.
- **No persistence.** The registry is in memory; restart `run.py` and it's empty.
- **No extra background loop.** The scraper runs once and exits. The only monitor
  is SnapSecure's existing clipboard guard, which `run.py` already runs.
- The decoy overwrites whatever is currently on the clipboard (that's the bait).

## Tests

```bash
.venv/Scripts/python.exe -m pytest tests/test_canary_clipboard.py tests/test_clipboard.py -q
```

Covers: token uniqueness/format, registry match fires the alert + logs, unknown
token has no side effects, the scraper refuses non-localhost and sends only canary
tokens, the full register→submit→incidents HTTP flow, and the honeypot engine
planting a unique registered canary.
