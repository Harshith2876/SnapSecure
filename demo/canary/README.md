# Canary clipboard trap (standalone)

A self-contained demo: plant a honeytoken (canary) on the clipboard, and when a
clipboard scraper exfiltrates it to the local trap, the trap alerts — logs it,
prints it, and pops a desktop notification. Everything runs on `127.0.0.1`, and
only the planted canary is ever touched, never your real clipboard contents.

**Dependencies:** `pyperclip` + the Python standard library only. Cross-platform.

> Note: the SnapSecure product also has an *integrated* canary trap
> (`core/canary_trap.py` + the clipboard honeypot). This folder is a separate,
> dependency-light, cross-platform demo; it shares only the `CNRY-<32 hex>` token
> format so the two never use conflicting token schemes.

## Install

```bash
pip install pyperclip
# Linux desktop notifications + clipboard backend:
sudo apt install libnotify-bin xclip
```

## Run the demo

Run these from inside this folder (`demo/canary/`).

**1. Start the guard in the background** (plants the canary + runs the trap):

- Linux / macOS:
  ```bash
  nohup python3 canary_guard.py guard &
  ```
- Windows:
  ```
  pythonw canary_guard.py guard
  ```
  (On this machine, use the project venv: `..\..\.venv\Scripts\pythonw.exe canary_guard.py guard`)

**2. Run the thief**, then leave the machine alone for the delay:

```bash
python canary_guard.py scrape --delay 35
```

The thief waits 35 seconds (a fixed timer — not idle detection), reads the
clipboard, pulls out only the `CNRY-…` token, and POSTs it to the trap.

**3. See the catch:**

- The guard's console prints `*** CANARY TRIPPED ***` and fires a desktop notification.
- The alert is appended to `canary_alerts.log` (next to the script):
  ```
  2026-10-10T01:55:03Z   token=CNRY-1a2b...   source_ip=127.0.0.1   user_agent=clipboard-thief/1.0
  ```

## What to tell your mentor (≈5 lines)

1. "The guard plants a fake secret — a *canary* — on the clipboard and registers it."
2. "Here's malware that scrapes the clipboard, like real info-stealers do." *(run scrape)*
3. "It grabs only the canary and ships it to its server."
4. "The server replies a boring `200`, so the attacker thinks it worked — but the trap just fired." *(point at the notification + log)*
5. "We now know a scraper ran, from where and with what — and nothing real ever left the box."

## Safety / scope

- **Localhost only.** The listener binds `127.0.0.1`; the thief refuses any non-localhost host.
- **Only the canary is read/sent.** The thief extracts a single `CNRY-` regex match and sends nothing else.
- **No idle detection, no clipboard polling loop.** The thief waits a fixed timer, runs once, exits.
- **No persistence beyond the running guard.** The JSON registry is reset each time the guard starts.
- The canary overwrites whatever is on the clipboard (that's the bait).

## Tests

```bash
python -m pytest tests/test_canary_guard.py -q
```

Covers: unique token generation, a registered token fires the alert, an unknown
token does not, non-localhost is refused, and the regex extracts only `CNRY-`
tokens (desktop notification is mocked).
