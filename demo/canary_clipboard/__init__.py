"""Canary clipboard trap demo.

A local-only demonstration that a planted clipboard honeytoken (canary) catches
a clipboard scraper the moment the scraper exfiltrates it. Everything runs on
127.0.0.1 and nothing leaves the machine.

The trap itself is production code:
* ``core.canary_trap``  - the in-memory registry + alert + token helpers.
* ``app.py``            - the ``/internal/trap/*`` routes.
* ``core.clipboard``    - the Idle Honeypot Canary Engine plants unique canaries
                          and registers them with the trap.

This folder holds the demonstration tools that drive it over localhost HTTP:
* ``plant``        - plants a unique canary in the clipboard and registers it.
* ``scraper_demo`` - a simulated attacker that reads the clipboard and exfiltrates
                     only canary tokens to the trap.
"""
