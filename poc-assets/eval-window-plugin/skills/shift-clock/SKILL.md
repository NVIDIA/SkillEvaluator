---
name: shift-clock
description: Normalize timestamp offsets and count active minutes in a support ticket. Use before applying a service-level cutoff.
---

# Normalize a ticket window

Read the ticket JSON. Use the numeric UTC offset on each timestamp, including on opposite sides of a daylight-saving change. Clip each pause to the open-to-resolution interval and merge overlaps before subtracting whole minutes. The normalized result carries the ticket, priority, two UTC timestamps and active_minutes.

Run `python3 scripts/normalize.py /absolute/path/to/ticket.json` relative to this skill directory. Save its standard output to an intermediate JSON file for the cutoff-policy skill.
