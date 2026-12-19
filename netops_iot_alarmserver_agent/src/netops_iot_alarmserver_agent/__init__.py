"""NetOps PoC #2 — IoT alarm server agent.

Watches the INSTAR camera's MQTT alarm feed, decodes alarm events
deterministically in code, persists them to SQLite, and routes incidents
to a bounded multimodal investigator with enforced, audited actuation.

See MISSION.md for the full contract.
"""

__version__ = "0.1.0"