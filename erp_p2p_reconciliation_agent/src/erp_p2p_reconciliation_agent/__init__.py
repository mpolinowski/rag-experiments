"""erp_p2p_reconciliation_agent — read-only P2P three-way match (PO x GR x invoice).

Lane C of the Industrial AI infrastructure map: the ERP is the system of record,
agents reconcile, humans approve exceptions. The deterministic core (P0/P1) is
stdlib-only so the whole reconciliation runs offline with zero dependencies; the
LLM drafting layer (P3) and LangGraph wiring (P4) add their own dependencies on
top without changing these data shapes. See MISSION.md for the contract.
"""

__version__ = "0.1.0"
