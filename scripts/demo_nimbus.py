"""Run the full Nimbus Retail evaluation (initial sync -> 11 queries -> incremental sync -> re-query).

Copies ../nimbus_sample_data/drive_upload into a temp directory so the original sample files
are never modified.

Run: python -m scripts.demo_nimbus
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from api import config as C
from connectors.local_mirror import LocalMirrorConnector
from search.rag import RAGService
from search.state import SyncStateDB
from search.store import FaissStore
from search.sync import run_sync

SAMPLE_ROOT = Path("../nimbus_sample_data")

QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What does SOP-SEC-014 cover?",
    "What is the annual learning budget?",
    "What are the payment terms with Kaveri Logistics?",
    "When are supplier deliveries?",
    "What is the CEO's salary?",
    "What is our stock option policy?",
]


def main() -> None:
    if not (SAMPLE_ROOT / "drive_upload").exists():
        raise FileNotFoundError(f"Expected sample data at {SAMPLE_ROOT / 'drive_upload'}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mirror = tmp_path / "drive_mirror"
        data_dir = tmp_path / "data"
        shutil.copytree(SAMPLE_ROOT / "drive_upload", mirror)

        connector = LocalMirrorConnector(mirror, id_map_path=data_dir / ".mirror_ids.json")
        state = SyncStateDB(data_dir / "sync_state.db")
        store = FaissStore(data_dir)
        rag = RAGService(store)

        print("=== SYNC 1 (Initial upload) ===")
        s1 = run_sync(connector, state, store)
        print(json.dumps(s1, indent=2))

        print("\n=== INITIAL 11 SAMPLE QUESTIONS (default filters: exclude Archive & Restricted) ===")
        initial_results = []
        for q in QUESTIONS:
            res = rag.ask(q, top_k=C.TOP_K, min_sim=C.MIN_SIM, filters={"exclude_archive": True, "include_restricted": False})
            initial_results.append({"q": q, **res})
            print(f"\nQ: {q}")
            print(f"  grounded={res['grounded']} reason={res['refusal_reason']} dense={res['top_dense_score']} score={res['top_score']} cached={res['cached']} ({res['latency_ms']} ms)")
            print(f"  sources={res['sources']}")
            print(f"  answer={res['answer']}")

        print("\n=== CACHE & METADATA FILTER CHECKS ===")
        rep = rag.ask("What is our refund policy?", filters={"exclude_archive": True, "include_restricted": False})
        print(f"Repeat refund query -> cached={rep['cached']} latency_ms={rep['latency_ms']}")

        ceo_allowed = rag.ask("What is the CEO's salary?", filters={"exclude_archive": True, "include_restricted": True})
        print(f"CEO salary (include_restricted=True) -> sources={ceo_allowed['sources']} answer={ceo_allowed['answer']}")

        arch = rag.ask("What is our refund policy?", filters={"exclude_archive": False, "folders": ["Archive"]})
        print(f"Refund policy (folders=['Archive'], exclude_archive=False) -> sources={arch['sources']} answer={arch['answer']}")

        # Apply sync_changes/INSTRUCTIONS.txt
        print("\n=== APPLYING sync_changes/ (edit Refund_Policy, rename IT_Security_SOP, delete Leave_Policy) ===")
        shutil.copy2(SAMPLE_ROOT / "sync_changes" / "Refund_Policy.pdf", mirror / "Policies" / "Refund_Policy.pdf")
        (mirror / "SOPs" / "IT_Security_SOP.txt").rename(mirror / "SOPs" / "SOP-SEC-014.txt")
        (mirror / "HR" / "Leave_Policy.docx").unlink()

        print("=== SYNC 2 (Incremental sync) ===")
        s2 = run_sync(connector, state, store)
        print(json.dumps(s2, indent=2))

        print("\n=== RE-QUERY AFTER INCREMENTAL SYNC ===")
        for q in [
            "What is our refund policy?",
            "What does SOP-SEC-014 cover?",
            "How many earned leaves does an intern get?",
        ]:
            res = rag.ask(q, filters={"exclude_archive": True, "include_restricted": False})
            print(f"\nQ: {q}")
            print(f"  grounded={res['grounded']} reason={res['refusal_reason']} cached={res['cached']} sources={res['sources']}")
            print(f"  answer={res['answer']}")

        # Save JSON summary to /tmp for README drafting.
        with open("/tmp/nimbus_demo_results.json", "w", encoding="utf-8") as f:
            json.dump({"sync1": s1, "sync2": s2, "initial": initial_results}, f, indent=2)

        state.close()


if __name__ == "__main__":
    main()
