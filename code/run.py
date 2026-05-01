"""
CLI entrypoint for the Multi-Domain Support Triage Agent.

Usage:
  python run.py                         # process all tickets → output.csv
  python run.py --ticket "issue text"   # process a single ticket interactively
  python run.py --scrape                # re-scrape and refresh corpus
  python run.py --scrape --run          # re-scrape then process tickets
"""

import argparse
import json
import sys
from pathlib import Path

# Add code/ to sys.path so imports work from any cwd
CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from dotenv import load_dotenv

load_dotenv(CODE_DIR / ".env")
load_dotenv(CODE_DIR.parent / ".env")

import pandas as pd

SUPPORT_TICKETS_DIR = CODE_DIR.parent / "support_tickets"
INPUT_CSV = SUPPORT_TICKETS_DIR / "support_tickets.csv"
OUTPUT_CSV = SUPPORT_TICKETS_DIR / "output.csv"
CHECKPOINT_FILE = CODE_DIR / "data" / "checkpoint.json"

OUTPUT_COLUMNS = [
    "issue", "subject", "company", "response",
    "product_area", "status", "request_type", "justification",
]


def _load_checkpoint() -> list[dict]:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_checkpoint(rows: list[dict]):
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


def _clear_checkpoint():
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()


def process_all_tickets(agent, resume: bool = True):
    if not INPUT_CSV.exists():
        print(f"ERROR: Input CSV not found at {INPUT_CSV}")
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV)
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"issue", "subject", "company"}
    if not required.issubset(set(df.columns)):
        print(f"ERROR: CSV must have columns: {required}. Found: {list(df.columns)}")
        sys.exit(1)

    # Resume from checkpoint if available
    rows = _load_checkpoint() if resume else []
    start_idx = len(rows)
    if start_idx > 0:
        print(f"Resuming from ticket #{start_idx + 1} ({start_idx} already done).")

    print(f"\nProcessing {len(df)} tickets from {INPUT_CSV}")
    print(f"Output will be written to {OUTPUT_CSV}\n")

    for idx, ticket in df.iterrows():
        if idx < start_idx:
            continue  # already processed

        def _str(val):
            s = str(val).strip()
            return "" if s.lower() in ("nan", "none", "n/a") else s

        issue = _str(ticket.get("issue", ""))
        subject = _str(ticket.get("subject", ""))
        company = _str(ticket.get("company", ""))

        if not issue and not subject:
            print(f"[Ticket {idx+1}] Skipping — empty.")
            rows.append({
                "issue": issue, "subject": subject, "company": company,
                "response": "Escalate to a human", "product_area": "general_support",
                "status": "Escalated", "request_type": "invalid",
                "justification": "Empty ticket — no actionable content.",
            })
        else:
            result = agent.process(issue=issue, subject=subject, company=company, ticket_num=idx + 1)
            rows.append(result)

        # Save progress after every ticket so we can resume on crash
        _save_checkpoint(rows)

    out_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"Done! {len(rows)} tickets processed.")
    print(f"Output: {OUTPUT_CSV}")
    replied = sum(1 for r in rows if r["status"] == "replied")
    escalated = sum(1 for r in rows if r["status"] == "escalated")
    print(f"  Replied: {replied} | Escalated: {escalated}")

    _clear_checkpoint()
    return rows


def process_single_ticket(agent, issue_text: str):
    print("\nSingle ticket mode.")
    subject = input("Subject (press Enter to skip): ").strip() or "Support Request"
    company = input("Company (press Enter to skip): ").strip() or "None"

    result = agent.process(issue=issue_text, subject=subject, company=company, ticket_num=1)

    print("\n" + "=" * 60)
    print("RESULT:")
    for k, v in result.items():
        print(f"  {k:15s}: {v}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Multi-Domain Support Triage Agent")
    parser.add_argument("--scrape", action="store_true", help="Re-scrape corpus")
    parser.add_argument("--run", action="store_true", help="Process tickets after scraping")
    parser.add_argument("--ticket", type=str, default=None, help="Single ticket text")
    parser.add_argument("--fresh", action="store_true", help="Ignore checkpoint, start from scratch")
    args = parser.parse_args()

    if args.scrape and not args.run and args.ticket is None:
        from corpus.scraper import scrape_all
        scrape_all(force=True)
        print("Corpus scrape complete.")
        return

    from agent import TriageAgent
    agent = TriageAgent(force_scrape=args.scrape)

    if args.ticket:
        process_single_ticket(agent, args.ticket)
    else:
        process_all_tickets(agent, resume=not args.fresh)


if __name__ == "__main__":
    main()
