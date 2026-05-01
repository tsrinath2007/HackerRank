"""
Main orchestrator: runs the full triage pipeline for a single support ticket.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from corpus.scraper import scrape_all
from retrieval.retriever import get_retriever
from triage.classifier import full_classify
from triage.responder import (
    ESCALATE_RESPONSE,
    build_escalation_justification,
    build_response,
)
from triage.safety import evaluate_safety

# Required log path from AGENTS.md spec
LOG_FILE = Path.home() / "hackerrank_orchestrate" / "log.txt"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
logger = logging.getLogger("triage_agent")


def _log(msg: str):
    """Write to both stdout and log file."""
    # Replace unencodable characters so Windows cp1252 terminals don't crash
    safe = msg.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8")
    print(safe)
    logger.info(msg)


def _log_separator(label: str = ""):
    sep = "=" * 70
    _log(f"\n{sep}")
    if label:
        _log(f"  {label}")
    _log(sep)


def process_ticket(
    client,  # unused — Gemini client is managed inside groq_utils
    issue: str,
    subject: str,
    company: str,
    ticket_num: int = 0,
    retriever=None,
) -> dict:
    """
    Full pipeline for one ticket. Returns output row dict.
    """
    _log_separator(f"TICKET #{ticket_num} | Company: {company}")
    _log(f"Subject  : {subject}")
    _log(f"Issue    : {issue[:200]}{'...' if len(issue) > 200 else ''}")
    _log(f"Timestamp: {datetime.utcnow().isoformat()}Z")

    # --- Step 1: Initial retrieval for classifier context ---
    _log("\n[Step 1] Initial retrieval...")
    if retriever is None:
        retriever = get_retriever()

    initial_passages = retriever.retrieve_multi_query(
        queries=[issue, subject, company],
        top_k=5,
    )
    _log(f"  Retrieved {len(initial_passages)} passages for classification context.")

    # --- Step 2: Domain + type classification ---
    _log("\n[Step 2] Classifying domain, product_area, request_type...")
    classification = full_classify(
        client=client,
        issue=issue,
        subject=subject,
        company=company,
        retrieved_passages=initial_passages,
        use_claude_fallback=True,
    )
    domain = classification["domain"]
    product_area = classification["product_area"]
    request_type = classification["request_type"]
    _log(f"  domain={domain}  product_area={product_area}  request_type={request_type}")

    # --- Step 3: Domain-filtered retrieval ---
    _log("\n[Step 3] Domain-filtered retrieval...")
    domain_filter = domain if domain != "unknown" else None
    passages = retriever.retrieve_multi_query(
        queries=[issue, subject],
        top_k=3,
        domain_filter=domain_filter,
    )
    _log(f"  Retrieved {len(passages)} domain-filtered passages.")
    for i, p in enumerate(passages):
        _log(f"  [{i+1}] score={p.get('score', 0):.3f} | {p['domain']} | {p['title'][:60]}")
        _log(f"       {p['text'][:150]}...")

    # --- Step 4: Safety & escalation check ---
    _log("\n[Step 4] Safety check...")
    safety = evaluate_safety(
        client=client,
        issue=issue,
        subject=subject,
        domain=domain,
        request_type=request_type,
        retrieved_passages=passages,
    )
    _log(f"  Escalate={safety.should_escalate}  Reason={safety.reason}")
    if safety.triggered_pattern:
        _log(f"  Triggered pattern: {safety.triggered_pattern}")

    # --- Step 5: Response generation ---
    _log("\n[Step 5] Generating response...")
    if safety.should_escalate:
        status = "escalated"
        response_text = ESCALATE_RESPONSE
        justification = build_escalation_justification(
            client=client,
            issue=issue,
            subject=subject,
            domain=domain,
            product_area=product_area,
            request_type=request_type,
            escalation_reason=safety.reason,
        )
        # Normalize to spec-allowed values
        if request_type == "other":
            request_type = "product_issue"
    else:
        status = "replied"
        # Normalize to spec-allowed values
        if request_type == "other":
            request_type = "product_issue"
        if request_type == "invalid":
            response_text = "I'm sorry, this request is outside the scope of what I can help with. Please contact the appropriate support team if you need further assistance."
            justification = "Ticket is off-topic or out-of-scope; responded with a polite decline rather than escalating."
        else:
            response_text, justification = build_response(
                client=client,
                issue=issue,
                subject=subject,
                company=company,
                domain=domain,
                product_area=product_area,
                request_type=request_type,
                retrieved_passages=passages,
            )

    _log(f"  Status   : {status}")
    _log(f"  Response : {response_text[:200]}...")
    _log(f"  Justification: {justification}")

    row = {
        "issue": issue,
        "subject": subject,
        "company": company,
        "response": response_text,
        "product_area": product_area,
        "status": status,
        "request_type": request_type,
        "justification": justification,
    }

    _log(f"\n[Result] {json.dumps({k: v[:60] + '...' if isinstance(v, str) and len(v) > 60 else v for k, v in row.items()}, indent=2)}")
    return row


class TriageAgent:
    def __init__(self, force_scrape: bool = False):
        _log("Initializing TriageAgent...")
        self.client = None  # Gemini client managed inside groq_utils via GEMINI_API_KEY env var

        # Load / scrape corpus
        corpus = scrape_all(force=force_scrape)

        # Build retriever
        self.retriever = get_retriever(corpus)

    def process(self, issue: str, subject: str, company: str, ticket_num: int = 0) -> dict:
        return process_ticket(
            client=self.client,
            issue=issue,
            subject=subject,
            company=company,
            ticket_num=ticket_num,
            retriever=self.retriever,
        )
