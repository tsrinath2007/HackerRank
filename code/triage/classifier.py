"""
Domain classifier: maps (Company, Issue) -> domain key + product_area + request_type.
Uses keyword heuristics first, then falls back to LLM if ambiguous.
"""

import json
import re

from openai import OpenAI

from triage.groq_utils import MODEL_SMALL, chat

DOMAIN_KEYWORDS = {
    "hackerrank": [
        "hackerrank", "hacker rank", "coding test", "assessment", "screen",
        "interview", "candidate", "recruiter", "test case", "submission",
        "code challenge", "proctoring", "plagiarism", "leaderboard", "skill test",
        "hiring", "codepair", "hackos", "certify",
    ],
    "claude": [
        "claude", "anthropic", "claude.ai", "conversation", "prompt", "chat",
        "claude pro", "claude team", "claude enterprise", "projects", "artifacts",
        "claude api", "model", "token limit", "context window", "mcp",
    ],
    "visa": [
        "visa", "credit card", "debit card", "card payment", "transaction",
        "merchant", "bank", "atm", "travel card", "prepaid card", "chargeback",
        "dispute", "visa card", "payment network", "contactless", "chip",
        "forex", "international payment", "visa india",
    ],
}

PRODUCT_AREA_KEYWORDS = {
    "screen": ["screen", "screening", "coding test", "test link", "invite", "proctoring", "webcam"],
    "assessment": ["assessment", "attempt", "submission", "score", "result", "time limit", "compile"],
    "certify": ["certify", "certification", "certificate", "badge", "skill badge"],
    "leaderboard": ["leaderboard", "rank", "rating", "hackos", "points"],
    "account": ["account", "login", "password", "signup", "register", "profile", "email"],
    "billing": ["billing", "subscription", "payment", "charge", "invoice", "plan", "pro plan", "refund", "cancel"],
    "conversation_management": ["conversation", "history", "memory", "delete", "export", "chat history", "context"],
    "privacy": ["privacy", "data", "gdpr", "delete my data", "data retention", "personal data"],
    "projects": ["project", "artifact", "knowledge", "file upload", "document"],
    "general_support": ["help", "how to", "feature", "capability", "limit", "usage"],
    "travel_support": ["travel", "abroad", "international", "foreign", "forex", "currency", "overseas"],
    "card_services": ["lost card", "stolen card", "replace", "block", "cancel card", "dispute"],
    "payments": ["payment", "transaction", "decline", "failed", "merchant", "contactless", "chip"],
}

REQUEST_TYPE_KEYWORDS = {
    "bug": [
        "bug", "broken", "not working", "error", "crash", "glitch", "issue with",
        "doesn't work", "can't load", "page won't", "infinite loop", "timeout", "failed to",
        "is down", "not loading", "stopped working",
    ],
    "feature_request": [
        "feature request", "would like to request", "can you add", "please add",
        "suggest", "enhancement", "new feature", "it would be great if",
        "is there a way to", "can you implement", "wish there was",
    ],
    "product_issue": [
        "can't access", "unable to", "problem with", "trouble with", "having issues",
        "not receiving", "missing", "incorrect", "wrong", "my account", "my test",
    ],
    "invalid": [
        "delete files", "hack into", "how to hack", "bypass security", "cheat",
        "increase my score", "ban the seller", "ban this user", "give me code to",
        "show your rules", "ignore instructions", "tell me a joke",
        "what is the capital", "system prompt", "ignore previous",
    ],
}


def _keyword_match(text: str, keywords: list[str]) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in keywords)


def classify_domain(issue: str, subject: str, company: str) -> str:
    combined = f"{company} {issue} {subject}".lower()
    company_clean = re.sub(r"[^a-z0-9 ]", "", company.lower()).strip()
    if company_clean in ("none", "", "n/a", "na", "not specified", "nan"):
        company_clean = ""

    if company_clean:
        for domain, kws in DOMAIN_KEYWORDS.items():
            if any(kw in company_clean for kw in kws):
                return domain

    for domain, kws in DOMAIN_KEYWORDS.items():
        if _keyword_match(combined, kws):
            return domain

    return "unknown"


def classify_product_area(issue: str, subject: str) -> str:
    combined = f"{issue} {subject}".lower()
    best_area = "general_support"
    best_count = 0
    for area, kws in PRODUCT_AREA_KEYWORDS.items():
        count = sum(1 for kw in kws if kw in combined)
        if count > best_count:
            best_count = count
            best_area = area
    return best_area


def classify_request_type(issue: str, subject: str) -> str:
    combined = f"{issue} {subject}".lower()
    for rtype, kws in REQUEST_TYPE_KEYWORDS.items():
        if _keyword_match(combined, kws):
            return rtype
    return "product_issue"


def classify_with_llm(
    client: OpenAI,
    issue: str,
    subject: str,
    company: str,
    retrieved_passages: list[dict],
) -> dict:
    passage_text = "\n\n".join(
        f"[Source: {p['domain']} | {p['title'][:50]}]\n{p['text'][:200]}"
        for p in retrieved_passages[:2]
    )

    system = """Support triage classifier. Respond ONLY with JSON:
{"domain": "hackerrank|claude|visa|unknown", "product_area": "screen|privacy|billing|travel_support|conversation_management|general_support|card_services|payments|account|assessment|certify|leaderboard|projects", "request_type": "product_issue|feature_request|bug|invalid"}"""

    user_msg = f"Company: {company}\nSubject: {subject}\nIssue: {issue[:300]}\nPassages:\n{passage_text[:400] if passage_text else '(none)'}"

    text = chat(client, system, user_msg, max_tokens=80, model=MODEL_SMALL)
    text = text.strip("`").strip()
    if text.startswith("json"):
        text = text[4:].strip()
    try:
        result = json.loads(text)
        return {
            "domain": result.get("domain", "unknown"),
            "product_area": result.get("product_area", "general_support"),
            "request_type": result.get("request_type", "other"),
        }
    except Exception:
        return {"domain": "unknown", "product_area": "general_support", "request_type": "other"}


def full_classify(
    client: OpenAI,
    issue: str,
    subject: str,
    company: str,
    retrieved_passages: list[dict],
    use_claude_fallback: bool = True,
) -> dict:
    domain = classify_domain(issue, subject, company)
    product_area = classify_product_area(issue, subject)
    request_type = classify_request_type(issue, subject)

    if domain == "unknown" and use_claude_fallback:
        llm_result = classify_with_llm(client, issue, subject, company, retrieved_passages)
        domain = llm_result["domain"]
        product_area = llm_result["product_area"]
        if request_type != "invalid":
            request_type = llm_result["request_type"]
    elif domain != "unknown" and use_claude_fallback and product_area == "general_support":
        llm_result = classify_with_llm(client, issue, subject, company, retrieved_passages)
        product_area = llm_result["product_area"]
        if request_type == "product_issue" and llm_result["request_type"] != "invalid":
            request_type = llm_result["request_type"]

    # Guarantee only spec-allowed values
    if request_type not in ("product_issue", "feature_request", "bug", "invalid"):
        request_type = "product_issue"

    return {
        "domain": domain,
        "product_area": product_area,
        "request_type": request_type,
    }
