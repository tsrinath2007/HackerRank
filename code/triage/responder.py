"""
Response generator: grounded answers using ONLY retrieved corpus passages.
"""

from openai import OpenAI

from triage.groq_utils import MODEL_LARGE, MODEL_SMALL, chat

ESCALATE_RESPONSE = "Escalate to a human"


def build_response(
    client: OpenAI,
    issue: str,
    subject: str,
    company: str,
    domain: str,
    product_area: str,
    request_type: str,
    retrieved_passages: list[dict],
) -> tuple[str, str]:
    passage_text = "\n\n".join(
        f"[PASSAGE {i+1} | {p['domain']} — {p['title'][:55]}]\n{p['text'][:500]}"
        for i, p in enumerate(retrieved_passages[:3])
    )

    system = f"""You are a {domain} support agent. Answer ONLY from the retrieved passages below.
Rules:
1. Use ONLY facts from the passages. No invented policies, links, or details.
2. If passages lack a complete answer, say: "Based on our documentation: [partial]. For more help, contact support."
3. Be concise (2-5 sentences or a short list). Product area: {product_area}"""

    user_msg = f"Subject: {subject}\nIssue: {issue[:400]}\n\nPassages:\n{passage_text}\n\nWrite a grounded support response."

    response_text = chat(client, system, user_msg, max_tokens=350, model=MODEL_LARGE)
    justification = _build_justification(client, domain, product_area, request_type, retrieved_passages)
    return response_text, justification


def _build_justification(
    client: OpenAI,
    domain: str,
    product_area: str,
    request_type: str,
    retrieved_passages: list[dict],
) -> str:
    top_source = retrieved_passages[0]["title"][:50] if retrieved_passages else "no source"
    top_score = retrieved_passages[0].get("score", 0) if retrieved_passages else 0

    system = "Internal routing notes. One sentence only."
    user_msg = f"Ticket: domain={domain}, area={product_area}, type={request_type}, top source='{top_source}' (score={top_score:.3f}), action=Replied. Why was this replied to (not escalated)?"

    return chat(client, system, user_msg, max_tokens=80, model=MODEL_SMALL)


def build_escalation_justification(
    client: OpenAI,
    issue: str,
    subject: str,
    domain: str,
    product_area: str,
    request_type: str,
    escalation_reason: str,
) -> str:
    system = "Internal routing notes. One sentence only."
    user_msg = f"Ticket: domain={domain}, area={product_area}, type={request_type}, escalation reason='{escalation_reason}'. Why was this escalated to a human?"

    return chat(client, system, user_msg, max_tokens=80, model=MODEL_SMALL)
