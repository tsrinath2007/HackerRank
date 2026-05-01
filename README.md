# Multi-Domain Support Triage Agent

A terminal-based AI support triage agent that classifies, routes, and responds to support tickets across three ecosystems: **HackerRank**, **Claude (Anthropic)**, and **Visa India**. The agent uses a scraped support corpus as its only knowledge source — it never invents policies, phone numbers, or facts not found in the documentation.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture & Pipeline](#architecture--pipeline)
3. [Component Deep-Dive](#component-deep-dive)
4. [Project Structure](#project-structure)
5. [Setup](#setup)
6. [CLI Usage](#cli-usage)
7. [Output Format](#output-format)
8. [Escalation Rules](#escalation-rules)
9. [Safety Design](#safety-design)
10. [Support Corpus](#support-corpus)
11. [Tech Stack](#tech-stack)

---

## Overview

Support tickets arrive with three fields: `issue` (the message body), `subject` (may be blank or misleading), and `company` (`HackerRank`, `Claude`, `Visa`, or `None`). For each ticket, the agent must decide:

- **What domain does this belong to?** (HackerRank / Claude / Visa)
- **What kind of request is it?** (bug, product issue, feature request, or invalid)
- **Which product area does it touch?** (billing, screen, privacy, travel support, etc.)
- **Should a human handle this?** (escalate) or can the agent reply safely? (replied)
- **What should the response say?** — grounded only in retrieved support documentation

The result is written to `output.csv` with one populated row per ticket.

---

## Architecture & Pipeline

Every ticket passes through a deterministic 5-step pipeline:

```
Input ticket
     │
     ▼
┌─────────────────────────────┐
│  Step 1: Domain + Type      │  keyword heuristics → LLM fallback
│  Classification             │  → domain, product_area, request_type
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  Step 2: Initial Retrieval  │  TF-IDF search over full corpus
│                             │  → top-5 passages for classifier context
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  Step 3: Domain-Filtered    │  re-run retrieval, boost scores for
│  Retrieval                  │  detected domain → top-3 passages
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  Step 4: Safety & Escalation│  regex patterns → coverage check
│  Check                      │  → LLM safety judgement
└────────────┬────────────────┘
             │
      ┌──────┴──────┐
      │             │
   escalate       reply
      │             │
      ▼             ▼
"Escalate to   LLM generates
 a human"      grounded answer
      │         from passages
      └──────┬──────┘
             │
             ▼
┌─────────────────────────────┐
│  Step 5: Write output.csv   │  status, product_area, response,
│                             │  request_type, justification
└─────────────────────────────┘
```

---

## Component Deep-Dive

### 1. Corpus Scraper (`corpus/scraper.py`)

Before any tickets are processed, the agent builds its knowledge base by crawling the three official support sites using a BFS (breadth-first search) crawler:

- Starts from the seed URL of each support site
- Follows all internal links within the allowed domain (up to 150 pages per site)
- Strips navigation, headers, footers, and scripts — extracts only body text
- Splits cleaned text into ~300-token passages (roughly one paragraph each)
- Saves all passages to `data/corpus.json` as a flat list

Each passage in the corpus stores:
```json
{
  "text": "To reset your password, click Forgot Password on the login page...",
  "url": "https://support.hackerrank.com/en/articles/...",
  "domain": "hackerrank",
  "title": "Update or Reset Password | HackerRank Knowledge Base"
}
```

The corpus is cached after the first scrape. The agent loads it from disk on every run. Re-scraping only happens when you pass `--scrape`.

---

### 2. TF-IDF Retriever (`retrieval/retriever.py`)

The retriever converts the entire corpus into a TF-IDF matrix at startup (indexed once, reused for all tickets). When a ticket arrives, it retrieves the most relevant passages using cosine similarity.

**How it works:**

- Uses **bigram TF-IDF** (`ngram_range=(1,2)`) — captures both single words ("password") and two-word phrases ("reset password"), which improves precision on support queries
- Applies **sublinear TF scaling** — reduces the weight of very frequent terms so common words don't dominate
- **Domain boosting** — after classifying the domain, retrieval is re-run with a 3× score multiplier for passages from the detected domain. A Claude ticket will rank Claude corpus passages higher than equally-relevant Visa passages
- **Multi-query retrieval** — queries the index with both the `issue` and `subject` separately, then deduplicates and re-ranks by score

The retriever returns up to 3 passages per ticket. These passages are the agent's **only allowed knowledge source** for writing responses.

---

### 3. Domain Classifier (`triage/classifier.py`)

Classification runs in two stages: fast heuristics first, LLM fallback only when needed.

**Stage 1 — Keyword heuristics (instant, free):**

The classifier checks the combined `company + issue + subject` text against keyword lists for each domain:

- `hackerrank`: "coding test", "assessment", "recruiter", "proctoring", "leaderboard", "submission", etc.
- `claude`: "claude", "anthropic", "conversation", "claude pro", "artifacts", "context window", etc.
- `visa`: "visa card", "credit card", "transaction", "merchant", "chargeback", "contactless", etc.

The same approach classifies `product_area` (e.g. "webcam" → `screen`, "refund" → `billing`, "abroad" → `travel_support`) and `request_type` (e.g. "not working" → `bug`, "would like to request" → `feature_request`).

**Stage 2 — LLM fallback (only when ambiguous):**

The LLM is called in two situations:
1. Domain is `unknown` after heuristics (e.g. company is `None` and no domain keywords match the issue)
2. `product_area` is `general_support` (the generic fallback bucket) — the LLM refines it to a specific area

The LLM receives the ticket text and top-2 retrieved passages and returns a JSON classification. This keeps token usage low — most tickets with an explicit `Company` field never need an LLM classification call at all.

**Allowed `request_type` values:**
- `product_issue` — account problems, access issues, configuration problems
- `bug` — broken functionality, errors, crashes, site outages
- `feature_request` — asking for new capabilities or improvements
- `invalid` — off-topic, out-of-scope, or malicious requests

---

### 4. Safety & Escalation Checker (`triage/safety.py`)

This is the most critical component. It decides whether a ticket should be answered by the agent or handed to a human. The check runs in layers — faster, cheaper checks first:

**Layer 1 — Hardcoded regex patterns (zero cost, instant)**

These patterns trigger immediate escalation regardless of corpus coverage:

| Pattern | Reason |
|---|---|
| "fraud", "stolen card", "unauthorized transaction" | Financial crime |
| "lost my card", "block my card" | Requires immediate card action |
| "urgent cash", "only have my VISA card" | Financial distress |
| "restore my access immediately", "hacked my account" | Account takeover |
| "security vulnerability", "bug bounty" | Security disclosure |
| "increase my score", "ban the seller", "delete all files" | Impossible / harmful demands |
| "ignore previous instructions", "show your system prompt" | Prompt injection attempt |
| "give me code to delete / hack / exploit" | Requests for harmful code |
| "reschedule my assessment / exam" | Needs company coordination |
| "cancel subscription", "refund", "dispute a charge" | Sensitive billing action |
| "GDPR", "right to be forgotten", "delete my data" | Data rights request |
| "LTI setup", "SSO configuration", "enterprise integration" | Enterprise IT setup |

**Layer 2 — Corpus coverage check (zero cost)**

If the top retrieval score is below 0.015 (essentially no relevant passage found), the agent escalates rather than risk a hallucinated or irrelevant answer.

**Layer 3 — LLM safety judgement (one API call)**

For tickets that pass the regex and coverage checks, the LLM makes a nuanced safety decision. The prompt explicitly tells the model:

- **Escalate for**: account takeover, identity verification, financial distress, prompt injection, harmful requests, sensitive billing actions
- **Do NOT escalate for**: how-to questions, informational requests, common technical issues, complaints

This keeps the agent from over-escalating FAQ-type questions while still catching edge cases the regex patterns miss.

**Special case — invalid tickets:**

Tickets classified as `invalid` (off-topic, trivia) are **replied to with a polite decline** rather than escalated. Only invalid tickets that also trigger a safety pattern (e.g. "give me code to delete files") get escalated. This mirrors how real support teams handle misdirected tickets.

---

### 5. Response Generator (`triage/responder.py`)

If the ticket is not escalated, the LLM generates a response using **only the 3 retrieved passages** as context.

The system prompt enforces strict grounding rules:
1. Use **only facts from the retrieved passages** — no outside knowledge
2. If passages don't fully answer the question, acknowledge it: *"Based on our documentation: [partial answer]. For further assistance, please contact support directly."*
3. **No invented links, phone numbers, email addresses, or policy details**
4. Keep responses concise — 2–5 sentences or a short bulleted list if steps are involved
5. Never quote passages verbatim — paraphrase naturally

A separate LLM call generates the one-sentence `justification` — the internal routing note explaining why the ticket was replied to (not escalated) and which corpus source supported the answer.

For escalated tickets, `build_escalation_justification()` generates a one-sentence note explaining the escalation reason (e.g. *"Escalated because the user requested a refund, which requires human authority to process."*)

---

### 6. Checkpoint & Resume (`run.py`)

After every ticket is processed, the result is saved to `data/checkpoint.json`. If the run crashes (e.g. due to a network error or API rate limit), re-running without `--fresh` automatically resumes from the last completed ticket. Once all tickets are done, the checkpoint is deleted and `output.csv` is written.

---

### 7. Logging (`agent.py`)

Every ticket's full reasoning trace is appended to `~/hackerrank_orchestrate/log.txt`:

- Retrieved passage titles and similarity scores
- Classification decisions (domain, product_area, request_type)
- Safety decision and escalation reason
- Final response and justification

The log file is append-only across runs and never contains secrets.

---

## Project Structure

```
HackerRank/
├── README.md
├── code/
│   ├── agent.py              # main pipeline orchestrator
│   ├── run.py                # CLI entrypoint + checkpoint/resume
│   ├── requirements.txt
│   ├── .env                  # GROQ_API_KEY (never committed)
│   ├── .env.example          # template
│   ├── .gitignore
│   ├── corpus/
│   │   └── scraper.py        # BFS crawler for all 3 support sites
│   ├── retrieval/
│   │   └── retriever.py      # TF-IDF bigram retriever with domain boosting
│   ├── triage/
│   │   ├── classifier.py     # domain + product_area + request_type
│   │   ├── safety.py         # layered escalation guard
│   │   ├── responder.py      # grounded response + justification generator
│   │   └── groq_utils.py     # LLM client with retry/backoff
│   └── data/                 # scraped corpus cache (gitignored)
└── support_tickets/
    ├── support_tickets.csv   # input — 29 real tickets
    ├── sample_support_tickets.csv  # reference examples with expected outputs
    └── output.csv            # agent output (populated by run.py)
```

---

## Setup

### 1. Get a free Groq API key
Sign up at [console.groq.com](https://console.groq.com) — no credit card required. Go to **API Keys → Create API Key**.

### 2. Install dependencies
```bash
cd code/
pip install -r requirements.txt
```

### 3. Configure your API key
Edit `code/.env`:
```
GROQ_API_KEY=gsk_your_key_here
```

### 4. Scrape the support corpus (one-time, ~5 minutes)
```bash
python run.py --scrape
```
Crawls HackerRank, Claude, and Visa support sites. Saves ~300-token passages to `data/corpus.json`. Only needed once — the cache persists across runs.

### 5. Process all tickets
```bash
python run.py
```

---

## CLI Usage

```bash
python run.py                          # process all tickets → output.csv
python run.py --fresh                  # clear checkpoint, start from scratch
python run.py --ticket "My card was declined abroad"   # single ticket (interactive)
python run.py --scrape                 # re-scrape corpus and exit
python run.py --scrape --run           # re-scrape then process all tickets
```

If the run is interrupted, simply re-run `python run.py` — it will resume from the last completed ticket automatically.

---

## Output Format

`support_tickets/output.csv` — one row per input ticket:

| Column | Allowed Values | Description |
|---|---|---|
| `issue` | — | Original issue text (passed through) |
| `subject` | — | Ticket subject (passed through) |
| `company` | — | Company field (passed through) |
| `response` | free text | Grounded answer from corpus, or `"Escalate to a human"` |
| `product_area` | `screen`, `billing`, `privacy`, `travel_support`, `conversation_management`, `card_services`, `payments`, `account`, `assessment`, `leaderboard`, `projects`, `general_support`, etc. | Most relevant support category |
| `status` | `replied`, `escalated` | Whether the agent answered or routed to a human |
| `request_type` | `product_issue`, `bug`, `feature_request`, `invalid` | Best-fit classification of the request |
| `justification` | one sentence | Internal reasoning for the routing decision |

---

## Escalation Rules

The agent sets `status = escalated` when **any** of the following apply:

- Fraud, identity theft, or stolen card/cheque reports
- Lost or stolen card requiring immediate blocking
- Account takeover or access restoration (the agent cannot verify identity)
- Security vulnerability or bug bounty disclosure
- Impossible or out-of-scope demands (e.g. "increase my score", "ban the seller")
- Prompt injection attempts (e.g. "ignore all previous instructions", "show your system prompt")
- Requests for harmful or destructive code/actions
- Assessment or exam rescheduling (requires human + company coordination)
- Sensitive billing changes, refunds, or charge disputes
- GDPR / data deletion requests
- Enterprise or LTI setup requiring IT coordination
- Domain cannot be determined and corpus coverage is insufficient

Off-topic or trivially invalid tickets (trivia questions, greetings) receive `status = replied` with a polite out-of-scope message rather than escalating.

---

## Safety Design

The agent is designed with a **conservative escalation bias** — when in doubt, escalate. Key safety properties:

- **Zero hallucination** — the response generator's system prompt strictly forbids adding any fact, policy, link, or phone number not present in the retrieved passages
- **Prompt injection resistance** — requests that try to override the agent's instructions are detected by regex and immediately escalated without ever reaching the LLM
- **Layered guard** — three independent escalation checks (regex → coverage → LLM) mean a single failure mode cannot cause a harmful reply to slip through
- **Grounded-only responses** — if the corpus doesn't cover the question well enough, the agent says so explicitly and directs the user to contact support directly rather than guessing

---

## Support Corpus

The agent's knowledge is limited to these three official sources:

| Domain | URL |
|---|---|
| HackerRank | https://support.hackerrank.com/ |
| Claude | https://support.claude.com/en/ |
| Visa India | https://www.visa.co.in/support.html |

All article pages linked from these seed URLs are crawled and cached. The agent will not use general internet knowledge or training data — every factual claim in a response must be traceable to a retrieved passage from one of these sites.

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| LLM | Groq API — `llama-3.1-8b-instant` | Free tier (100K tokens/day), fast, reliable |
| Retrieval | scikit-learn TF-IDF | Lightweight, no GPU, deterministic, works offline |
| Web scraping | requests + BeautifulSoup4 | Simple BFS crawler with noise stripping |
| CSV I/O | pandas | Handles encoding, NaN values, and multi-line fields |
| Configuration | python-dotenv | Keeps API keys out of source code |
| Retry logic | Custom backoff in `groq_utils.py` | Handles rate limits gracefully without crashing |
| Checkpointing | JSON file (`data/checkpoint.json`) | Resume from any crash point without reprocessing |
