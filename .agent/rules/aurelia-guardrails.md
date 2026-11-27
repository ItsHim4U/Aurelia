# Aurelia Workspace Guardrails

1. **Founder-Approved Roster Profiles (`canonical` & `goat_m1`)**
   - Permit only two Founder-approved roster profiles in `src/aurelia/config.py`: `canonical` (`LOCKED_ROSTER`, default) and `goat_m1` (`GOAT_M1_ROSTER`, 30-day probationary Command Code GOAT profile).
   - Never add new seats, remove seats, swap assigned models, or spawn unapproved agents outside `LOCKED_ROSTER` / `GOAT_M1_ROSTER` and their declared per-seat fallback chains.
   - Seat `#5` (`XAU Backtest 1:4/1:5`) is strictly `batch_only=True`.

2. **Fact-Only Research Scout (`pool_deep`)**
   - `pool_deep` gathers evidence and returns structured citations and verified facts (`ResearchBrief` / `CitationItem` with `extra="forbid"`).
   - `pool_deep` is strictly forbidden from making decisions, judgements, or recommendations.

3. **Structurally Blind QA (`#6`)**
   - Seat `#6` (`QA & Compliance Auditor`) under `goat_m1` must run on a distinct model family from CEO (`#1`) even after fallbacks (zero family overlap between `{qwen, deepseek}` and `{moonshotai, zai-org}`).
   - Seat `#6` must receive a sanitized neutral `BlindAuditPacket` (proposal + evidence + explicit assumptions + constraints) stripped of seat names, author identities, persuasive rationale, or prior approval cues.

4. **Zero-Tolerance Deterministic Gate**
   - All code changes MUST pass both `pytest -v` and `ruff check .` with exit code `0` before completion.

5. **Bi-Management Governance Rule**
   - Seats `#2`–`#6` report to Ops & Telemetry Clerk (`#7`) in the Daily Scrum.
   - CEO (`#1`) is excluded from Daily Scrum and only reviews EOD rollups and pre-Board gates.

6. **No Live Paid LLM API Calls in Tests or Unprompted Scripts**
   - Never invoke live paid LLM provider APIs (`openai`, `anthropic`, `google-genai`, `goat`) inside automated tests or unprompted scripts. All deterministic tests must run completely offline.
