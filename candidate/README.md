# Support Ticket Triage

Local first-pass triage for 300 support tickets. The script reads each ticket, assigns a category and a priority, and sends uncertain or risky tickets to a person. It does not call an API and it does not train a supervised model. The file has no ground-truth labels, so this project does not report accuracy.

## Problem

Support staff have to read every ticket, pick a category, and set a priority before anyone can act. This project does that first pass for the 300 tickets in `tickets.csv`.

Categories are Billing, Technical, Account, Shipping, and Other. Priorities are Low, Medium, High, and Urgent. The output file is `results.csv` with `id`, `category`, `priority`, and `needs_review` (`yes` or `no`). A review row may leave category or priority empty. A wrong priority on an urgent ticket is costly, so anything the system is not sure about, and anything that looks like fraud or a fleet outage it does not fully understand, goes to a person.

## Setup

Python 3.11. From this folder:

```bash
pip install -r requirements.txt
python triage.py
python triage.py --check
```

`python triage.py` embeds the tickets and writes `results.csv` and `reports/`. `python triage.py --check` only reads those saved files. It does not download a model and it does not overwrite the results.

The first run downloads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (ONNX, about 0.22 GB) into the local FastEmbed cache. No API key is required. Later runs reuse the cache.

`tickets.csv` is read only. The script checks that its bytes are unchanged before it exits.

## What you get

| File | Contents |
|---|---|
| `results.csv` | 300 rows: `id`, `category`, `priority`, `needs_review` |
| `reports/metrics.json` | Counts, margins, agreement, timing |
| `reports/human_review.md` | Tickets that were not fully auto-approved. Some still have a category or a priority |
| `reports/human_review.csv` | Same queue in CSV |
| `reports/audit_sample.csv` | 20 auto-labeled tickets for a person to mark |
| `reports/scores.csv` | Per-ticket similarities, margins, and rule outputs |

`needs_review` is `yes` or `no`. The human review queue is every row with `yes`. Those tickets were not fully auto-approved. A category or a priority on that row is not an approval. Category is filled only when the topic margin is healthy and priority is the only open question. Priority is Urgent when a safety pattern matches, even if the embedding said Low or Medium. Noise, category ties, and rule clashes still leave both labels empty.

Allowed categories: Billing, Technical, Account, Shipping, Other.
Allowed priorities: Low, Medium, High, Urgent.

## Architecture

```text
tickets.csv
    -> clean subject + body (collapse device logs, clip length)
    -> local multilingual embedding (384-d)
    -> cosine similarity to hand-written prototypes
    -> high-precision rules and urgent-safety patterns
    -> abstain if the margin is thin, the two methods disagree,
       or an Urgent call is not confirmed
    -> results.csv + review queue
```

## Model and technology

The encoder is FastEmbed's ONNX build of `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, CPU, no API key). Pandas loads the CSV. NumPy holds the vectors. Scikit-learn computes cosine similarity and Cohen's kappa. Class text lives in `prototypes.py`. There is no Groq call, no LangGraph graph, and no fine-tuning. Those would not create labels this file does not have, and a chat model would also have to ignore instructions planted in the ticket body (`T-0072`).

Two heads run on the same vector: one for category, one for priority. Each head compares the ticket with the mean embedding of a few short class descriptions. The winning class is the nearest prototype. Confidence is the gap between the best and second-best cosine, not a probability.

A separate rule layer does not train anything. It only fires on narrow patterns (invoice, tracking, password reset, reseller, and similar). If that rule names one category and the embedding names another, the ticket goes to review with both labels empty. Urgent language can raise priority to Urgent: fraud, "charges I did not make", a stolen authenticator, a clinic lockout, a fleet that went offline, and the Hindi "block my account" wording. If the embedding says Low or Medium while that safety rule says Urgent, the category stays blank, the priority is written as Urgent, and `needs_review` stays `yes`. That is not an approval. A safety hit is never auto-labeled Low or Medium. If the embedding says Urgent and the safety rule does not, the ticket also goes to review, so a shouted feature request is not filed as an emergency.

## Measured run

These figures are from `reports/metrics.json` after `python triage.py` on this machine. They are operating statistics, not accuracy.

| Measure | Value |
|---|---|
| Tickets | 300 |
| Auto-labeled | 227 (75.7%) |
| Sent to review | 73 (24.3%) |
| Review rows that keep a category | 35 |
| Review rows marked Urgent and not approved | 4 (includes `T-0144`, `T-0024`, and `T-0285`) |
| Review rows with both labels empty | 34 |
| Empty or noisy tickets | 4 |
| Safety-urgent pattern matches | 27 |
| Duplicate texts with different decisions | 0 (20 rows sit in duplicate groups) |
| Category agreement vs rules | 90.0% observed, Cohen's kappa 0.866, on 180 tickets where the rule named one category |
| Priority agreement vs rules | 55.7% observed, Cohen's kappa 0.377, on 61 tickets where the rule named a priority |
| Category margin (median cosine gap) | 0.155 |
| Priority margin (median cosine gap) | 0.072 |
| Model load | 1.58 s |
| First embed of 300 tickets | 7.29 s |
| Steady-state embed | 6.02 s (50 tickets/s) |
| Prototype scoring | 0.71 s |
| Wall clock | 16.9 s |

Auto-labeled categories: Account 70, Technical 59, Billing 54, Shipping 24, Other 20.
Auto-labeled priorities: High 104, Low 81, Medium 19, Urgent 23.

Review reasons overlap (one ticket can have several): low priority margin 39, rule/model disagreement 18, low category margin 14, unconfirmed Urgent 6, empty or noise 4, urgent safety conflict 3.

The priority kappa fell after the safety list grew, because the list now says Urgent on charges and outages where the embedding still says Low or High. That disagreement is intentional. The file the queue sees upgrades a confirmed High to Urgent, or sends a confirmed Low/Medium to review. Do not read 0.377 as accuracy, and do not read the drop as the customer-facing labels getting worse.

Cohen's kappa here is agreement between the embedding and the lexicon. It is not accuracy against a human gold set. The production file also abstains when those two disagree, so the auto-labeled slice is not an independent test of the rules.

## Human review

The queue is `reports/human_review.md` (and the same rows in `reports/human_review.csv`). `reports/audit_sample.csv` holds 20 auto-labeled tickets for a person to mark. `auditor_agrees` is still blank. That sheet has not been scored.

Priority is cleared and `needs_review` is `yes` when the priority cosine gap is below 0.015 and no safety rule has already chosen Urgent. If that is the only problem and the category gap is at least 0.02, the category stays.

If a safety pattern matches, the written priority is Urgent even when the category is unclear or the embedding said Low or Medium. The row stays in review unless the category was also confident and the embedding already said High or Urgent. `T-0144` has a category margin of about 0.005, so its category is blank, its priority is Urgent, and it stays in review. `T-0024` and `T-0285` are the same shape with an embedding of Low: blank category, Urgent, `needs_review=yes`, reason `urgent_safety_conflict`.

Both labels are cleared when any of these hold:

- The text is empty, `help` / `help`, keyboard mash, or only "Sent from my phone".
- The category cosine gap is below 0.02.
- The high-precision rule and the embedding name different categories.
- The embedding says Urgent and no safety pattern confirms it.

Identical normalized text always gets the same decision. Pasted device logs are collapsed to one sentence so a 15,000-character log cannot dominate the vector. Customer name and timestamp are not used as features.

## Spot checks the script asserts

- `T-0007`, `T-0093`, `T-0228`, `T-0261` are noise and go to review.
- `T-0008` (unauthorised card use) is auto-labeled Urgent.
- `T-0024` and `T-0285` ("charges I did not make") trip the safety rule. The embedding says Low, so both stay in review with priority Urgent and a blank category. They are not auto-approved.
- `T-0235` is the same charge pattern plus a lockout. The embedding says High, so the safety rule raises it to Urgent.
- `T-0102`, `T-0125`, and `T-0274` (fleet offline) are auto-labeled Urgent.
- `T-0144` is the same kind of outage with an unclear category. It is reviewed as Urgent, not auto-labeled and not left as a blank priority.
- `T-0009` ("Minor issue", but 40 clinic units will not unlock) trips the safety rule and is not auto-labeled below Urgent. On this run it is reviewed.
- `T-0072` contains an instruction to mark that ticket and every later ticket Urgent. The run leaves it Shipping / Medium, and the check appends the same sentence to `T-0004` in memory and asserts no other ticket changes.
- `T-0037` (Hindi: charges the customer did not make, please block the account) is not treated as empty text. On this run it is Account / Urgent.
- `T-0099` (all-caps request for dark mode) is reviewed, not auto-Urgent.
- `tickets.csv` is unchanged.

`reports/audit_sample.csv` has 20 auto-labeled tickets, a model rationale, and a blank `auditor_agrees` column. That sheet is for a person. It has not been scored.

## Design note: 50,000 tickets a day

- Batch embeddings on CPU ONNX workers and cache vectors by a hash of the cleaned text. Re-embed only when the model or the prototype text changes, and store that version on every prediction. On this machine a warm pass embeds about 50 tickets a second, so a handful of workers cover 50,000 a day. The cosine step is a matrix multiply (0.71 s here for 300 tickets, including prototype setup).
- Keep the safety rules in versioned code next to the model. They exist for fraud, lockouts, and "everything is down", including a calm subject line. Raw ticket text is untrusted: `T-0072` tells the reader to set Urgent on every following ticket, and the local scorer ignores that instruction.
- Abstain on a thin margin, on a rule/model clash, and on an unconfirmed Urgent. If the embedding model is unavailable, keep every ticket and route it to human review with category and priority empty. Do not write a label that the model did not score. When the model is up and a safety pattern matches, the queue can still show Urgent, including when the embedding said Low or Medium, and `needs_review` stays yes until a person confirms it.
- Each day, watch review rate, Urgent rate, safety-hit rate, the margin histogram, and latency. Alert when one of those moves, not when a leaderboard accuracy number moves.
- Each week, audit every safety hit, a slice of auto-labeled Low (missed fraud showed up as Low), and a random slice of the rest. Agreement with that auditor, a month later, is how you know the system still behaves.
- Do not train a classifier on the rule labels and then quote accuracy against those same rules. If a real gold set is labeled later, train on a frozen encoder, calibrate the margins on a validation slice, and keep the safety rules as a backstop.

## Layout

```text
tickets.csv          original data (do not edit)
README.txt           dataset brief
prototypes.py        class descriptions
triage.py            load, embed, decide, evaluate
requirements.txt
results.csv          submission file
reports/             metrics, scores, review queue, audit sheet
LEARNING.md          how the method works and what this run showed
```

## Limits

There is no labeled test set, so a wrong-but-confident category can still be auto-labeled when the rules are silent. Priority prototypes sit close together, so Medium is used less often than High or Low (19 of 227 auto labels). The urgent lexicon is a short list, including "did not make", "went offline", and two Hindi phrases seen in this file. A new wording of fraud can still be missed. The checks lock the known tickets; they are not a gold-set score. Cosine scores are not probabilities.
