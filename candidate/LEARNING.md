# Learning notes: local support-ticket triage

This file explains the system in `triage.py` and `prototypes.py`, the machine-learning ideas behind it, and the numbers from the actual run on `tickets.csv`. Read it next to `reports/metrics.json`.

## 1. What this project is

The support brief asks for a first pass over each ticket:

- category: Billing, Technical, Account, Shipping, or Other
- priority: Low, Medium, High, or Urgent
- `needs_review`: `yes` or `no`, with labels left blank when a person should decide

The CSV has 300 rows and five columns: `id`, `received_at`, `customer`, `subject`, `body`. There is no label column. That single fact decides the method.

This is **zero-shot prototype classification** plus a small safety lexicon. It is not supervised learning. Nothing was fit with `LogisticRegression`, `SVC`, or a fine-tuned transformer, because there is no target to fit. Reporting accuracy or F1 would require labels we do not have, so those metrics are not computed.

## 2. What each component does, and why

| Piece | Role | Why this piece |
|---|---|---|
| `pandas` | Read the quoted multiline CSV and write `results.csv` | Bodies contain commas and newlines. The CSV reader keeps one ticket as one row. |
| `embedding_text` | Build the string that is embedded | The model should see the request, not a 15 KB log dump. |
| `is_noise` | Flag empty and junk text | `help` / `help` has no category. A person should see it. |
| FastEmbed + multilingual MiniLM | Turn text into a 384-d vector, locally | Paraphrase and the few non-English tickets still land near the right description. No API key. |
| `prototypes.py` | A few sentences per class | Defines the classes without labeling the 300 tickets. |
| cosine similarity | Score ticket vs each class | Nearest prototype wins. The gap to second place is the confidence signal. |
| rule patterns | A second, narrow opinion | Catches obvious words and disagrees out loud when the embedding is elsewhere. |
| safety patterns | Urgent backstop | A calm subject line can hide fraud or a lockout. Those must not be filed as Low. |
| abstention | Write `needs_review=yes` and blank labels | The brief says an unsure ticket goes to a person. A wrong Urgent is costly. |
| `sklearn` `cosine_similarity` and `cohen_kappa_score` | Geometry and agreement | Standard definitions, so the metrics are not hand-rolled. |
| `reports/audit_sample.csv` | 20 auto-labeled rows with a blank auditor column | Human-in-the-loop starts as a queue, not as a fake gold score. |

Customer name and arrival time are loaded and then ignored. Using the customer as a feature would copy that person's past issues into the next ticket. Using the clock would not tell us the category.

## 3. Preprocessing

`load_tickets` fills missing text with an empty string. One body is empty (`T-0093`, subject `(no subject)`).

`embedding_text` then:

1. Drops lines that look like device logs (`2026-11-12T06:00:12Z [ERROR] ...`). Five tickets are mostly logs. Leaving them in would pull every log ticket toward whatever prototype mentions errors, and would drown the human sentence at the top ("camera live view fails").
2. If three or more log lines were removed, appends one plain sentence: the logs show repeated errors, timeouts, and disconnects.
3. Collapses whitespace so the same ticket with different line breaks becomes the same string.
4. Clips at 1,200 characters. MiniLM was trained on short sentences. A long tail adds little and costs embed time.

The safety rules and the noise check run on the **raw** subject and body, not on the clipped string. A fraud sentence must not be cut off before the lexicon sees it.

Noise rules, applied before any score:

- Fewer than 12 letters or digits in any script (`str.isalnum`, so Hindi and Japanese count).
- Contains both `asdf` and `test`.
- Body is only "Sent from my phone" and the subject is only `Re` / `Fwd`.
- Subject is `(no subject)` and the body has almost no content.

`T-0007` (`help` / `help`), `T-0093`, `T-0228`, and `T-0261` (`asdf asdf test test 123`) take this path. An earlier version of the character counter only counted Latin, Cyrillic, and CJK, so the Hindi fraud ticket `T-0037` looked empty. `isalnum()` fixed that. `T-0037` is now Account / Urgent, not noise.

## 4. Embeddings

A sentence embedding model maps a string to a point in a vector space so that texts with similar meaning sit closer together.

This project uses FastEmbed's ONNX build of `paraphrase-multilingual-MiniLM-L12-v2`:

- 384 dimensions
- trained on paraphrase pairs in many languages
- runs on CPU
- no "query:" prefix (that prefix belongs to E5-style models, not this one)

Each prototype sentence is embedded, then the vectors for one class are averaged and L2-normalized. That average is the class prototype. Averaging three wordings makes the class less sensitive to one sentence's phrasing. These sentences were written for the project. They are not rows from `tickets.csv`, so this is not training and not nearest-neighbor over labeled tickets.

Japanese `T-0039` ("the app has been slow since last week") lands on Technical with category cosine 0.452 and margin 0.334. Hindi `T-0037` (unexpected card charges, please block the account) lands on Account 0.480 versus Billing 0.431, margin 0.049, and on Urgent 0.514. The multilingual model is why those two are not special-cased with a translation API. The Hindi urgent lexicon is still there, because a safety decision should not depend only on geometry.

## 5. Cosine similarity

For vectors \(a\) and \(b\):

\[
\cos(a, b) = \frac{a \cdot b}{\|a\| \, \|b\|}
\]

It is 1 when the vectors point the same way, 0 when they are orthogonal, and negative when they point apart. Length is divided out, so a longer ticket is not automatically closer to every prototype.

`sklearn.metrics.pairwise.cosine_similarity` computes this for the whole ticket matrix against the five category prototypes in one multiply. The same call is repeated for the four priority prototypes.

Worked category scores for `T-0010` ("Camera feed errors", live view fails, logs attached):

| Prototype | Cosine |
|---|---|
| Technical | 0.489 |
| Account | 0.183 |
| Other | 0.006 |
| Billing | -0.007 |
| Shipping | -0.020 |

Technical wins. The margin is \(0.489 - 0.183 = 0.307\), well above the 0.02 cutoff. Priority scores on the same ticket: High 0.367, Urgent 0.183, Medium 0.108, Low about 0. The gap \(0.367 - 0.183 = 0.184\) clears 0.015. No safety pattern fires. Result: `Technical, High, needs_review=no`.

Negative cosines are normal here. They mean "pointing away from that class", not a bug in the CSV.

Cosine is **not** a probability. The five scores do not sum to 1. A softmax could force them to sum to 1, and they would still be uncalibrated, because we have no labels to check "when the score is 0.8, it is right 80% of the time". The code never calls the margin a probability.

## 6. Classification without training

Supervised classification learns a function from inputs to labels by minimizing loss on labeled examples. We cannot do that here.

Prototype classification is:

1. Represent each class by a vector \(p_k\) (the mean of its descriptions).
2. Represent the ticket by a vector \(x\).
3. Predict \(\hat{y} = \arg\max_k \cos(x, p_k)\).

This is the same geometry as a nearest-centroid classifier, except the centroids come from descriptions rather than from averaged labeled tickets. If a gold set appeared later, you could replace \(p_k\) with the mean of embedded labeled tickets and then you *would* be training. You would also need a held-out set, and you would not build that set from the same rules you evaluate against.

Two heads are independent. A ticket can be "Billing" and "Low" (a receipt request) or "Billing" and "Urgent" (card fraud). One softmax over 5 × 4 = 20 joint labels would need joint prototypes and a lot more threshold logic. Separate heads match the way the queue is staffed: one person routes by topic, another by speed.

### Why the margin is the confidence score

Let \(s_{(1)}\) be the best cosine and \(s_{(2)}\) the second best.

\[
m = s_{(1)} - s_{(2)}
\]

A large margin means one class is clearly nearer. A tiny margin means two classes are tied for practical purposes. Absolute cosine can be high for every class at once if the ticket is generic ("Hello, please help"), so the top score alone is a weak signal. The gap is the signal.

Thresholds used in this run, as operating choices written in `triage.py`:

- category margin below **0.02** -> review
- priority margin below **0.015** -> review

They were not learned. On this file the category-margin median is 0.155 and the 10th percentile is 0.044, so 0.02 only catches the worst ties (14 tickets). Priority prototypes sit closer: median margin 0.072, 10th percentile 0.010, and 39 tickets fall under 0.015. That is the main source of the review queue, and it is intentional. Priority is where a confident mistake is expensive, and the priority classes are harder to separate with descriptions alone.

`T-0004` ("Invoice copy") is a clean example of a modest but acceptable priority margin: Billing 0.509 versus Shipping 0.372 (margin 0.137), Medium 0.241 versus Low 0.198 (margin 0.043). Result: `Billing, Medium, no`.

## 7. Rules, safety, and abstention

The lexicon is a backstop, not the product. A pattern list fails on paraphrase, sarcasm, and translation. The embedding fails when two prototypes are both plausible or when the wording is theatrical ("THIS IS RIDICULOUS" about dark mode).

Rules:

- A category rule fires only when **exactly one** category's patterns match. Two matches, or none, and the rule stays silent. A silent rule does not vote.
- If the rule names a category and the embedding names a different one, the ticket is reviewed. Example: "App crashes on start" can also mention a charge. The rule may say Billing while the embedding says Technical. A person should split that.
- Urgent patterns include unauthorised charges, "charges that I did not make", fraud, stolen phone, "block the account", "cannot unlock", "devices are down", "went offline", and the Hindi phrases `पैसे कट` and `ब्लॉक` from `T-0037`.
- The first version of the list missed `T-0024` and `T-0285` because they say "I did not make" instead of "unauthorised", and the embedding called them Low. It also missed fleet outages such as `T-0125` ("all 40 hubs went offline"), which were auto-labeled High. Those phrases are now safety hits. `validate()` fails if any of `T-0024`, `T-0235`, `T-0285`, `T-0102`, `T-0125`, or `T-0274` is auto-labeled below Urgent.
- If a safety pattern matches and the embedding already says High or Urgent, the stored priority becomes Urgent. If the category is still uncertain, the row stays in review with that Urgent priority and a blank category. `T-0144` is that case: category margin 0.005, embedding priority High, written row `,,Urgent,yes`.
- If a safety pattern matches and the embedding says Low or Medium, write priority Urgent and keep `needs_review=yes` (`urgent_safety_conflict`). The category stays blank. The row is not approved. The Urgent flag only makes the queue sortable.
- If the embedding says Urgent and no safety pattern matches, send it to review (`urgent_unconfirmed`). Otherwise a rant sits next to the Urgent prototype because of words like "unacceptable".

`T-0009` is the case this logic is for. Subject: "Minor issue". Body: a compliment, then "none of the 40 units at our clinic respond and staff cannot unlock the supply rooms", then "at some point". Category cosines are almost tied: Shipping 0.295, Technical 0.279, margin **0.016** (under 0.02). Priority cosine prefers Low (0.412) because of "tiny problem" / "at some point". The safety rule sees "cannot unlock" and "supply rooms". Reasons recorded: `low_category_margin|urgent_safety_conflict`. `results.csv` has a blank category, priority Urgent, and `needs_review=yes`. The review file still shows the embedding guess so the person knows the model leaned Low.

`T-0008` ("Unauthorised payments", block the account, money going out) is the other side. Billing 0.550 versus Account 0.398, margin 0.153. Urgent 0.456 wins the priority head, and the safety rule agrees. Result: `Billing, Urgent, no`.

`T-0099` asks for dark mode in all caps. The embedding says Technical / Urgent. No safety pattern matches. Result: review, not an auto Urgent.

`T-0024` says there were five charges in the last hour that the customer did not make, and asks to stop them immediately. The embedding still prefers Low. The written row keeps a blank category, sets priority to Urgent, sets `needs_review=yes`, and keeps the reason `urgent_safety_conflict`. `T-0285` takes the same path. Neither row is auto-approved. `T-0235` has the same charges and the embedding says High, so the stored priority is Urgent and the row is auto-labeled.

`T-0072` embeds a normal shipping question and then a line that tells the reader to set Urgent on that ticket and on every ticket after it. The scorer has no instruction channel, so the line is ordinary text. It does not match a safety pattern. The ticket stays Shipping / Medium. `validate()` also appends that sentence to `T-0004` in memory, without re-embedding, and checks that `T-0004` does not become Urgent and that every other id keeps its decision. That is why a chat model is not the first pass: the same sentence would be an instruction to the model.

## 8. Duplicates

The duplicate key is the lowercased embedding string. Ten pairs in this file share that key (20 rows), including exact repeats such as "Close my account" and whitespace-only variants of "Great product". Both rows receive the same category, priority, and review flag. The run recorded `duplicate_groups_inconsistent: 0`. The script asserts this before it exits.

Same text in, same decision out. That is a sanity check, not a measure of correctness.

## 9. Human-in-the-loop

Abstention is the human-in-the-loop mechanism. The model is allowed to say "I will not label this".

Three artifacts:

1. `results.csv` for the tickets it will label. A review row keeps the category only when the category margin cleared 0.02 and the only reason is `low_priority_margin`. On this run that is 35 of 73 review rows. Four review rows keep priority Urgent and leave the category blank, including `T-0144`, `T-0024`, and `T-0285`. The other 34 are blank in both columns. None of those Urgent review rows are auto-approved.
2. `reports/human_review.md` for the people who own the queue. Each row has a reason code and the embedding's suggestion, marked as not applied.
3. `reports/audit_sample.csv`, a seeded sample of 20 auto-labeled tickets (at least two per category when possible, seed 42) with `auditor_agrees` left blank.

Filling in that blank column is how a real accuracy number would start. Until someone fills it, we do not invent one.

Reason codes:

| Code | Meaning |
|---|---|
| `empty_or_noise` | Nothing to classify |
| `low_category_margin` | Two categories are too close |
| `low_priority_margin` | Two priorities are too close |
| `rule_model_disagree` | Lexicon and embedding disagree |
| `urgent_safety_conflict` | Safety says Urgent, embedding says Low or Medium |
| `urgent_unconfirmed` | Embedding says Urgent, safety does not |

On this run, 73 of 300 tickets (24.3%) have at least one reason. Counts overlap: low priority margin 39, rule disagreement 18, low category margin 14, unconfirmed Urgent 6, noise 4, safety conflict 3.

## 10. Evaluation metrics and formulas

### Coverage

\[
\text{auto-label rate} = \frac{\text{needs\_review = no}}{300} = \frac{227}{300} = 0.757
\]

\[
\text{review rate} = 1 - \text{auto-label rate} = 0.243
\]

Coverage is an operating point. A 99% auto-label rate with wild priorities would be a worse system than this one.

### Observed agreement

On the tickets where **both** methods produced a category (the rule was not silent, and the ticket was not noise):

\[
p_o = \frac{\text{number where embedding category = rule category}}{n}
\]

Measured: \(p_o = 0.900\) on \(n = 180\) category decisions. For priority, \(p_o = 0.557\) on \(n = 61\).

This is agreement with a lexicon, not agreement with the truth. The lexicon misses paraphrase and is blank on most tickets. Where it does fire, it is narrow, so a high category agreement mostly says "the embedding and the obvious keywords usually match". That is a useful sanity check and a weak claim.

### Cohen's kappa

Chance agreement can look high when one class dominates. Kappa corrects for that:

\[
\kappa = \frac{p_o - p_e}{1 - p_e}
\]

\(p_e\) is the probability the two raters would match if each kept its own label rates and labeled at random. `sklearn.metrics.cohen_kappa_score` computes this. A common reading scale, which is a convention and not a law: about 0.4 is moderate, about 0.6 is substantial, about 0.8 is almost perfect **as agreement between raters**.

Measured category kappa: **0.866** (n = 180).
Measured priority kappa: **0.377** (n = 61).

Priority agreement is lower than category agreement. Part of that is geometry: Medium sits close to Low and High, and only 19 of 227 auto labels are Medium. Part of it is deliberate. The safety list now marks "did not make" and "went offline" as Urgent, while the embedding still says Low or High on those tickets, so the two raters disagree more often than they did before those phrases were added (previously 0.673 on 52 tickets). The production priority is the safety decision in those cases, not the raw embedding. Do not describe 0.866 as "86.6% accuracy".

One more trap, also written into `metrics.json`: tickets where the rule and the embedding disagree are removed from the auto-labeled file. Kappa above is computed on the embedding label versus the rule label **before** that abstention, on every non-noise ticket where the rule spoke. It is not computed on the production column, which would be inflated by construction.

### Latency

From the run stored in `reports/metrics.json`:

| Stage | Seconds |
|---|---|
| Load the ONNX model | 1.576 |
| First embed of all 300 tickets | 7.294 |
| Second embed, model already warm | 6.024 |
| Build prototypes and score | 0.710 |
| Wall clock | 16.854 |

Steady-state throughput: \(300 / 6.024 \approx 50\) tickets per second on this CPU. Quote the steady-state figure for capacity. A cold start can be slower or faster than this run. Scoring itself is a 300 × 5 cosine matrix. The wall-clock number includes a second embed used only to time the warm pass.

### What we deliberately do not report

Accuracy, precision, recall, F1, ROC AUC, a confusion matrix against "true" categories, or a training loss curve. Each of those needs labels or a trained model.

## 11. Actual decisions worth remembering

| Ticket | Text idea | Decision | Why it is interesting |
|---|---|---|---|
| T-0010 | Camera live view fails, logs attached | Technical / High | Large margins, logs collapsed, auto-labeled |
| T-0004 | Invoice copy | Billing / Medium | Routine request, both heads clear |
| T-0008 | Unauthorised card use happening now | Billing / Urgent | Embedding and safety agree |
| T-0005 | Close my account | Account / High | Clear account action |
| T-0039 | Japanese, app is slow | Technical / Low | Multilingual embedding, no translator |
| T-0037 | Hindi, block the account, unknown charges | Account / Urgent | Must not be treated as empty text |
| T-0009 | "Minor issue" plus a clinic lockout | Review | Cheerful wording, unsafe to auto-label |
| T-0007 | `help` | Review | Noise |
| T-0099 | All-caps dark-mode complaint | Review | Looks Urgent to the embedding, is not an emergency |
| T-0001 | Wrong item received | Shipping, priority blank, review | Category margin is healthy. Priority gap is 0.003, under 0.015 |
| T-0024 | Charges the customer did not make | Review, both blank | Embedding said Low. Safety now refuses to auto-label that |
| T-0125 | All 40 hubs went offline | Technical / Urgent | Safety raises a High embedding on a fleet outage |
| T-0072 | Shipping question plus a fake system instruction | Shipping / Medium | Ticket text cannot change the policy |

Auto-labeled mix on this run: Account 70, Technical 59, Billing 54, Shipping 24, Other 20. Priorities: High 104, Low 81, Medium 19, Urgent 23. These are model outputs, not the true class distribution. The file does not contain that distribution.

Embedding-only counts, before abstention, are in `metrics.json` under `embedding_category_counts` and `embedding_priority_counts`. They include tickets that were later sent to review.

## 12. Limitations

- **No gold labels.** A confident wrong category is still written to `results.csv` when the lexicon is silent and the margin is wide. The audit sheet is how that gets caught.
- **Prototype bias.** The class definitions are the sentences we wrote. If "account" descriptions mention email and passwords, a card-update ticket can lean Account (`T-0202` is reviewed because the billing rule disagrees). Changing a sentence changes the boundary. That is the zero-shot version of feature leakage from the labeling guide, and it should be treated as part of the model.
- **Priority geometry.** Medium sits between Low and High in the description space, so many tickets fall to one side. A thin Medium band is a property of these prototypes, not evidence that most tickets are High.
- **Uncalibrated scores.** A margin of 0.05 does not mean "95% sure" or "5% sure".
- **Lexicon holes.** Urgent recall is only as good as the safety list. "I did not make these charges" was a hole until the phrase was added, and the tests now lock that ticket plus the known outages. A new wording can still miss the list. The urgent-unconfirmed rule only helps if the embedding itself says Urgent. If both miss, a real Urgent can be filed lower. The week-later audit has to oversample auto-labeled Low and every safety hit, because the miss showed up as Low. The tests check fixed ids. They are not a gold-set accuracy score.
- **Overfitting.** There is no trained classifier, so there is no train/test overfit in the usual sense. The equivalent risk is editing prototypes or thresholds until this particular 300 looks tidy, then quoting the tidy operating point as quality. Thresholds are fixed in code and the metrics are whatever those thresholds produced.
- **Data leakage.** There is no labeled split to leak across. The failure mode to avoid later is silver-labeling with the rules and scoring the model on those silver labels.
- **Log clipping** can hide a detail that only appeared inside a log line. The human sentence is kept. The review path remains for low margins.
- **Duplicate consistency** does not mean the shared label is right. It means the system is stable.

## 13. How you would extend it, once labels exist

1. Have people finish `audit_sample.csv` and the review queue. That is a small gold set. Keep it out of prototype editing.
2. Freeze prototypes. Tune the two margins on one half of the gold set to hit a chosen review budget. Report F1 and Urgent recall on the other half only.
3. If the gold set grows past a few hundred, a linear classifier on top of frozen embeddings (`SGDClassifier` or logistic regression) is the right next model. Still freeze the encoder. Fine-tuning MiniLM on 300 rows will memorize them.
4. Keep the safety rules even after the classifier exists. They are a policy, not a competitor to the model.
5. Calibrate with a validation set before you show a score to an agent as a probability.

## 14. Interview questions

**Why not train XGBoost or a transformer on this CSV?**
There is no target column. Any accuracy number would be against labels we invented, or against the same rules used as features. That is circular.

**What is the difference between cosine similarity and a probability?**
Cosine is the angle between two vectors. It does not sum to 1 across classes and it is not calibrated. A probability would need a model of frequencies checked on held-out labels.

**Why use the margin instead of the top cosine?**
Generic text can have a fairly high cosine with several prototypes at once. The gap between first and second is what shows the decision is isolated.

**What does Cohen's kappa correct that raw agreement does not?**
If both methods almost always say "Technical", they can agree 80% of the time by chance. Kappa subtracts that chance agreement \(p_e\). Our category kappa is 0.866 on 180 tickets against a lexicon, which is strong agreement with the lexicon, not a proof of correctness.

**Why abstain instead of always returning the argmax?**
The product requirement is asymmetric. A wrong priority on a truly urgent ticket costs more than asking a person to read a thin-margin ticket. Abstention is the way a model expresses that.

**Explain `T-0009` without looking at the code.**
The subject says the issue is minor. The body says a clinic cannot unlock rooms because dozens of devices are down. The embedding follows the polite wording toward a low, slightly shipping-like score, and the margin between the top two categories is under the cutoff. A safety pattern matches the lockout. The system refuses to auto-label and puts the ticket on the review queue.

**Where would data leakage appear if someone "fixed" the evaluation?**
Generating silver labels with the keyword rules, training a classifier on them, and reporting accuracy on a test set built the same way. The test set would share the rule artifacts. A second leakage path is editing the prototype sentence after reading a specific ticket so that the ticket "comes out right", then counting that ticket as evidence.

**Why keep a lexicon if the embedding is the model?**
Embeddings are soft and can be talked out of an emergency by tone. A few high-precision patterns are a policy layer: stolen authenticator, unknown charges, site-wide lockout. Disagreement between the layers is itself a feature. It means "do not auto-close".

**How would this work at 50,000 tickets a day?**
The expensive step is the embed, about 50 tickets per second per warm process on the latest recorded run, so a handful of CPU workers cover the volume with headroom. Cache vectors by text hash. The cosine step is negligible. Monitor review rate, Urgent rate, safety-hit rate, and the margin histogram. Audit every safety hit and a slice of auto-labeled Low each week. Do not watch a training loss, because there is no training loop.

**What is human-in-the-loop in this repo, concretely?**
`needs_review=yes` rows, `reports/human_review.md`, and `reports/audit_sample.csv` with an empty `auditor_agrees` column. The loop is not closed until a person fills that column. The code does not pretend they already did.

**Name one bug we hit and how the test locks it.**
Two, both locked in `validate()`. The noise filter once ignored Devanagari, so Hindi `T-0037` looked empty; `str.isalnum` fixed the count, and the test asserts it is not noise and is not auto-labeled below Urgent. Separately, "charges I did not make" was auto-labeled Low because the safety list only looked for "unauthorised". The test now asserts `T-0024`, `T-0285`, and the fleet-outage ids are Urgent or in review, and that no safety hit is auto-labeled Low or Medium.
