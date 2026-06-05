# Module 7 Integrated Evaluation Report — Fine-Tuning vs. Pre-Trained Inference

> The Module 7 deliverable. Synthesizes Lab 7A (fine-tuning), Integration 7A (domain shift), Lab 7B (QA), and Integration 7B (summarization).
>
> **Replace this template's placeholders with your numbers and analysis. Each of the six numbered sections below is required.** Section 7 (Challenge Extensions) is optional — only required if you complete one or more challenge tiers from the learner guide.

---

## 1. Comparison Table


| Task | Approach | Model | Training cost | Inference cost | Quality metric | Value |
|---|---|---|---|---|---|---|
| Sentiment classification (Lab 7A) | Fine-tuning | DistilBERT (`distilbert-base-uncased`) | ~30 min CPU + 3K labeled app reviews | ~50 ms / example | Macro-F1 | **0.631** |
| Domain transfer of fine-tuned classifier (Integration 7A) | Fine-tuned model on out-of-domain data | (same as Lab 7A) | Already trained | ~50 ms / example | Domain-shift judgment | **Severe breakdown** — 45% of 1,033 news articles labeled negative; median confidence 0.574; high-confidence predictions demonstrably wrong (e.g. NEWS_0892, NEWS_0973) |
| Extractive QA (Lab 7B) | Pre-trained inference | `distilbert-base-cased-distilled-squad` | 0 | ~50 ms / example | EM / token-F1 | **EM: 0.344 / F1: 0.461** |
| Abstractive summarization (Integration 7B) | Pre-trained inference | `sshleifer/distilbart-cnn-6-6` | 0 | ~3 sec / example | ROUGE-1 / ROUGE-2 / ROUGE-L F1 | **0.368 / 0.157 / 0.267** |
## 2. Findings

- **Fine-tuning achieved a reasonable 0.631 macro-F1 on in-domain app-review sentiment**, with the positive and negative classes performing well (F1 of 0.692 and 0.710 respectively) but the neutral class lagging significantly (F1 of 0.490). This suggests the model learned to separate polar sentiment well but struggled to draw the neutral boundary.

- **Domain shift broke the fine-tuned classifier badly on tech news.** When applied to 1,033 news articles, the model assigned 45.0% of predictions to the negative class, driven by complaint-register vocabulary common in factual reporting (words like "arrested," "canceled," "scandal"). The median confidence was only 0.574 across a three-class problem, meaning the model operated near chance for the majority of the corpus. Worse, several predictions exceeding 0.90 confidence were demonstrably wrong (NEWS_0892 at 0.953, NEWS_0973 at 0.952), making confidence useless as a quality filter without in-domain calibration data.

- **Pre-trained QA on the tech-news QA set produced a token-F1 of 0.461 and EM of 0.344.** The gap between EM and F1 is substantial (0.117), indicating the model frequently retrieves spans that partially overlap the gold answer but miss the exact boundaries — a common failure mode of extractive models on questions requiring precise numeric or named-entity answers that appear in slightly different form than the training distribution.

- **Pre-trained summarization yielded ROUGE-1/2/L of 0.368 / 0.157 / 0.267 across 120 tech-news articles.** The large drop from ROUGE-1 to ROUGE-2 (0.368 → 0.157) reveals that while the model recycles individual content words, it rarely reproduces the bigram patterns of the reference summaries, meaning its output is paraphrastic rather than extractive. ROUGE-L of 0.267 confirms reasonable sentence-level continuity but well below the reference style.

- **Inference cost sharply differentiates the two model families.** The fine-tuned classifier runs at ~50 ms per example; the summarization pipeline runs at ~3 seconds per example (roughly 60× slower). This difference matters significantly for any real-time production scenario and should be a first-order constraint when selecting an approach.

## 3. Faithfulness Check

Three summaries were selected from `summary_predictions.csv`: one with high ROUGE-L, one with mid ROUGE-L, and one with low ROUGE-L. For each, the article excerpt and predicted summary are examined for faithfulness — whether every claim in the summary is grounded in the article.



### 3.1 High ROUGE-L: NEWS_0079 (ROUGE-L = 0.619)

**Article excerpt:**
 *"Heidi Pratt was hospitalized Saturday in Costa Rica, her publicist confirmed. Heidi Pratt was taken to a hospital for an undisclosed illness, her publicist said Saturday. The star has been competing on NBC's 'I'm a Celebrity ... Get Me Out of Here.' Pratt and her husband, Spencer, tried to quit the show earlier in the week, blaming 'the devil.'"*

**Predicted summary:**
 *"Heidi Pratt was taken to a hospital for an undisclosed illness, her publicist says. Pratt has been competing on NBC's 'I'm a Celebrity ... Get Me Out of Here.' Pratt and her husband, Spencer, tried to quit the show earlier in the week."*

**Faithfulness verdict:  Faithful.** Every claim in the predicted summary appears in the article. The illness is correctly described as undisclosed; the show name is accurate; the attempted quit is mentioned. Nothing is invented.

**What ROUGE caught and missed:** The high ROUGE-L (0.619) correctly signals a high-quality summary here. The model's output is essentially a near-extractive copy of three sentences, so surface n-gram overlap is naturally high. ROUGE captures this well. What it does not capture is that the model contributed essentially no compression or abstraction — it reproduced the article nearly verbatim. A genuinely good abstractive summary might score lower on ROUGE while communicating more efficiently.

---

### 3.2 Mid ROUGE-L: NEWS_0031 (ROUGE-L = 0.484)

**Article excerpt:**
 *"It can be tough to pinpoint exactly what the term 'personal brand' means... Developing a personal brand can be a great get-ahead strategy for both job seekers and those looking to advance careers... 'A personal brand is what you stand for and what makes you special,' says Dan Schawbel, author of 'Me 2.0: 4 Steps to Building Your Future.'"*

**Predicted summary:**
 *"Developing a personal brand can be a great get-ahead strategy for both job seekers and those looking to advance careers. 'A personal brand is what you stand for and what makes you special,' says Dan Schawbel, author of 'Me 2.0: 4 Steps to Building Your Future.'"*

**Faithfulness verdict:  Faithful.** The claim about personal branding is taken directly from the article. The Schawbel attribution and book title are accurate.

**What ROUGE caught and missed:** The mid-range ROUGE-L (0.484) is appropriate — the summary covers the main point but omits other angles discussed in the article (visibility, internet strategy). ROUGE correctly identifies a partial but high-quality summary. Nothing hallucinated; no missing primary actors.



### 3.3 Low ROUGE-L: NEWS_0042 (ROUGE-L = 0.077)

**Article excerpt (reference summary context):**
 *Reference summary: "One high-profile film producer has fired hundreds of personal assistants. Naomi Campbell's treatment of her employees has landed her in court. And would you really want to answer to Simon Cowell or Al Capone?"*

**Predicted summary:**
 *"New grads are looking for jobs near their college or hometowns. Indianapolis, Philadelphia and Cincinnati are the top cities for new grads. The list is based on the ranking of the top U.S. cities with the highest concentration of young adults."*

**Faithfulness verdict:  Not faithful — topic hallucination / wrong article mapping.** This is a stark failure. The reference summary is about working for demanding celebrity bosses (Naomi Campbell, Simon Cowell). The predicted summary is about cities for new graduates — a completely different article. Every claim in the predicted summary is potentially accurate to some other article in the corpus, but none of it is grounded in the source article for NEWS_0042.

**What ROUGE caught and missed:** The ROUGE-L of 0.077 correctly signals catastrophic failure — almost no n-gram overlap between the prediction and reference. This is ROUGE working as intended as a signal of low quality. However, ROUGE cannot diagnose *why* the summary failed. It cannot tell us whether this was a topic hallucination, a pipeline error, or a wrong article loading during evaluation. A human reading this immediately sees the summary describes a completely different article; ROUGE only sees a number near zero. This example illustrates exactly the limitation the course describes: ROUGE flags the failure but gives no information for debugging it.


## 4. Production Decision Matrix

| Scenario | Recommendation | Justification |
|---|---|---|
| Real-time app-review sentiment dashboard for trading desk | **Fine-tuning** | The 0.631 macro-F1 on in-domain app-review data is acceptable for a high-volume, low-latency dashboard, and the ~50 ms inference cost supports real-time use; the alternative (pre-trained zero-shot) would carry the same domain-shift breakdown seen in Integration 7A, where median confidence dropped to 0.574 on out-of-domain text. |
| Internal tech / entertainment news summary digest for a newsroom team | **Pre-trained inference (summarization)** | The ROUGE-1/L of 0.368/0.267 is serviceable for a digest where human editors review output before publication, and the zero training cost makes it immediately deployable; fine-tuning a summarizer would require labeled article-summary pairs that do not yet exist for this domain. |
| Domain-expert QA on legal contracts | **Fine-tuning** | The pre-trained QA model's EM of 0.344 reflects a model trained on Wikipedia-style spans, which will degrade further on dense legal language with specialized terminology; collecting even 500–1,000 labeled contract QA pairs and fine-tuning a domain-adapted checkpoint would yield substantially higher EM at the cost of a one-time labeling investment. |

## 5. What You Would Do Differently

If a labeled summarization dataset for the tech and entertainment news domain were available, the single highest-value investment would be fine-tuning the summarizer rather than relying on a CNN/DailyMail-trained checkpoint. The current model (`sshleifer/distilbart-cnn-6-6`) was trained on news articles, but its training corpus reflects a specific style of editorial summary — multi-sentence, moderately verbose, front-loaded with named entities. Tech and entertainment reporting in this corpus often leads with celebrity names, box-office figures, or product launches in ways that differ from the CNN/DM distribution. A fine-tuned checkpoint trained on even 1,000–2,000 labeled article-summary pairs from this corpus would likely recover 5–10 ROUGE-L points simply by learning the domain's summary style. Beyond ROUGE, I would invest in a faithfulness audit on the fine-tuned model's output — specifically looking for hallucinated entities and contradicted attributions, which ROUGE is blind to. The low-ROUGE failure in NEWS_0042 (where the model produced a summary about new-graduate job cities for an article about celebrity assistants) suggests a pipeline robustness problem that would need to be caught by an automated faithfulness classifier, not by ROUGE alone.

## 6. Limits of the Evaluation

The most consequential limit of these numbers is that **ROUGE does not measure faithfulness**, and faithfulness is the property that matters most in any production deployment of a summarization system. As demonstrated in Section 3.3, a model can produce a summary with ROUGE-L near zero because it has described a completely different article — but ROUGE cannot distinguish this from a merely paraphrastic summary that covers the right article poorly. In a newsroom digest use case (Section 4), a summary that attributes the wrong facts to the wrong people is more damaging than a summary that is stylistically imperfect. The faithfulness check in Section 3 covered only three summaries; a production-grade evaluation would require auditing at least 30–50 examples with a structured taxonomy of error types.

The second important limit is that **EM and token-F1 for QA do not capture calibration**. The model achieved EM of 0.344 and F1 of 0.461, but these numbers say nothing about how confident the model was on the answers it got wrong. In a domain-expert QA system for legal contracts (Section 4), a model that is 80% accurate but outputs high-confidence scores on its 20% of wrong answers is far more dangerous than one that hedges appropriately. None of the metrics collected here — macro-F1, ROUGE, EM, F1 — include confidence calibration, so they provide an incomplete picture of readiness for any high-stakes production deployment.
---

<!--
Section 7 below is **optional** — only required if you complete one or more challenge tiers (see the integration's learner guide → "Challenge Extensions").
- Tier 1 — Cross-Modal Speech-to-Text → fill in Section 7.1
- Tier 3 — Summarizer Pareto Frontier → fill in Section 7.2
- Tier 2 — Faithfulness Audit at Scale → rewrites Section 3 above (does NOT add to Section 7)
Delete this Section 7 block if you are not completing any challenge tier.
-->

## 7. Challenge Extensions (optional)

### 7.1 — Cross-Modal Observation (Tier 1, if completed)

_(your paragraph + 3-clip "what the model heard wrong" table; also add a new row to the Section 1 comparison table using your corpus WER from `asr_metrics.json`)_

### 7.2 — Multi-Model Production Selection (Tier 3, if completed)

_(your Pareto-plot embed or precise prose description + per-scenario model recommendations grounded in measured ROUGE-L / latency from `model_comparison.csv`)_
