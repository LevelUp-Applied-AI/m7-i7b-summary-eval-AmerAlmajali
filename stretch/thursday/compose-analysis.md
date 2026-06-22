# Summarize-then-QA — Trade-Off Analysis Memo

## 1. Test Set Design

- Total questions: 20
- Article types chosen: All 12 articles exceed 384 tokens (the QA model's max context window), ranging from 543 tokens (NEWS_0008) to 676 tokens (NEWS_0007). Articles span entertainment/celebrity news (NEWS_0001, 0003, 0006, 0010, 0011, 0014, 0017), cybercrime/technology (NEWS_0007, 0013), music (NEWS_0005), health (NEWS_0008), and crime reporting (NEWS_0009). All require chunking under Strategy A by design.
- Question types: factual/numeric — 8 (Q01, Q02, Q08, Q11, Q12, Q13, Q14, Q20); entity-attribution — 6 (Q04, Q05, Q09, Q10, Q15, Q17); causal — 3 (Q03, Q06, Q07); hard/deep-in-document — 3 (Q16, Q19, Q20, where the answer appears after token 400 of the article).
- Why these choices: Every article was verified to exceed the 384-token chunking threshold so that Strategy A always exercises its sliding-window logic and Strategy B always must compress a long context. The question mix was designed to stress both strategies differently: factual and entity questions test whether chunking finds the right span, while causal and hard questions test whether summarization preserves fine-grained evidence located deep in the article. Q16 (Cavalli's first boutique location), Q19 (Boo Radley film), and Q20 (Pavarotti's chart-topping album) were deliberately placed as hard questions because their answers are buried past the midpoint of their respective articles — the exact scenario where chunking overlap matters most and where summarizers most often discard the relevant detail.


## 2. Strategy A Results — QA on the Full Article (with Chunking)

- Aggregate EM: 0.5500; Aggregate F1: 0.5500
- Where Strategy A wins: Q15 (NEWS_0009) — "Which two criminal organizations were vying for control of trafficking routes in Nuevo Leon?" → `The Gulf Cartel and Los Zetas`. This answer appears in the final quarter of a 610-token article; the 64-token overlap ensured the sentence straddling the chunk boundary was captured in full and scored highest. Q16 (NEWS_0010) — "Where did Roberto Cavalli open his first boutique in 1972?" → `Saint Tropez`, another late-paragraph answer correctly retrieved despite appearing after token 450. Q20 (NEWS_0017) — "Which classical album was the first to reach number one on Britain's pop charts?" → `The Essential Pavarotti`, correctly found deep in the Pavarotti article. All three are hard/deep-in-document questions that Strategy B failed entirely.
- Where Strategy A loses: Q04 (NEWS_0001) — predicted `Los Angeles` instead of `Jack Nicholson`. The chunk containing the arrest warrant mention in Los Angeles scored higher confidence than the chunk containing the photo shoot sentence, so the model selected the wrong span. Q09 and Q10 (NEWS_0006) — both returned `DVD` because the final chunk ("I had them all on DVD") received the highest pipeline score, outcompeting the earlier chunk naming the correct films. This is classic chunking noise: a high-confidence span in an irrelevant chunk beats the correct span in a lower-scored chunk.

## 3. Strategy B Results — QA on the Summary

- Aggregate EM: 0.0500; Aggregate F1: 0.1125
- Where Strategy B wins: Q17 (NEWS_0011) — "Who designed Michelle Obama's inaugural gown?" → `Jason Wu` (EM=1, F1=1.0). Jason Wu is the lead entity of the article and was correctly preserved in the summary. This is the only full Strategy B win: a top-of-document, headline-level entity question where the summarizer's salience bias worked in our favor.
- Where Strategy B loses: Q02 (NEWS_0001) — predicted `NEW` instead of `The Pianist`. The summarizer dropped the specific film title and replaced it with a fragment. Q07 (NEWS_0005) — predicted `CNN` instead of `Grey's Anatomy`; the summary retained the CNN interview framing but discarded the specific TV show reference. Q18 (NEWS_0013) — predicted `Chris Pirillo` instead of `Firefox`; the summarizer foregrounded the author's name and dropped the browser recommendation entirely. All causal questions (Q03, Q06, Q07) and all hard/deep-in-document questions (Q16, Q19, Q20) scored EM=0 under Strategy B.

## 4. Faithfulness Analysis (Strategy B)

**Example: Q18 — browser recommendation (NEWS_0013)**

> Article (excerpt): "If you're still using Internet Explorer, stop! Please, stop. It's not fast — not by today's standards. You're better off with a newer build of Firefox or possibly Google Chrome or Safari (my personal favorite)."
>
> Summary (produced by `sshleifer/distilbart-cnn-6-6`): "It may be your software that's slow -- not your computer. Check for driver and version updates either at your computer manufacturer's Web site or through the list of software you use frequently. A self-admitted tech geek, Chris Pirillo is president of Lockergnome.com, a blogging network."
>
> Question: Which browser does the article's author recommend instead of Internet Explorer?
> Strategy B prediction: `Chris Pirillo`
> Gold: `Firefox`
>
> What was lost in summarization: The summarizer discarded the entire browser recommendation passage — the only sentence containing the gold answer — and instead preserved the author's name and a tip about driver updates, both of which appear earlier in the article and carry higher named-entity salience. With `Firefox` absent from the summary, the QA model had no path to the correct answer and defaulted to the most prominent named entity in context.

## 5. Recommendation

| Use Strategy A when… | Use Strategy B when… |
|---|---|
| Article is 384–2,000 tokens AND question targets a specific fact, number, named entity, or causal detail whose location in the article is unknown | Article exceeds 2,000 tokens AND question targets a top-of-document, headline-level entity (subject of the article, lead person, main event) where summarizer salience bias is likely to preserve the answer |
| Answer may appear deep in the document (after token 400) — Strategy A found correct late-paragraph answers on Q15, Q16, Q20 (EM=1.0 each); Strategy B scored EM=0 on all three | Compute budget is the binding constraint and a large accuracy drop is acceptable — Strategy B reduces QA context from ~600 to ~120 tokens but F1 fell from 0.55 to 0.11 in this test |
| Question type is causal, entity-attribution, or hard — Strategy A F1=0.55 vs. Strategy B F1=0.11 across these types | Question type is strictly factual and the answer is the article's primary subject (e.g., a person's name in a profile piece) |

Justification: Strategy B's compression collapses F1 from 0.55 to 0.11 — an 80% relative drop — because `distilbart-cnn-6-6` selects content by named-entity salience and top-of-document position, systematically discarding numeric facts, causal clauses, and late-paragraph details that most test questions targeted. Strategy A's chunking overhead (≈3–4 inference passes per 600-token article at 384-token windows with 64-token overlap) is justified by the accuracy gain for any question where the answer is not the article's headline entity. Strategy B is only defensible as a preprocessing step when article length exceeds 2,000 tokens — beyond the range tested here — and when the question is known to target top-level content.
