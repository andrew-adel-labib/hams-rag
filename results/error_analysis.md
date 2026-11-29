# Error analysis

Candidates are flagged automatically from `generation_outputs_<profile>.jsonl` (`scripts/error_analysis.py`); the root causes and fixes are written by hand after reading each example.

| Category | base (n=330) | finetuned (n=330) |
|---|---|---|
| Wrong document retrieved | 47 | 37 |
| Correct retrieval but hallucinated answer | 51 | 42 |
| Missing or incorrect citations | 83 | 73 |
| Language drift (answered in the wrong language) | 4 | 3 |
| Incorrect handling of mixed Arabic/English queries | 0 | 1 |
| Conversation memory failure (lost reference, wrong rewrite) | 23 | 24 |
| Wrong numbers, dates, prices, names, or negation | 58 | 48 |
| Untranslated Arabic or English text in the wrong-language output | 6 | 3 |
| "Not found" cases handled incorrectly | 23 | 40 |


Counts are automatic flags: one answer can fall into several categories, and flags include false positives.
Every example below was read; 7 of the 25 are flag errors from the judge or the heuristics (R6), and their
entries say so.

## Root causes, by impact

| # | Root cause | Evidence | Status |
|---|---|---|---|
| R1 | **The fine-tuned generator over-abstains.** Its NOT_FOUND sentinel fires on compound, mixed-script and follow-up questions whose answer is in the context. | False abstentions 5.9% → 9.5% (Smart AI) and 12.1% → 22.7% (Interactive); "not found" flags 23 → 40; not-found F1 0.571 → 0.419; 1 of 10 unanswerable questions now answered. | Open; highest priority |
| R2 | **Fine-tuned answers are short, with one citation**, because the SFT targets end with a single `[1]`. | Reference overlap up (chrF 36.7 → 47.6, ROUGE-L 0.355 → 0.482, BLEU 13.3 → 25.6), but judge answer relevance 0.875 → 0.766, citation recall 0.834 → 0.736, citation precision 0.857 → 0.740. Answers match the references' style and leave out secondary facts; the human evaluation decides which style is preferred. | Open |
| R3 | **The LLM rewriter hurts retrieval** compared with not rewriting: it switches the language to English and picks wrong antecedents. | Interactive nDCG@10, base / fine-tuned: raw query 0.771 / 0.834, rewritten 0.626 / 0.676, gold rewrite 0.815 / 0.910. Fine-tuning improved the rewriter (+0.050; rewrite chrF 13.2 → 33.0) but not past the raw query. | Open; cheap fix: retrieve with raw + rewritten query and fuse |
| R4 | **Same-language bias in cross-lingual retrieval.** | Fixed mostly by the fine-tuned reranker: cross-lingual nDCG@10 0.705 → 0.811 (p = 0.0005); overall Recall@1 0.677 → 0.784. The fine-tuned embedder alone changed nothing measurable (dense nDCG@10 0.820 → 0.823; MIRACL-ar 0.900 → 0.893). | Mostly fixed |
| R5 | **Candidates lost before reranking.** Equal-weight RRF with a weak BM25 (cross-lingual Recall@5 0.15) pushes positives out of the fused top 20. | Fine-tuned: hybrid Recall@20 0.937 vs dense Recall@20 0.965, and hybrid_rerank Recall@5 = Recall@20 = 0.937, i.e. the reranker sits at that ceiling. | Open; rerank the union of dense top 20 and BM25 top 10, or weight dense higher (ceiling → 0.965) |
| R6 | **Evaluation artefacts.** | Eastern Arabic digits judged unsupported; answers too short for language detection; the negation heuristic misreads "excluding" and "لا رسوم". They affect both profiles. | Fix in the evaluation code |
| R7 | **Inconsistent knowledge bank across language versions.** | Custom lighting installation: at least 7 days (Arabic policy) vs up to 48 h (English FAQ). No model can be right against both. | Conflict detection at ingestion |

## Wrong document retrieved

### Example 1 (base, smart_ai_search, bucket `xl_en2ar`)

- **Query:** How many days does it take to install custom lighting?
- **Gold chunks:** ['t014_t014_lighting_ar#1']
- **Retrieved (LLM context):** ['t064_t064_lighting_faq_en#1']
- **Answer:** Up to 48 hours for installation [1].
- **Reference:** Regular lighting installation costs 500 SAR, electrical lighting 100 SAR, and custom installations take at least 7 days. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** Standard lighting fixtures take up to 24 hours, while custom fixtures take up to 48 hours. [1]
- **Root cause:** Same-language bias in a bilingual knowledge bank. The English question matches the English lighting FAQ (t064) more strongly than the Arabic policy (t014) that holds the answer. The two documents also disagree (custom installation: at least 7 days in t014, up to 48 h in t064), so the answer is faithful to its context (faithfulness 1.0) and still wrong. The fine-tuned system makes the same mistake.
- **Fix / status:** Open. (a) Ingestion-time conflict check for same-topic documents across languages: the knowledge bank itself is inconsistent here (R7). (b) For cross-lingual queries, admit at least one candidate per language to the reranker.

### Example 2 (base, smart_ai_search, bucket `xl_en2ar`)

- **Query:** What is the minimum and maximum value for an item in a gift registry?
- **Gold chunks:** ['t018_t018_gift_registry_ar#1']
- **Retrieved (LLM context):** ['t068_t068_gift_registry_en#0', 't068_t068_gift_registry_en#1']
- **Answer:** Not found in the knowledge bank.
- **Reference:** The minimum value for an item in a gift registry is 500 SAR, and the maximum is 1000 SAR. A maximum of 3 items is allowed. [1]
- **Signals:** faithfulness=None, language_correct=1.0, number_accuracy=None, not_found=True
- **finetuned on the same query:** Each item in a gift registry must be between 500 SAR and 1000 SAR, with a maximum of 3 items per customer. [1]
- **Root cause:** Same-language bias: the English gift-registry document (t068) has no value limits, the Arabic one (t018) does. Base retrieval put only the English chunks into the context, so the generator correctly said "not found" for what it was given.
- **Fix / status:** Fixed by fine-tuning: the fine-tuned reranker puts t018 into the context and the answer is complete (500–1000 SAR, at most 3 items). Cross-lingual nDCG@10 0.705 → 0.811 (p = 0.0005), R4.

### Example 3 (base, smart_ai_search, bucket `xl_ar2en`)

- **Query:** ما الذي يجب أن أتحقق منه عند فتح العبوة؟
- **Gold chunks:** ['t029_t029_assembly_instructions_en#0']
- **Retrieved (LLM context):** ['t004_t004_assembly_ar#0']
- **Answer:** يجب أن تستغرق عملية تركيب الخزينة حوالي 30 دقيقة إلى ساعة، ويُنصح بتخصيص 5 إلى 10 دقائق إضافية لقراءة التعليمات بعناية [1].
- **Reference:** افتح العبوة خلال 10 دقائق وتحقق من الأضرار أو القطع المفقودة. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** يجب فك العبوة خلال 10 دقائق من التسليم وفحص جميع المكونات للضرر أو المفقود. [1]
- **Root cause:** The same bias in the other direction (Arabic question, English gold): base ranked the Arabic assembly document t004 first and answered a different question (assembly time).
- **Fix / status:** Fixed by fine-tuning (correct answer: open the package within 10 minutes and check for damaged or missing parts).


## Correct retrieval but hallucinated answer

### Example 1 (base, smart_ai_search, bucket `ar`)

- **Query:** هل سعر الباقة المؤسسية يشمل الضريبة؟
- **Gold chunks:** ['pricing_mixed#1']
- **Retrieved (LLM context):** ['pricing_mixed#1', 't060_t060_invoicing_vat_ar#1']
- **Answer:** لا، سعر الباقة المؤسسية لا يشمل الضريبة، حيث يُحسب السعر دون الضريبة ويعتمد على القيمة المُعلَنَة للمنتج، وتم تطبيق الضريبة المضافة بنسبة 15% على جميع المبيعات، باستثناء الطلبات التي تقل قيمتها عن 10,000 ريال [1][2].
- **Reference:** الباقة المؤسسية من 4,500 ريال شهريًا بالاشتراك السنوي أو 5,200 ريال بالاشتراك الشهري، غير شاملة ضريبة 15%. [1]
- **Signals:** faithfulness=0.8, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** الباقة تبدأ من 4,500 ريالًا سنويًا أو 5,200 ريالًا شهريًا، ولا تشمل الضريبة. [1]
- **Root cause:** Context blending. The second chunk (VAT invoicing policy) passed the relevance gate, and the base generator merged its rule ("except orders under 10,000 SAR") into the enterprise-package answer, where it does not apply.
- **Fix / status:** Fixed by the generator LoRA (RAFT-style training with distractor chunks): the fine-tuned answer uses only the package chunk and is correct and complete. Further guard: a higher `keep_min_relevance`, so weakly related chunks are not sent.

### Example 2 (base, smart_ai_search, bucket `ar`)

- **Query:** كم رسوم الاستلام من المتجر خارج الرياض؟
- **Gold chunks:** ['t005_t005_pickup_ar#1']
- **Retrieved (LLM context):** ['t005_t005_pickup_ar#1', 'delivery_en#0', 'delivery_en#2', 'returns_ar#2']
- **Answer:** 50 ريالًا [1].
- **Reference:** لا رسوم في الرياض وجدة، أما في المدن الأخرى فتُخصم 50 ريالًا، وإذا تم استلام المنتج بعد 14 يومًا تُخصم 75 ريالًا. [1]
- **Signals:** faithfulness=0.5, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** رسوم استلام 50 ريالًا، وإذا كان الاستلام بعد 14 يومًا تخصم 75 ريالًا كرسوم إضافية. [1]
- **Root cause:** Not a hallucination: "50 riyals" is supported by the gold chunk. The judge scored faithfulness 0.5, apparently counting the missing condition (75 riyals after 14 days) against it; the real defect is incompleteness.
- **Fix / status:** Flag is a false positive (judge noise, R6). The fine-tuned answer includes both fees.

### Example 3 (base, smart_ai_search, bucket `ar`)

- **Query:** كم مدة ضمان منتجات الإضاءة؟
- **Gold chunks:** ['t014_t014_lighting_ar#0']
- **Retrieved (LLM context):** ['t014_t014_lighting_ar#0', 't064_t064_lighting_faq_en#0', 't039_t039_lighting_faq_en#0', 't064_t064_lighting_faq_en#1']
- **Answer:** ضمان منتجات الإضاءة يمتد لـ ٢٤ شهرًا [1].
- **Reference:** ضمان منتجات الإضاءة 24 شهرًا، وضمان الأجزاء المكسورة 12 شهرًا، وضمان الإصلاحات الصغيرة 3 أشهر. [1]
- **Signals:** faithfulness=0.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** ضمان منتجات الإضاءة يمتد لـ 24 شهرًا، وضمان الأجزاء المكسورة لـ 12 شهرًا، وضمان الإصلاحات الصغيرة لـ 3 أشهر. [1]
- **Root cause:** Judge error. "٢٤ شهرًا" is correct, but written in Eastern Arabic digits while the source says "24"; the judge marked the claim unsupported (faithfulness 0.0). The deterministic number check normalizes digits and scores it 1.0. The base answer is also incomplete (it omits the 12- and 3-month terms).
- **Fix / status:** Evaluation fix: normalize digits in the judge's inputs (R6). The fine-tuned generator writes Western digits as in the source and gives all three terms.


## Missing or incorrect citations

### Example 1 (base, smart_ai_search, bucket `ar`)

- **Query:** هل سعر الباقة المؤسسية يشمل الضريبة؟
- **Gold chunks:** ['pricing_mixed#1']
- **Retrieved (LLM context):** ['pricing_mixed#1', 't060_t060_invoicing_vat_ar#1']
- **Answer:** لا، سعر الباقة المؤسسية لا يشمل الضريبة، حيث يُحسب السعر دون الضريبة ويعتمد على القيمة المُعلَنَة للمنتج، وتم تطبيق الضريبة المضافة بنسبة 15% على جميع المبيعات، باستثناء الطلبات التي تقل قيمتها عن 10,000 ريال [1][2].
- **Reference:** الباقة المؤسسية من 4,500 ريال شهريًا بالاشتراك السنوي أو 5,200 ريال بالاشتراك الشهري، غير شاملة ضريبة 15%. [1]
- **Signals:** faithfulness=0.8, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** الباقة تبدأ من 4,500 ريالًا سنويًا أو 5,200 ريالًا شهريًا، ولا تشمل الضريبة. [1]
- **Root cause:** Over-citation: [2] (VAT invoicing policy) supports only the misapplied exception (see the context-blending example above).
- **Fix / status:** Fixed by fine-tuning (one correct citation).

### Example 2 (base, smart_ai_search, bucket `dialect`)

- **Query:** بكم الباقة المؤسسية بالشهر؟
- **Gold chunks:** ['pricing_mixed#1']
- **Retrieved (LLM context):** ['pricing_mixed#1']
- **Answer:** الباقة المؤسسية تبدأ من 5,200 ريال شهريًا [1].
- **Reference:** الباقة المؤسسية من 4,500 ريال شهريًا بالاشتراك السنوي أو 5,200 ريال بالاشتراك الشهري، غير شاملة ضريبة 15%. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** الباقة المؤسسية تبدأ من 4,500 ريال شهريًا عند الاشتراك السنوي، أو 5,200 ريال شهريًا عند الاشتراك الشهري. [1]
- **Root cause:** The citation is correct; the flag comes from incompleteness. "بالشهر" is ambiguous (monthly plan vs. per-month price of the annual plan) and base gave only 5,200 SAR.
- **Fix / status:** No citation fix needed. The fine-tuned answer gives both prices.

### Example 3 (base, smart_ai_search, bucket `xl_en2ar`)

- **Query:** How long is the warranty for lighting products?
- **Gold chunks:** ['t014_t014_lighting_ar#0']
- **Retrieved (LLM context):** ['t014_t014_lighting_ar#0', 't064_t064_lighting_faq_en#0', 't039_t039_lighting_faq_en#0', 't064_t064_lighting_faq_en#1']
- **Answer:** The warranty for lighting products is 24 months [1][2][3]. Broken parts are covered for 12 months [1], and minor repairs are covered for 3 months [1]. Contact customer service on 920001234 for questions [4].
- **Reference:** Lighting products are covered by a 24-month warranty, broken parts by 12 months, and minor repairs by 3 months. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** Lighting products come with a 2-year warranty, and broken parts are covered for 12 months. [1]
- **Root cause:** Two opposite failures. Base pads citations (the first claim cites [1][2][3], two of which do not state the warranty terms) and adds an unrelated phone number from [4]. Fine-tuned gives one citation and a shorter answer that drops the 3-month minor-repair term. The SFT targets nearly always end with a single "[1]" (see the references in this file), so the LoRA learned one-citation, single-fact answers. This explains most of the citation-recall drop (0.834 → 0.736) and part of the answer-relevance drop (R2).
- **Fix / status:** Open. Rebuild SFT targets so multi-fact answers cite each sentence and include multi-chunk answers; filter targets for completeness with the judge.


## Language drift (answered in the wrong language)

### Example 1 (base, smart_ai_search, bucket `mixed`)

- **Query:** كم سعر الـ Interior Design Add-on؟
- **Gold chunks:** ['pricing_mixed#2']
- **Retrieved (LLM context):** ['pricing_mixed#2']
- **Answer:** 900 ريال [1].
- **Reference:** 900 ريال لكل مشروع. [1]
- **Signals:** faithfulness=1.0, language_correct=0.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** Interior Design Add-on costs 900 SAR per project. [1]
- **Root cause:** Detector artefact: the base answer "900 ريال [1]" is Arabic and correct, but too short for reliable language detection. Note that the fine-tuned answer switched to English for this mixed query (English product name). The mixed-query policy accepts both, but Arabic is the better reply to an Arabic-framed question.
- **Fix / status:** Evaluation: do not score language below about 4 words (R6). Product: weight Arabic function words when an Arabic query embeds an English term.

### Example 2 (base, interactive, bucket `ar`)

- **Query:** وماذا عن Step 2: Attaching the Base Frame؟
- **Rewritten:** What is the step to attach the base frame?  (gold: كم مسمار مطلوب لتركيب الإطار الأساسي؟)
- **Gold chunks:** ['t029_t029_assembly_instructions_en#1']
- **Retrieved (LLM context):** ['t029_t029_assembly_instructions_en#1', 't079_t079_assembly_instructions_en#1', 't029_t029_assembly_instructions_en#2']
- **Answer:** Step 2: Attaching the Base Frame takes no more than 10 minutes [1]. Ensure the frame is level on the floor [1].
- **Reference:** استخدم 4 مسامير لتركيب الإطار الأساسي خلال 10 دقائق. [1]
- **Signals:** faithfulness=1.0, language_correct=0.0, number_accuracy=0.0, not_found=False
- **finetuned on the same query:** Not found in the knowledge bank.
- **Root cause:** A mixed follow-up whose only content words are an English heading. The base rewriter translated it into English and lost the intent from the history (gold: how many screws); the generator then answered in English, the language of the rewrite and of the context.
- **Fix / status:** Open for both profiles (fine-tuned answers "not found" here). Take the response language from the user's original turn, not from the rewrite, and pass it explicitly to the generator; add language-preserving rewrites of mixed follow-ups to the rewriter data (R3).

### Example 3 (base, interactive, bucket `ar`)

- **Query:** وماذا عن Step 2: Attaching the Base Frame؟
- **Rewritten:** What is the time required to attach the base frame?  (gold: كم مسمار مطلوب لتركيب الإطار الأساسي؟)
- **Gold chunks:** ['t029_t029_assembly_instructions_en#1']
- **Retrieved (LLM context):** ['t029_t029_assembly_instructions_en#1', 't079_t079_assembly_instructions_en#1', 't029_t029_assembly_instructions_en#2']
- **Answer:** Step 2: Attaching the Base Frame takes no more than 10 minutes [1].
- **Reference:** استخدم 4 مسامير لتركيب الإطار الأساسي خلال 10 دقائق. [1]
- **Signals:** faithfulness=0.5, language_correct=0.0, number_accuracy=0.0, not_found=False
- **finetuned on the same query:** Attaching the base frame takes no more than 10 minutes. [1]
- **Root cause:** The same turn in a second sample: English answer to an Arabic turn, and the intent (number of screws) is lost.
- **Fix / status:** As above. The fine-tuned profile also answers in English here.


## Incorrect handling of mixed Arabic/English queries

### Example 1 (finetuned, smart_ai_search, bucket `mixed`)

- **Query:** ما هي المدة القصوى لتنظيف السجاد و هل هناك خصم على pricing عند تسليمه مبكرًا؟
- **Gold chunks:** ['t016_t016_rug_cleaning_mixed#0']
- **Retrieved (LLM context):** ['t016_t016_rug_cleaning_mixed#0', 't016_t016_rug_cleaning_mixed#1', 't066_t066_rug_cleaning_ar#0', 't041_t041_rug_cleaning_mixed#0', 't066_t066_rug_cleaning_ar#1']
- **Answer:** لم أجد إجابة لهذا السؤال في قاعدة المعرفة.
- **Reference:** تستغرق عملية تنظيف السجاد 24 ساعة كحد أقصى، ويمكنك الاستفادة من خصم 10% إذا تم تسليم السجاد قبل 10 أيام من الموعد المحدد. [1]
- **Signals:** faithfulness=None, language_correct=1.0, number_accuracy=None, not_found=True
- **base on the same query:** تستغرق عملية تنظيف السجاد 24 ساعة كحد أقصى [1]. وتُمنح خصم قدره 10% على التكلفة إذا تم تسليم السجاد قبل 10 أيام من التسليم المحدد [1].
- **Root cause:** Over-abstention by the fine-tuned generator on a compound question (duration + discount). The gold chunk was ranked first and the base model answered both parts; the fine-tuned model returned its NOT_FOUND sentinel. The LoRA was trained to emit NOT_FOUND when the context does not support the answer, and it now also fires on two-part, mixed-script and follow-up questions. This is the main regression (R1): false abstentions rose from 5.9% to 9.5% (Smart AI) and from 12.1% to 22.7% (Interactive).
- **Fix / status:** Open, highest priority. (1) SFT data with compound and partially answerable questions answered part by part. (2) A guard: when the top calibrated reranker relevance is well above τ and the model still returns NOT_FOUND, regenerate once without the sentinel instruction (costs one extra call, only on abstentions).


## Conversation memory failure (lost reference, wrong rewrite)

### Example 1 (base, interactive, bucket `en`)

- **Query:** Does it include free installation?
- **Rewritten:** How much is the free installation fee for bedroom sets?  (gold: What benefits come with the Enterprise Plan?)
- **Gold chunks:** ['pricing_mixed#1']
- **Retrieved (LLM context):** ['installation_ar#1']
- **Answer:** The installation is not free, but it includes specific charges based on the product type. [1]
- **Reference:** A 15% discount, a dedicated account manager and free office-furniture installation. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** Installation is free in Riyadh, Jeddah, and Dammam, and costs 200 SAR in other cities. [1]
- **Root cause:** Wrong antecedent. "it" refers to the Enterprise Plan from the previous turn, but the rewriter attached it to "installation" (the follow-up's only content word) and to bedroom sets, so retrieval went to the installation policy.
- **Fix / status:** Open. Give the rewriter the previous rewritten query (an explicit entity), not only truncated answers, and add pronoun-to-plan cases to its training data. Retrieve with both the raw and the rewritten query and fuse them (R3).

### Example 2 (base, interactive, bucket `ar`)

- **Query:** وهل تشمل التركيب المجاني؟
- **Rewritten:** How much is the installation fee for bedroom sets?  (gold: ما مزايا الباقة المؤسسية؟)
- **Gold chunks:** ['pricing_mixed#1']
- **Retrieved (LLM context):** ['payments_en#1']
- **Answer:** نعم، يشمل التركيب المجاني للمنتجات. [1]
- **Reference:** خصم 15% ومدير حساب مخصص وتركيب مجاني للأثاث المكتبي. [1]
- **Signals:** faithfulness=0.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** التركيب مجاني في الرياض وجدة والدمام، وفي المدن الأخرى 100 ريال. [1]
- **Root cause:** The same failure in Arabic. The base answer ("yes, free installation") is not supported by the payments chunk it cites (faithfulness 0.0). The fine-tuned rewriter makes the same antecedent error, and its answer quotes the installation fee for other cities as 100 SAR here but 200 SAR in the English twin above, so at least one of the two is unsupported.
- **Fix / status:** Open (as above). The 100 vs 200 SAR inconsistency needs checking against `installation_ar` and the knowledge bank.

### Example 3 (base, interactive, bucket `ar`)

- **Query:** وماذا عن Add-ons - الإضافات؟
- **Rewritten:** What are the Add-ons?  (gold: كم سعر خدمة التصميم الداخلي؟)
- **Gold chunks:** ['pricing_mixed#2']
- **Retrieved (LLM context):** ['pricing_mixed#2']
- **Answer:** تتضمن الإضافات خدمة التصميم الداخلي (Interior Design Add-on) برقم ENT-DSN-01، والتي تُقدّم بسعر 900 ريال لكل مشروع [1].
- **Reference:** 900 ريال لكل مشروع. [1]
- **Signals:** faithfulness=0.6666666666666666, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** التصميم الداخلي (ENT-DSN-01) بسعر 900 ريال لكل مشروع. [1]
- **Root cause:** Mostly a false positive. The right chunk was retrieved and the price is correct; the rewrite ("What are the Add-ons?") is less specific than the gold and switched to English, but retrieval still worked. Faithfulness 0.67 reflects the extra product code, which is in the source.
- **Fix / status:** No fix needed for this item; the rewriter's language switch is tracked under R3.


## Wrong numbers, dates, prices, names, or negation

### Example 1 (base, smart_ai_search, bucket `ar`)

- **Query:** هل سعر الباقة المؤسسية يشمل الضريبة؟
- **Gold chunks:** ['pricing_mixed#1']
- **Retrieved (LLM context):** ['pricing_mixed#1', 't060_t060_invoicing_vat_ar#1']
- **Answer:** لا، سعر الباقة المؤسسية لا يشمل الضريبة، حيث يُحسب السعر دون الضريبة ويعتمد على القيمة المُعلَنَة للمنتج، وتم تطبيق الضريبة المضافة بنسبة 15% على جميع المبيعات، باستثناء الطلبات التي تقل قيمتها عن 10,000 ريال [1][2].
- **Reference:** الباقة المؤسسية من 4,500 ريال شهريًا بالاشتراك السنوي أو 5,200 ريال بالاشتراك الشهري، غير شاملة ضريبة 15%. [1]
- **Signals:** faithfulness=0.8, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** الباقة تبدأ من 4,500 ريالًا سنويًا أو 5,200 ريالًا شهريًا، ولا تشمل الضريبة. [1]
- **Root cause:** Real error: "10,000 SAR" comes from the VAT chunk, not the package chunk (context blending, see above).
- **Fix / status:** Fixed by fine-tuning.

### Example 2 (base, smart_ai_search, bucket `xl_en2ar`)

- **Query:** Does the enterprise price include VAT?
- **Gold chunks:** ['pricing_mixed#1']
- **Retrieved (LLM context):** ['pricing_mixed#1']
- **Answer:** No, the enterprise price does not include VAT 15% [1].
- **Reference:** From 4,500 SAR per month on an annual plan or 5,200 SAR monthly, excluding 15% VAT. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** Enterprise plan starts at 4,500 SAR annually or 5,200 SAR monthly, excluding VAT 15%. [1]
- **Root cause:** False positive of the negation heuristic: the answer says "does not include VAT", the source "excluding 15% VAT"; same meaning, different negation form. The base answer is correct but omits the prices.
- **Fix / status:** Evaluation: treat "excluding" / "غير شاملة" as negation (R6). The fine-tuned answer is complete.

### Example 3 (base, smart_ai_search, bucket `ar`)

- **Query:** كم رسوم الاستلام من المتجر خارج الرياض؟
- **Gold chunks:** ['t005_t005_pickup_ar#1']
- **Retrieved (LLM context):** ['t005_t005_pickup_ar#1', 'delivery_en#0', 'delivery_en#2', 'returns_ar#2']
- **Answer:** 50 ريالًا [1].
- **Reference:** لا رسوم في الرياض وجدة، أما في المدن الأخرى فتُخصم 50 ريالًا، وإذا تم استلام المنتج بعد 14 يومًا تُخصم 75 ريالًا. [1]
- **Signals:** faithfulness=0.5, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** رسوم استلام 50 ريالًا، وإذا كان الاستلام بعد 14 يومًا تخصم 75 ريالًا كرسوم إضافية. [1]
- **Root cause:** False positive: the source opens with "لا رسوم" (no fee in Riyadh and Jeddah) and the answer has no negation, so the heuristic fires. The number is correct; the answer is incomplete (see above).
- **Fix / status:** Evaluation: compare negation only within the sentence that supports the cited number (R6).


## Untranslated Arabic or English text in the wrong-language output

### Example 1 (base, smart_ai_search, bucket `xl_ar2en`)

- **Query:** ما المعايير السلامة التي يجب أن تلتزم بها الأثاث للأطفال؟
- **Gold chunks:** ['t040_t040_children_safety_en#0']
- **Retrieved (LLM context):** ['t040_t040_children_safety_en#0', 't065_t065_children_furniture_safety_en#1', 't015_t015_safety_ar#0', 't040_t040_children_safety_en#1', 't015_t015_safety_ar#1']
- **Answer:** المعايير السلامة التي يجب أن تلتزم بها الأثاث للأطفال هي معايير مثل BS EN ٧١ وASTM F٩٦٣ [1]. يجب أن يحتوي الأثاث على حواف مCircular، ولون غير سام، ويعمل على اختبار استقرار بوزن 50 كجم [2]. كما يجب أن يلتزم الأثاث الذي يبلغ ارتفاعه 50 سم أو أكثر بتركيبه على الجدار باستخدام حزمة تثبيت مجانية [3]. يجب على العميل إكمال تركيب الأثاث في غضون ٤٨ ساعة من الاستلام [4].
- **Reference:** يجب أن يلتزم الأثاث للأطفال بمعايير ASTM F1404 لضمان أمان الأطفال من سن 18 شهرًا إلى 24 شهرًا. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** يجب أن يحتوي الأثاث للأطفال على حواف مُدورة وطلاء غير سام ويمر باختبار الاستقرار بوزن 50 كجم مطبّق على قمة الأثاث. [1]
- **Root cause:** Translating an English source into Arabic on the fly, the base generator leaves an English fragment inside an Arabic word ("مCircular") and writes Eastern Arabic digits inside standard names (BS EN ٧١, ASTM F٩٦٣). It also stitches four chunks together and misses the standard the reference asks for (ASTM F1404).
- **Fix / status:** Fluency fixed by fine-tuning (clean Arabic; untranslated share 0.76% → 0%), but the fine-tuned answer still omits ASTM F1404 (completeness, R2).

### Example 2 (base, smart_ai_search, bucket `dialect`)

- **Query:** الأثاث للأطفال متبع معايير السلامة؟
- **Gold chunks:** ['t040_t040_children_safety_en#0']
- **Retrieved (LLM context):** ['t015_t015_safety_ar#0', 't040_t040_children_safety_en#0', 't065_t065_children_furniture_safety_en#1', 't065_t065_children_furniture_safety_en#0', 't040_t040_children_safety_en#1']
- **Answer:** نعم، الأثاث للأطفال معتمد وفقًا للمعايير الدولية مثل BS EN ٧١ وASTM F٩٦٣ [1]. كما أن جميع منتجات الأثاث للأطفال يجب أن تتوافق مع معايير السلامة مثل ASTM F1404 [2]. كما أن الأثاث للأطفال يجب أن يحتوي على حواف مCircular ولون غير سام ويدخل في اختبار استقرار [3]. كما أن الأثاث للأطفال يجب أن يُثبّت على الجدار إذا كان ارتفاعه 50 سم أو أكثر [4].
- **Reference:** يجب أن يلتزم الأثاث للأطفال بمعايير ASTM F1404 لضمان أمان الأطفال من سن 18 شهرًا إلى 24 شهرًا. [1]
- **Signals:** faithfulness=1.0, language_correct=1.0, number_accuracy=1.0, not_found=False
- **finetuned on the same query:** يجب أن يحتوي الأثاث للأطفال على حواف مُدورة وطلاء غير سام ويمر باختبار الاستقرار بوزن 50 كجم مطبّق على قمة الأثاث. [1]
- **Root cause:** Same as example 1 (dialect phrasing of the same question).
- **Fix / status:** Same.

### Example 3 (base, interactive, bucket `ar`)

- **Query:** وماذا عن Step 2: Attaching the Base Frame؟
- **Rewritten:** What is the step to attach the base frame?  (gold: كم مسمار مطلوب لتركيب الإطار الأساسي؟)
- **Gold chunks:** ['t029_t029_assembly_instructions_en#1']
- **Retrieved (LLM context):** ['t029_t029_assembly_instructions_en#1', 't079_t079_assembly_instructions_en#1', 't029_t029_assembly_instructions_en#2']
- **Answer:** Step 2: Attaching the Base Frame takes no more than 10 minutes [1]. Ensure the frame is level on the floor [1].
- **Reference:** استخدم 4 مسامير لتركيب الإطار الأساسي خلال 10 دقائق. [1]
- **Signals:** faithfulness=1.0, language_correct=0.0, number_accuracy=0.0, not_found=False
- **finetuned on the same query:** Not found in the knowledge bank.
- **Root cause:** Duplicate of language-drift example 2 (English answer to an Arabic mixed follow-up).
- **Fix / status:** See language drift.


## "Not found" cases handled incorrectly

### Example 1 (base, smart_ai_search, bucket `xl_en2ar`)

- **Query:** What is the store pickup window?
- **Gold chunks:** ['t005_t005_pickup_ar#0']
- **Retrieved (LLM context):** ['t005_t005_pickup_ar#0', 't005_t005_pickup_ar#1', 't067_t067_rental_en#1', 't062_t062_showroom_appointment_en#0', 't047_t047_it_helpdesk_en#0']
- **Answer:** Not found in the knowledge bank.
- **Reference:** Orders can be picked up from the store within 7 days of completion. [1]
- **Signals:** faithfulness=None, language_correct=1.0, number_accuracy=None, not_found=True
- **finetuned on the same query:** Not found in the knowledge bank.
- **Root cause:** Both profiles abstain although the gold chunk is ranked first. The question is English ("pickup window"), the context Arabic ("خلال 7 أيام من اكتمال الطلب"), and the generator does not map the English phrase onto the Arabic wording.
- **Fix / status:** Open. More en→ar SFT pairs with vocabulary gaps; consider adding a translation of the question to the prompt for cross-lingual pairs.

### Example 2 (base, smart_ai_search, bucket `xl_en2ar`)

- **Query:** Are there discounts for early cleaning?
- **Gold chunks:** ['t016_t016_rug_cleaning_mixed#0']
- **Retrieved (LLM context):** ['t016_t016_rug_cleaning_mixed#0', 't066_t066_rug_cleaning_ar#1', 't041_t041_rug_cleaning_mixed#1', 't010_t010_invoicing_en#2', 't011_t011_discounts_ar#0']
- **Answer:** Not found in the knowledge bank.
- **Reference:** Rug cleaning takes a maximum of 24 hours. You can get a 10% discount if the rug is delivered 10 days before the scheduled date. [1]
- **Signals:** faithfulness=None, language_correct=1.0, number_accuracy=None, not_found=True
- **finetuned on the same query:** The cleaning process takes up to 24 hours, and a 10% discount applies if delivered 10 days before the scheduled delivery. [1]
- **Root cause:** Base false abstention on an en→ar question (gold chunk retrieved first).
- **Fix / status:** Fixed by fine-tuning (correct answer: up to 24 hours and a 10% discount).

### Example 3 (base, smart_ai_search, bucket `xl_en2ar`)

- **Query:** What is the minimum and maximum value for an item in a gift registry?
- **Gold chunks:** ['t018_t018_gift_registry_ar#1']
- **Retrieved (LLM context):** ['t068_t068_gift_registry_en#0', 't068_t068_gift_registry_en#1']
- **Answer:** Not found in the knowledge bank.
- **Reference:** The minimum value for an item in a gift registry is 500 SAR, and the maximum is 1000 SAR. A maximum of 3 items is allowed. [1]
- **Signals:** faithfulness=None, language_correct=1.0, number_accuracy=None, not_found=True
- **finetuned on the same query:** Each item in a gift registry must be between 500 SAR and 1000 SAR, with a maximum of 3 items per customer. [1]
- **Root cause:** Base retrieval failure (wrong-document example 2) surfacing as "not found".
- **Fix / status:** Fixed by fine-tuning.

