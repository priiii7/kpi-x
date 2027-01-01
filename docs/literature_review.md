# Literature review and research gap

**How this was checked.** Each of the 17 papers below was looked up on a source page (publisher, indexer, arXiv or the venue's own site) during this project, and its title, authors, venue, year and identifier were read from that page. Two identifiers I first wrote from memory were wrong (the Bertrand-Duflo-Mullainathan DOI and the author list of the data-validation paper), so every entry here uses what the page showed. Where a page did not give a field, the entry says so. The summaries of what each paper does come from the pages' abstracts where I saw one. Anything in the "strengths" and "limits" columns that goes beyond that is my own reading, marked **(my reading)**. This is a targeted review of 17 sources, not a systematic one, so a statement that something "was not found" means not found in these sources.

## 1. Papers by theme

### A. Experimentation and A/B testing (feeds `src/experiments.py`)
| Paper | What it does | Strengths | Limits for this project |
|---|---|---|---|
| Kohavi, Longbotham, Sommerfield, Henne (2009), *Controlled experiments on the web: survey and practical guide*, Data Mining and Knowledge Discovery 18, 140-181. DOI 10.1007/s10618-008-0114-1 | Practical guide to running online controlled experiments (page listed the first three authors and "et al."). | Standard reference for the field. | A practice guide; it does not give a decision rule that combines a practical threshold with a secondary metric (my reading). |
| Fabijan et al. (2019), *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners*, KDD 2019. DOI 10.1145/3292500.3330722 | Taxonomy of SRM causes with detection and prevention guidance, drawn from experience at four software companies. Only the first author was confirmed on a source page. | Turns a data-quality failure into checks a team can run. | Experience-based; no benchmark of detection rules (my reading). |
| Deng, Xu, Kohavi, Walker (2013), *Improving the sensitivity of online controlled experiments by utilizing pre-experiment data* (CUPED), WSDM 2013. DOI 10.1145/2433396.2433413 | Uses pre-experiment data to reduce variance in experiment metrics. | Increases power without more traffic. | Not implemented here; listed as future work. |
| Newcombe (1998), *Interval estimation for the difference between independent proportions: comparison of eleven methods*, Statistics in Medicine 17, 873-890. DOI 10.1002/(SICI)1097-0258(19980430)17:8<873::AID-SIM779>3.0.CO;2-I (DOI read from an index URL; the page itself did not load. The citation was confirmed in the reference list of Fagerland, Lydersen and Laake 2011.) | Compares eleven intervals for a difference of two independent proportions. | The basis for the Newcombe interval used in the A/B module. | A different 1998 Newcombe paper, on paired data, is Stat Med 17, 2635-2650. It is not the one used here. |
| Gelman and Carlin (2014), *Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors*, Perspectives on Psychological Science. DOI 10.1177/1745691614551642 | A Type S error is the chance a significant result has the wrong sign; a Type M error is how much a significant result tends to exaggerate the true effect. | Explains why significant results from noisy tests mislead. | Framed for one study; the project applies it to experiment readouts. |

### B. Anomaly detection and forecasting (feeds `src/anomaly.py`, `src/forecast.py`)
| Paper | What it does | Strengths | Limits for this project |
|---|---|---|---|
| Chandola, Banerjee, Kumar (2009), *Anomaly detection: A survey*, ACM Computing Surveys 41(3), Article 15. DOI 10.1145/1541880.1541882 | Survey of anomaly detection methods. | Maps the method families used in the ensemble. | General; says little about KPI series with weekday and holiday structure (my reading). |
| Liu, Ting, Zhou (2008), *Isolation Forest*, 8th IEEE ICDM, pp. 413-422. DOI 10.1109/ICDM.2008.17 (authors and venue from researchr, DOI from scilit) | Detects anomalies by how quickly random splits isolate a point. | Fast; needs no distribution assumption. | In this project it raised 72 holiday false-alarm days before the calendar rule, so it needs the calendar context (see `docs/evaluation_report.md`). |
| Taylor and Letham (2018), *Forecasting at Scale*, The American Statistician 72(1), 37-45. DOI 10.1080/00031305.2017.1380080 | A forecasting model with interpretable, adjustable parameters plus tools to compare forecasting procedures and flag forecasts for review. | Practical for business series; the Prophet model is one candidate here. | Prophet did not win any of the four series in this project. |

### C. Root cause analysis for KPIs (feeds `src/rca.py`)
| Paper | What it does | Strengths | Limits for this project |
|---|---|---|---|
| Bhagwan et al. (2014), *Adtributor: Revenue Debugging in Advertising Systems*, NSDI 2014. No DOI listed; ISBN 978-1-931971-09-6. https://www.usenix.org/biblio/adtributor-revenue-debugging-advertising-systems | Diagnoses unexpected changes in advertising revenue by locating the responsible factors. The page I fetched had no abstract, so the method details are from my own knowledge of the paper: it ranks dimension values by how much of the change they explain and how surprising it is. | A direct precedent for KPI root-cause localization. | Contribution is arithmetic, so it does not separate "carries the change" from "caused the change" (my reading of that method family). |
| Li et al. (2023), *Generic and Robust Root Cause Localization for Multi-Dimensional Data in Online Service Systems* (PSqueeze), arXiv 2305.03331. https://arxiv.org/abs/2305.03331 | Uses a generalized ripple-effect property with probabilistic clustering and a heuristic search to localize root causes in multi-dimensional data, and also identifies external root causes. | Handles many attribute combinations and noise. | Aimed at service-system metrics; the page showed no check against a quasi-causal control (my reading). |
| Bertrand, Duflo, Mullainathan (2004), *How Much Should We Trust Differences-in-Differences Estimates?*, Quarterly Journal of Economics 119(1), 249-275. DOI 10.1162/003355304772839588 (from the page's handle URL) | Examines the reliability of difference-in-differences estimates. | Why a DiD ratio needs a placebo check; the project's placebo-in-time test follows this concern. | Panel-data focus; the project uses it on slice time series. |

### D. Explainable ML (feeds `src/churn_model.py`)
| Paper | What it does | Strengths | Limits |
|---|---|---|---|
| Lundberg and Lee (2017), *A Unified Approach to Interpreting Model Predictions*, NIPS 2017. arXiv 1705.07874 (DOI 10.48550/arXiv.1705.07874) | SHAP: assigns each feature an importance value for a prediction and shows one class of additive measures has a unique solution with desirable properties. | The standard attribution method used in the churn model. | Describes the model, not the world: it does not by itself show a feature causes churn (my reading; the project's confounding check addresses this separately). |

### E. Data quality (feeds `src/dq_pipeline.py`)
| Paper | What it does | Strengths | Limits for this project |
|---|---|---|---|
| Schelter, Lange, Schmidt, Celikel, Biessmann, Grafberger (2018), *Automating large-scale data quality verification*, PVLDB 11(12), 1781-1794. DOI 10.14778/3229863.3229867 | Data-quality verification at scale (the Deequ system). | Declarative checks on large data. | Scores checks passed; does not weight a defect by the KPI it distorts (my reading of the check-based approach). |
| Breck, Zinkevich, Polyzotis, Whang, Roy (2019), *Data Validation for Machine Learning*, SysML 2019 ("to appear" on the page). https://research.google/pubs/data-validation-for-machine-learning/ | A production data-validation system in Google's TFX that detects anomalies in data fed into ML pipelines, covering schema-free data and training/serving skew. | Shows schema and skew checks in production. | Targets ML inputs, not business KPIs. |

### F. Grounded language interfaces (feeds `api/assistant/`)
| Paper | What it does | Strengths | Limits for this project |
|---|---|---|---|
| Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020. arXiv 2005.11401 | Pairs a pretrained seq2seq model with a retriever over Wikipedia passages and reports more factual, specific text than a parametric-only baseline. | The standard pattern for grounding a language model. | Grounds in retrieved text, not in computed numbers that must match exactly (my reading). |
| Ji et al. (2023), *Survey of Hallucination in Natural Language Generation*, arXiv 2202.03629 (the arXiv copy prints "ACM Computing Surveys"; no DOI was printed on it) | Reviews how generation models produce unfaithful text: definitions, causes, metrics and mitigation. | Frames why a verifier is needed. | A survey; it does not measure number-level faithfulness for a KPI assistant (my reading). |
| Yu et al. (2018), *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*, EMNLP 2018, pp. 3911-3921. DOI 10.18653/v1/D18-1425 | A benchmark for translating questions into SQL across databases. | Defines the text-to-SQL problem. | The project avoids model-written SQL and uses fixed query templates behind a SQL guard, so it does not compete on this benchmark. |

## 2. What the sources leave open (the research gap)
Within these 17 sources:
1. **Slice localization is not graded by evidence strength.** The root-cause papers locate the slices that carry a KPI change. Bertrand et al. shows when difference-in-differences is unreliable. I did not find a source that reports contribution, placebo corroboration and difference-in-differences as separate tiers on the same case and scores each tier on cases with a planted cause.
2. **Language assistants are checked for faithfulness in general, not for each number and each causal word.** The RAG and hallucination papers address grounding in text. I did not find one that checks every cited figure against executed SQL evidence and limits causal wording by the strength of the evidence.
3. **Data-quality tools score constraints, not KPI impact.** Deequ and TFDV check declared constraints and schemas. I did not find a score that weights each defect by the distortion it would cause in a headline KPI, or one evaluated against a log of injected defects.
4. **The pieces are rarely benchmarked together.** The sources treat testing, anomaly detection, root cause and data quality separately. I did not find a single synthetic benchmark where one company has planted incidents, defects and experiments with known answers across all of them.

## 3. What this project contributes against that gap
| Gap | Contribution | Evidence | Strength of claim |
|---|---|---|---|
| 1 | Three-tier root cause with a planted-truth benchmark | Full method places all true slices in the top k in 6 of 8 cases, against 3 of 8 for correlation (`docs/evaluation_report.md`, section 3) | Small benchmark (8 cases); a measured comparison, not a general result |
| 2 | Verifier-gated assistant | Corruption matrix: 89% of 301 injected corruptions caught, 6 of 219 unfaithful rewrites passed | Tuned on the same suite, so optimistic |
| 3 | Impact-weighted data-quality score | Score 60.46 to 98.24 with 13 of 13 injected defect classes found | The defects came from the same generator; the weighting is my own index |
| 4 | Single synthetic benchmark across modules | The Lumen dataset with A1-A4, the confounding trap, 6 experiments and 13 defect classes | One seed and one company |

The contributions are combinations and evaluations of known methods. None is claimed as a new algorithm, and because this review is targeted, a prior work that does the same could exist outside these 17 sources. Before using the word "novel" on a resume or in an interview, run a wider search on gaps 1 to 3.

## 4. Known omissions
Not reviewed: causal inference for churn drivers beyond DiD (matching, instrumental variables); customer segmentation methods (RFM, K-Means; the project's own validity check is in the evaluation report); KPI health or composite-index methods; multi-dimensional anomaly detection beyond PSqueeze. These are the first places to add sources.

## 5. Reference identifiers
Links for lookup: https://doi.org/10.1007/s10618-008-0114-1, https://doi.org/10.1145/3292500.3330722, https://doi.org/10.1145/2433396.2433413, https://doi.org/10.1177/1745691614551642, https://doi.org/10.1145/1541880.1541882, https://doi.org/10.1109/ICDM.2008.17, https://doi.org/10.1080/00031305.2017.1380080, https://doi.org/10.1162/003355304772839588, https://doi.org/10.14778/3229863.3229867, https://doi.org/10.18653/v1/D18-1425, https://arxiv.org/abs/1705.07874, https://arxiv.org/abs/2005.11401, https://arxiv.org/abs/2202.03629, https://arxiv.org/abs/2305.03331.
