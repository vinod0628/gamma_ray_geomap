# Target journals for the manuscript

**Manuscript:** *Safeguarded machine-learning refinement of preliminary geological maps with gamma-ray spectrometry: method, open-source software (GammaRay Studio) and validation on three public airborne surveys.* It is a methodology and case-study paper with a short software description; code goes on GitHub and data in an open repository.

**Selection principle.** You asked for journals where the paper has a realistic chance, not the highest impact factor. The ranking below combines (1) scope fit: the journal regularly publishes ML geological mapping from geophysical data and accepts code-centred method papers; (2) indexing (SCIE and/or Scopus); (3) mid-range impact; (4) review speed and cost.

Metrics were checked on 24 Nov 2026 on the publishers' journal pages, mostly as Journal Impact Factor 2025 (JCR release of June 2026). Clarivate JCR and Scopus need a login and could not be checked directly. Please **confirm JIF, quartile and APC in JCR/Scopus and on the publisher page before submission**. Values marked "≈" or "unverified" come only from secondary sources.

## Recommended submission order

| Rank | Journal (publisher) | Index | JIF 2025 | Open access / APC | Why it fits | Main risk |
|---|---|---|---|---|---|---|
| **1** | **Computers & Geosciences** (Elsevier / IAMG) | SCIE, Scopus | 4.1 (5-yr 4.9) | Hybrid: free subscription route; OA optional | Core venue for method + open-code papers; the classic RF lithological-mapping papers appeared here (Cracknell & Reading 2014; Harris & Grunsky 2015; dos Santos et al. 2025). Requires a "Code availability" section, which is already in the manuscript. | Selective: needs clear computational novelty, which here is the safeguards, the no-harm test and the error-injection benchmark. |
| **2** | **Earth Science Informatics** (Springer) | SCIE, Scopus | 4.2 (5-yr 3.8) | Hybrid: free route | Explicitly publishes "methodology and software articles"; recent unsupervised ML geological mapping with airborne geophysics (Jahantigh & Ramazi 2026, cited). Median first decision 7 days. | JIF rose quickly (2.7 → 4.2), so submissions and selectivity may increase. |
| **3** | **Earth and Space Science** (AGU / Wiley) | SCIE, Scopus | 3.3 (5-yr 3.6) | Gold OA, USD 2,860; −50% for Method articles | FAIR code/data policy matches the paper; 2026 paper on input selection for ML geophysical–geological mapping (Xu et al. 2026, cited). | APC (about USD 1,430 for a Method article); first decision 45–61 days. |
| **4** | **Applied Computing and Geosciences** (Elsevier / IAMG) | **ESCI**, Scopus | ≈ 2.6 | Gold OA, USD 1,990 | Open-access sister journal of C&G; realistic acceptance; transfer from C&G is possible. | ESCI rather than SCIE: check whether your institution requires SCIE. |
| **5** | **Journal of Applied Geophysics** (Elsevier) | SCIE, Scopus | 2.6 | Hybrid: free route | Direct precedent: unsupervised clustering of gamma-ray spectrometry into geological units (Weihermann et al. 2021, cited); applied-geophysics readership values the three public test cases. | The software part would be secondary; shorten Section 3 if needed. |
| **6** | **Minerals** (MDPI) | SCIE, Scopus | 2.7 | Gold OA, CHF 2,400 | Many ML lithological-mapping and airborne gamma-ray papers; fast review; high acceptance probability. | APC; lower prestige in some evaluation systems. |

**Alternatives**

* Geocarto International (T&F): JIF 3.9, gold OA, first decision about 43 days, 51% acceptance.
* Geophysics (SEG): JIF about 3.6, unverified. It has a "Software & Algorithms" section and published Kuhn et al. (2018), but reviews are slow.
* Natural Resources Research (Springer): JIF 6.0, a stretch target. It would need an exploration or resource framing.
* SoftwareX (Elsevier): about USD 760. Suitable only for a *separate*, short software-only paper (≤ 3,000 words) after the method paper is accepted, without repeating its content.

**Not recommended:**

* Journal of African Earth Sciences: regional journal, and none of the case studies is in Africa.
* Ore Geology Reviews and Journal of Geochemical Exploration: they focus on ore deposits and geochemistry.
* Journal of Maps: publishes map products, not methods.
* Acta Geophysica and Applied Geomatics: weak fit; Applied Geomatics also takes about 91 days to a first decision.

## Practical notes per target

* **Computers & Geosciences / ACAGS.** The manuscript already uses the Elsevier structure: Highlights (≤ 85 characters each), structured sections, a "Code availability" section, the CRediT statement, a declaration of competing interest and Harvard references with DOIs. C&G asks authors to deposit the code in a public repository; the editors may fork it into the journal's GitHub organisation. Check the current word and figure limits in the Guide for Authors.
* **Earth Science Informatics.** Use Springer's author-year style (the reference list format is close; adjust punctuation) and choose "Research Article" or "Software Article". Provide a data availability statement.
* **Earth and Space Science.** Choose the "Method" article type for the APC discount. AGU requires an "Open Research" section with repository DOIs for code and data, so archive the GitHub release on Zenodo to obtain a DOI.
* **Journal of Applied Geophysics / Minerals.** For JAG, keep Section 3 short and move the software details to supplementary material. For Minerals, convert the references to MDPI numbered style.

## Before submission (all journals)

1. Fill in the placeholders: authors, affiliations, e-mail, [GITHUB URL], [ZENODO DOI], [ONLINE DATABASE URL / DOI], licence and funding.
2. Archive the code release and the demonstration data with DOIs (Zenodo or a national repository).
3. Choose a licence compatible with PyQt5 (GPL-3.0, or obtain a commercial PyQt licence).
4. Check the journal's policy on declaring generative-AI assistance.
5. Re-check JIF, quartile, APC and word limits on the journal pages.

Source notes with URLs for every metric: `references/journal_metrics_notes.md`.
