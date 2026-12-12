# Protected spans: English pre-rewrite checklist

> Rewriting changes how a thing is said, never what is said. The spans below are atomic. They must survive every round byte-identical.
>
> This is the English counterpart of `../protected-spans.md`. It is longer because English citation systems, statistical notation and archival references carry more machine-checkable structure than Chinese ones, and because audited humanizer tools changed or dropped a checkable number, name, date or quoted span in 35 to 65 percent of the documents that contained one.

## Core rule

**Never add a fact, a datum, a source or a reference that the original does not contain.**

If a sentence can only be made natural by changing a protected span, keep the original sentence. A fabricated citation or a changed p value is an integrity problem. An awkward sentence is a style problem.

## 1. In-text citations

| System | Forms |
|---|---|
| APA 7 author-date | (Zhang, 2021); (Zhang & Li, 2021); (Zhang et al., 2021) |
| APA narrative | Zhang (2021); Zhang and Li (2021) |
| MLA 9 author-page | (Zhang 42); (Zhang and Li 42-44); (42) |
| Chicago author-date | (Zhang 2021, 42) |
| Chicago notes | superscript or bracketed note number, after punctuation |
| IEEE and Vancouver | [1]; [3-5]; [3, 7, 9] |
| Harvard | (Zhang, 2021: 42) |
| Bluebook legal | Case v. Case, volume reporter page (court year); 42 U.S.C. section 1983 |
| Archival | Box 15, Folder 19, Collection Name, Repository Name, Location |
| Scripture | (Gen. 1.1); (John 3.16); (New Jerusalem Bible, Prov. 15.1); (The Qur'an Joseph 12:69) |
| Classical, by division | (4.2.148-49); (Od. 7.126); (8.21-25); (lines 5-8) |
| Manuscript | (88; ch. 4) |

Rules:

- Never move a citation marker to a different clause.
- Never renumber a note.
- Never add a citation that is not in the source.
- Never turn a direct quotation into a paraphrase and put it back inside quotation marks.
- Archival element order varies by repository and between note and bibliography form. Never reorder what the source already has.

## 2. Identifiers

DOI, URL including query string, ISBN, ISSN, arXiv ID, PMID, accession number, trial registration number, repository call number, finding-aid identifier. Copy, never retype.

## 3. Statistical notation

| Element | Forms |
|---|---|
| p values | p = .032; p < .001; p = .015 |
| F | F(2, 45) = 3.12; F(1, 120) = 4.01, p = .047 |
| t | t(34) = 2.10, p = .043 |
| r and R | r = .42; R = .31; R-squared = .24 |
| chi-square | chi-squared(2, N = 150) = 8.34, p = .015 |
| confidence interval | 95% CI [1.2, 3.4], square brackets, never parentheses |
| effect sizes | d = 0.55; eta-squared = .12; OR = 1.8; Cramer's V = .24 |

Rules:

- Never add or drop a leading zero.
- Never change the number of decimals.
- Never change a bracket type.
- Never change italic status. APA 7 italicises Latin-letter symbols such as p, r, t, F, M and SD, and Greek effect-size symbols such as beta, eta-squared, omega-squared and chi-squared; df, CI, OR, ANOVA, RMSEA and CFI are not italic. If the source is already consistent, keep its convention.
- Never write p = .000. The correct form is p < .001.
- Keep the spacing around operators exactly as the source has it.

## 4. Figures, tables, equations, appendices

Fig. 4; Figure 4; Table 2; Eq. (2); Equation 5; Appendix A; Scheme 3; Box 1.

Never renumber. Never move a label away from the thing it refers to. "As shown in Fig. 3" must still point at Figure 3.

## 5. Mathematics, LaTeX and units

Inline and display math, variable symbols, subscripts and superscripts, `\begin{...}...\end{...}` blocks, aligned environments, macro definitions. Units and significant figures: 12.3 %, +/- 15 min, 4 C, 450 nm, 37 C.

Never round a significant figure. Never convert a unit. Never "tidy" a formula.

## 6. Quotation

Direct quotations, block quotes, interview excerpts, participant pseudonyms, ellipses and bracketed interpolations inside quotations, statutory and treaty text, court holdings, regulation numbers, verse lineation and line breaks.

Quoted spans are the highest-risk category: the humanizer audit found most of the changes to quoted material. Treat every quoted span as a hard gate.

## 7. Terminology and proper nouns

Established terms; theorem and law names; standard numbers such as ISO 9001; proper nouns; institution names; instrument and software names with versions; chemical names; gene and protein symbols; taxonomic binomials.

Never introduce synonym cycling on a term the source repeats.

## 8. Latin and discipline abbreviations

e.g.; i.e.; cf.; et al.; viz.; sic; vs.; ca.; s.d.; ibid.; op. cit.

Preserve them. Never expand or contract. They are not informality violations, and guidance on e.g. and i.e. is contested across venues. Flag only as a style note when the venue has a rule.

## 9. Discipline-specific verbatim material

| Field | Material |
|---|---|
| STEM Methods | reagent concentrations, instrument settings, protocol steps, catalogue and lot numbers, ethics approval numbers and dates |
| Medicine | trial registration numbers, CONSORT and PRISMA item references, structured-abstract moves |
| Law | case names, reporter citations, statute numbers, pinpoint citations |
| Humanities | archival box and folder, manuscript shelfmarks, edition and translation details, verse line numbers |
| Social science | instrument names and item wording, scale anchors, pre-registration links |

## 10. Constructions that are register, not AI traces

- Agentless passive in Methods and Results.
- Nominalization in Results and Discussion.
- Standard section headings and IMRaD labels.
- Structured-abstract labels: Background, Objective, Methods, Results, Conclusions.
- Paper-map sentences in venues that expect one.

## Pre-rewrite checklist

- [ ] Every in-text citation marked, including note markers.
- [ ] Every DOI, URL, accession number and registration number marked.
- [ ] Every statistical expression marked, with leading zero and bracket type noted.
- [ ] Every figure, table, equation and appendix label marked.
- [ ] Every LaTeX and math span marked.
- [ ] Every quotation, block quote and interview excerpt marked.
- [ ] The paper's terminology list captured, so that no term gets cycled.
- [ ] The discipline profile chosen.
- [ ] Confirmed: no fact, datum, citation or reference will be added.

## Machine gate

`scripts/fact_gate_en.py` extracts the checkable units from a text and compares two versions. Run it on the original and on every candidate rewrite. Any lost number, date, citation, Latin abbreviation, label or acronym fails the round, and so does any lost quotation that sits between quote marks.

```bash
python3 scripts/fact_gate_en.py original.txt rewritten.txt --json
```

What the gate sees: statistical expressions, identifiers, labels, citations, lower-case Latin abbreviations, dates, numbers, upper-case acronyms, and quotations of up to 1,500 characters between straight or curly quote marks, across line breaks.

What it does not see, and the reading audit has to cover:

- An indented block quotation that has no quote marks. Pass its opening words with `--entity`, or check it by hand.
- A quotation whose marks were removed while its words stayed. The words then read as ordinary prose, and nothing is reported as lost.
- Position. A citation moved into another clause is not a loss. The gate says so in its own output.
- Italic status, superscript note numbers, figures and tables.

The model layer adds domain entities it recognises: named methods, instruments, datasets, institutions, proper nouns. The script cannot see those, so the model must list them and pass them with `--entity`.
