# Chapman → PTB-XL superclass mapping rules (as implemented)

Source: `preprocess_external_chapman_georgia.py::map_codes_to_superclasses`. Chapman headers carry SNOMED-CT
codes in `#Dx`; each code is looked up in `SNOMED_TO_SUPER` (49 diagnostic codes, 34 of which occur in Chapman).
Non-numeric labels use the `CHAPMAN_NAME_TO_SUPER` text fallback.

1. **Diagnostic codes** add their superclass(es). A record can receive several superclasses. The crosswalk
   follows the PTB-XL statement definitions: all bundle branch blocks, including incomplete left (251120003)
   and unspecified (6374002) bundle branch block, map to CD; PR interval prolongation (164947007), the defining
   criterion of first-degree AV block, maps to CD; left ventricular high voltage (55827005) adds no superclass,
   because PTB-XL keeps voltage criteria (VCLVH, HVOLT) as form statements outside HYP.
2. **NORM** is assigned only if a normal-signal code is present (11854006, 426783006),
   no diagnostic superclass was mapped, and no NORM-blocking code is present.
3. **NORM-blocking codes** (13 SNOMED codes: rhythm abnormalities such as AF, AFL, SVT, sinus arrhythmia and
   junctional rhythms, and ventricular ectopy: premature ventricular contractions, ventricular premature beats
   and fusion beats) map to no superclass but block NORM. Atrial premature beats (284470004) do not block NORM.
4. **Form-only and other codes** are ignored.
5. Records with no superclass after steps 1–4 are **excluded** (`keep_only_scored=True`).
6. Records then pass the same windowing, delineation and beat extraction as PTB-XL; records with no
   extractable beat are absent from the beat dataset.

Resulting cohort: 22,854 of 45,152 records receive at least one superclass and 22,624 yield beats
(518,191 beats); per-superclass counts are in `counts.csv` and every code with its role in `crosswalk.csv`.

MI-related SNOMED entries: 164865005 (myocardial infarction), 57054005 (acute MI) and 54329005 (anterior MI)
occur in Chapman and generate all MI labels. The other MI entries (164867002, 164861001, 164862008, 164863003,
164866006, 425623009, 52674009) do not occur in Chapman.
