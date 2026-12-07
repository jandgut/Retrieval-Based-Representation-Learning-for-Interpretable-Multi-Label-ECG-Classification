# Chapman → PTB-XL superclass mapping rules (as implemented)

Source: `preprocess_external_chapman_georgia.py::map_codes_to_superclasses`. Chapman headers carry SNOMED-CT
codes in `#Dx`; each code is looked up in `SNOMED_TO_SUPER` (49 diagnostic codes).
Non-numeric labels use the `CHAPMAN_NAME_TO_SUPER` text fallback.

1. **Diagnostic codes** add their superclass(es). A record can receive several superclasses.
2. **NORM** is assigned only if a normal-signal code is present (11854006, 426783006),
   no diagnostic superclass was mapped, and no rhythm-only abnormality is present.
3. **Rhythm-only codes** (13 SNOMED codes, e.g. AF, AFL, SVT, sinus tachy-/bradycardia)
   map to no superclass but block NORM, mirroring PTB-XL rhythm statements.
4. **Form-only and other codes** are ignored.
5. Records with no superclass after steps 1–4 are **excluded** (`keep_only_scored=True`).
6. Records then pass the same windowing, delineation and beat extraction as PTB-XL; records with no
   extractable beat are absent from the beat dataset.

MI-related SNOMED entries: 164865005 (MI), 57054005 (acute MI), 54329005 (old MI), localisation codes
164867002/164861001/164862008/164863003/164866006, and **425623009 (subendocardial ischaemia/injury) and
52674009 (ischaemia of heart)**, which the code maps to MI by analogy with PTB-XL INJ* statements.
PTB-XL places ISC_* statements under STTC, so these two entries are the main ontology choice affecting
MI/STTC co-labelling; their record counts are in the table below.
