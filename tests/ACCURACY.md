# Accuracy on 500 synthetic IDs (2026-12-25)

Built and scored by `tests/benchmark_ids.py`. 300 IDs were used while improving the engine. The other
200 were kept aside and used only for scoring. "Before" is commit e38d584.

| 200 IDs kept aside | Before | After |
|---|---|---|
| Right verdicts | 140 (70.0%) | 181 (90.5%) |
| Genuine IDs called FAKE (of 96) | 26 | 1 |
| Genuine IDs sent to CHECK AGAIN (of 96) | 10 | 2 |
| Forged or invalid IDs passed as REAL (of 94) | 14 | 10 |
| Forged or invalid IDs sent to CHECK AGAIN (of 94) | 10 | 6 |
| Unreadable photos sent to CHECK AGAIN (of 10) | 10 | 10 |

The 300 practice IDs went from 221 to 277 right.

The 200 were scored twice with the new version: 182 right, then 181 after a change that cut memory
use (one swapped photo went from FAKE to CHECK AGAIN). No rule was changed because of them.

## What still gets through

- 5: birth date changed in print and in the MRZ, with the check digits worked out again. The page is
  then consistent with itself. Real border systems catch this by reading the passport chip.
- 3: swapped photo on a card without a ghost portrait, photographed with a phone.
- 2: pasted stamp, photographed with a phone.

## What this does not prove

- All documents are made by our own generator, with one MRZ font (DejaVu Sans Mono, not OCR-B), eight
  synthetic faces and simulated cameras. Real passports, cameras and forgers will behave differently.
- The grain and ghost-portrait limits were set on the practice IDs from the same generator, so the
  score is likely higher than it would be on real documents.
