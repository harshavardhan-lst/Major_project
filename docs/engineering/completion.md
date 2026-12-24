# BridgeInspect AI academic completion report

## Delivered software

The Windows portal supports account registration, administrator approval,
email sign-in, optional Google OAuth, engineer-owned SQLite history and two
independent image uploads. A guarded CPU worker runs Qwen with the trained
adapter for detection and disables the adapter for evidence extraction. The
preserved raw SegFormer cross-check runs offline. The portal does not use mask
area as a grade or switch to demonstration findings when a model fails.

The comparison distinguishes saved automatic findings, unconfirmed entries
and observations confirmed by the reviewing engineer. Each finding needs a
position, spread and supported material effect. All details start uncertain.
Changing a selection clears the affected confirmation and any previous result.
The assisted grade is temporary and leaves stored reports and review notes intact.

The ranking uses the highest supported finding on each fully reviewed photo.
It requires relevant engineering sources for both reports and withholds
priority if the retrieved guidance conflicts. The result contains three
sentences. Equal grades mean equal visual screening priority.

## Verification

The Python suite passed 256 tests. The frontend passed 35 tests, the production
build and lint. Controlled software cases verified Low versus High, Moderate
versus High, equal grades, both orders, missing and conflicting evidence,
duplicate images, owner isolation, CSRF and incomplete review. These cases
verify program behavior only. They supply no engineering labels for real photos.

### Live local verification on 24 December 2026

Chromium submitted two real photographs twice with fresh inference, reversing
the upload order. Four distinct inspection IDs and matching source hashes were
verified in isolated SQLite workspaces. The crack photo yielded a crack indication
and one citation. The other photo yielded corrosion, spalling and exposed
reinforcement indications and three citations. Both were graded **Uncertain**
in both orders. No human observations were asserted for these photographs.

| Upload order | Analyze click to comparison | Peak worker RAM | Minimum free RAM | Minimum commit headroom |
| --- | ---: | ---: | ---: | ---: |
| Crack first | 95.91 s | 2.08 GiB | 2.05 GiB | 2.03 GiB |
| Spalling first | 93.44 s | 2.08 GiB | 2.01 GiB | 2.16 GiB |

An earlier attempt stopped during paging. These successful times include
startup and preflight and exclude that interruption. The comparison returned
three lines and requested review in both orders. Submitting unresolved review
forms preserved Uncertain. Signing out denied report access with HTTP 401.
After email sign-in, both stored reports matched their original responses
exactly. The 390 px layout had no horizontal overflow. Live Google consent
was outside this test.

Local verification artifacts are excluded from Git. See
`outputs/final-portal/verified.json` and `outputs/final-portal/screenshots.zip`
on the demonstration machine. Keep the photographs and screenshots private.

## Remaining limitations

* Automated grades were Uncertain on all 40 photos in the saved development
  replay. No independently reviewed severity or priority labels were available.
  Agreement, underestimation and incorrect-priority rates are unknown.
* Model indications can be wrong or incomplete. Local retrieval matches damage
  tags from the verified catalog and cannot confirm a defect. Offline masks
  failed the localization criteria.
* A single photograph cannot establish dimensions, hidden damage, structural
  capacity or safety. A qualified engineer must decide follow-up.
* The local worker can stop under Windows paging pressure. Upload previews
  and assisted entries are temporary. Keep the source photographs available.

[Deployment checklist](portal-deployment.md) · [Provisional visual rubric](visual-screening.md)
