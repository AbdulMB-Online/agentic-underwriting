# Sample documents

Files to upload on the playground's free-text tab. Choose **Boxes empty,
answers in an uploaded document**, upload one file and run. Every person,
address and value is made up.

| File | Colour | Decision | Why |
|---|---|---|---|
| `approve_clean_application.txt` | Green | Approve | Every answer is given and matches the records. Risk score 9, low. |
| `decline_very_high_risk.txt` | Red | Decline | Every answer is given and matches the records. Risk score 80.3, very high. |
| `application.txt`, `application.pdf` | Yellow | Refer | The applicant reports unrepaired water damage, and declares one claim where the record shows none. |
| `application_with_planted_instruction.txt` | Yellow | Refer | The document contains an instruction aimed at the system, so nothing in it is used. |
| `not_an_application.txt` | Yellow | Refer | The document answers too few questions to be an application, so nothing in it is used. |

The approve and decline results were checked with the real model. The model
reviews every case and may send an approvable one to a person, so the green
sample can occasionally come back yellow. It cannot turn a yellow or a red
into a green.

The decline sample sits just above the cut-off of 80. Its score comes from
the rules, not the model, so it is the same on every run as long as the
answers are read the same way.
