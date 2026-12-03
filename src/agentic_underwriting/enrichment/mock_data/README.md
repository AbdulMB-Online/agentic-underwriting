# Mock data

Made-up records for the four mocked enrichment sources. Nothing here is real:
every person, address and value is invented. No real service is called.

Each file belongs to one source, and each mocked lookup reads only its own
file, as separate services would.

| File | Stands in for | One record is |
|---|---|---|
| `address_lookup.json` | An address service | An address with its county and region |
| `property_records.json` | A property data service | A property's type, year built, living area and construction |
| `hazard_data.json` | Regional hazard data | A region's environmental score, 0 (least hazardous) to 100 |
| `claims_history.json` | A claims database | One applicant's claims in the last five years at one address |

A record that is not listed does not exist for that source. The enrichment
agent reports that as a gap and never assumes a value.

Each file holds 12 records.

## The 12 addresses the address source knows

| Address | Applicant on record | Purpose |
|---|---|---|
| 100 Example Street, Princeton NJ | Alex Sample | A straightforward home |
| 18 Monument Avenue, Richmond VA | Jamie Carter | A second straightforward home, in a different state |
| 9 Harbor Road, Newark NJ | Morgan Lee | Built in 1962, older than an applicant might declare |
| 77 Lakeview Drive, Orlando FL | Casey Brooks | A high-hazard region, with three claims on record |
| 42 Maple Ct, Austin TX | Jordan Rivera | Four claims on record, more than an applicant might declare |
| 510 Bayou Lane, Baton Rouge LA | Taylor Morgan | A condo, which is not a single-family home |
| 200 Sample Avenue, Chicago IL | none | Known to the address source only; no other source has anything |
| 250 Ocean View Road, San Diego CA | Avery Quinn | An older home in a high-hazard region, with one claim |
| 31 Aspen Way, Boulder CO | Robin Hayes | A recently built home with no claims |
| 64 Prairie Lane, Tulsa OK | Dana Whitfield | A manufactured home in the most hazardous region |
| 12 Hudson Terrace, Albany NY | Sam Okafor | A multi-family building from 1931, with five claims on record |
| 5 Cedar Street, Seattle WA | Lee Navarro | A state the policy rules do not support |

## Records that show the sources are independent

| Record | Where | Purpose |
|---|---|---|
| 88 Orchard Road, ZIP 62701 | Property source only | A property record with every fact missing, for an address the address source does not know |
| Region `TX-HARRIS` | Hazard source only | Hazard data for a region no listed address is in |
| Pat Sample at 100 Example Street | Claims source | A second applicant at an address, with two claims. Claims belong to an applicant, not to an address |

The files are plain JSON, so a ZIP code is written as text (`"08540"`) to
keep its leading zero.
