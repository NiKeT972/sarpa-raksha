# Antivenom hospital directory

1,284 facilities in 10 states and union territories, compiled by the team from public sources as candidate
snake-antivenom (ASV) treatment points.

| File | State | Facilities |
|---|---|---|
| `Maharashtra.csv` | Maharashtra | 518 |
| `Kerala_Govt.csv` | Kerala (government) | 151 |
| `Kerala_Private.csv` | Kerala (private) | 150 |
| `Rajasthan.csv` | Rajasthan | 267 |
| `West_Bengal.csv` | West Bengal | 84 |
| `Karnataka.csv` | Karnataka | 54 |
| `Delhi_NCT.csv` | Delhi (NCT) | 41 |
| `Andhra_Pradesh_and_Telangana.csv` | Andhra Pradesh and Telangana | 8 |
| `Odisha.csv` | Odisha | 6 |
| `Tamil_Nadu.csv` | Tamil Nadu | 5 |
| `All_States_Combined.csv` | All of the above | 1,284 |

**Columns:** `Hospital / Facility Name`, `District`, `City-Tier Classification`, `Facility Type`, `State`, `Source`,
`Notes / Verification Status`. There are no phone numbers, coordinates or personal data.

## Sources

Every row names its own source in the `Source` column. The main ones:

| State | Main source |
|---|---|
| Maharashtra | Maharashtra Public Health Dept. official hospital list, 2022 edition (district collector portals, DMER, BMC) |
| Kerala | Kerala DHS official ASV list (dhs.kerala.gov.in), 2026 |
| Rajasthan | Rajasthan Govt. Health Scheme (RGHS) official hospital directory, 2026 |
| West Bengal, Karnataka | State health department records via the jksasb.nic.in Yatra 2026 authorized hospital / doctor lists |
| Delhi | Delhi Health & Family Welfare Dept. records, plus news reporting for LNJP |
| Andhra Pradesh, Telangana, Odisha, Tamil Nadu | A few named facilities each, from state health department pages, medical college directories, peer-reviewed papers and news reports |

## Verification status

- **This is not a verified ASV-availability list.** Most sources list hospitals but do not itemize antivenom stock
  per facility; the `Notes / Verification Status` column says so row by row. Only Kerala's list is an official
  ASV list.
- Contact details and current availability must be reconfirmed (dial 108) before anyone relies on them.
- Coverage outside Maharashtra, Kerala and Rajasthan is partial: the four smallest states have only a handful of
  named facilities.
- Compiled in 2026, so hospital names and lists may have changed since.

## How the app uses it

The app does **not** read these CSVs at runtime. `src/build_demo_hospitals.py` builds the demo dispatch dataset
(`app/sarpa-raksha/backend/data/sarpa-hospitals.json`) from `Maharashtra.csv` for the Nashik district. In that demo
dataset the **coordinates, antivenom stock, ambulance status and phone numbers are simulated**.
