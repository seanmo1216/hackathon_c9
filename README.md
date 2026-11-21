# hackathon_c9

Entry for the Cloud9 x JetBrains "Sky's The Limit" Hackathon 2026.

## Data

This project reads GRID esports data from the official starter repo, which is
licensed for the hackathon only and is **not** included here. Clone it into
`data/` (it is git-ignored):

```
git clone https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git data/stl-hackathon-2026-grid-starter
```

## Running the Replay Viewer & Multi-Person Labelling Page

Launch either the Replay Viewer or the Multi-Person Labelling & Rule Review app locally:

```powershell
# Replay Viewer (with sidebar toggle to Labelling & Rule Review)
.\.venv\Scripts\streamlit.exe run app\replay.py --server.address 0.0.0.0 --server.port 8501

# Or launch the Labelling & Rule Review page directly
.\.venv\Scripts\streamlit.exe run app\labelling.py --server.address 0.0.0.0 --server.port 8501
```

## Scouting page (coach view)

```powershell
.\.venv\Scripts\streamlit.exe run app\scouting.py --server.port 8502
```

Pick a team (default Cloud9 Kia) and optionally a player to see the 6 hand-defined macro behaviours vs the league or role average, flagged habits, and the 5 worst example clips per behaviour. Needs `artifacts/habits.json` and `artifacts/actions.parquet`. Results are associations, not causes.
## Giving Teammates Access Over Tailscale (Private Mesh VPN â€” No Public Hosting)

GRID data is licensed strictly for private hackathon use and must **never** be hosted on a public URL. To let teammates (domain lead / labellers) label clips and review rules simultaneously from their own browsers:

1. **Install Tailscale** on the host machine and each teammate's machine (`https://tailscale.com/download`), and sign into the same private Tailscale tailnet (or share the host node with teammates via Tailscale Node Sharing).
2. **Find the host's Tailscale IPv4 address** (`100.x.y.z`):
   ```powershell
   tailscale ip -4
   ```
   *(The app also prints the detected **Streamlit Network URL** and **Tailscale URL** at the top of the page at startup.)*
3. **Start Streamlit bound to the local/Tailscale interface:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app\labelling.py --server.address 0.0.0.0 --server.port 8501
   ```
4. **Teammate access:** Each teammate opens `http://<host-tailscale-100.x.y.z>:8501` in their browser, enters their **Name** and **League of Legends Rank**, and clicks **Start / Resume Queue**:
   - Each labeller receives all **60 overlap windows** plus a disjoint first-come batch of **60 unique windows** from the stratified 300-window pool (v2: fight-context windows, i.e. kills within 3,000 units in the prior 20 s or a 2-death team wipe, are excluded because they are micro, not macro), shuffled in their own queue (`artifacts/review/queue_<name>_v2.json`).
   - Every click (`1 â€” Mistake`, `2 â€” Fine`, `3 â€” Good play`, `4 â€” Not macro (fight)` (use when a fight slipped through; excluded from kappa but counted), `S â€” Skip`, or rule review `Real` / `Not real` / `Change it`) writes immediately to that labeller's own files (`artifacts/review/labels_<name>_v2.csv`, old v1 labels stay in `labels_<name>.csv` and are not mixed; and `artifacts/review/rule_review_<name>.csv`) and resumes automatically if they refresh or reconnect.
   - Compute inter-rater agreement (percentage agreement and Fleiss' kappa, overall and by League rank) at any time via:
     ```powershell
     .\.venv\Scripts\python.exe -m src.label_agreement
     ```
