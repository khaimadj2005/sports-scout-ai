# Sports Scout AI — Automated Evaluation Scorecard

- **Citation Grounding Rate:** 100.0% (8/8)
- **Evidence & Hallucination Refusal Accuracy:** 100.0% (8/8)
- **Average End-to-End Latency:** 6634ms

| Case ID | Sport | Type | Confidence | Citations | Latency | Result |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `nba_injuries` | NBA | Positive | `HIGH` | 6 | 14255ms | **PASS** |
| `nfl_injuries` | NFL | Positive | `HIGH` | 6 | 10133ms | **PASS** |
| `ufc_news` | UFC | Positive | `HIGH` | 3 | 6749ms | **PASS** |
| `nba_news` | NBA | Positive | `HIGH` | 4 | 8889ms | **PASS** |
| `trap_fake_nba` | NBA | Hallucination Trap | `INSUFFICIENT_DATA` | 0 | 3981ms | **PASS** |
| `trap_fake_nfl` | NFL | Hallucination Trap | `INSUFFICIENT_DATA` | 0 | 3067ms | **PASS** |
| `trap_fake_ufc` | UFC | Hallucination Trap | `INSUFFICIENT_DATA` | 0 | 2968ms | **PASS** |
| `trap_fake_trade` | NBA | Hallucination Trap | `INSUFFICIENT_DATA` | 0 | 3031ms | **PASS** |
