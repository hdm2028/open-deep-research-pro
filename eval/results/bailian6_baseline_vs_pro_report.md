# Open Deep Research: Baseline vs Pro Comparison Report

| Metric | Baseline (`pro_mode=False`) | Pro (`pro_mode=True`) | Delta |
|---|---:|---:|---:|
| Sample Count (Errors) | 6 (0) | 6 (0) | - |
| Overall Pass Rate | 4/6 (66.7%) | **6/6 (100.0%)** | **+33.3%** |
| Avg Key-Point Coverage | 78.5% | **77.1%** | **-1.4%** |
| Avg Faithfulness (0-10) | 8.0 | **8.12** | **+0.12** |
| Avg Total Tokens / Run | 68,880 | **63,597** | **-7.7%** |
| Avg Latency (s) | 168.5s | **134.91s** | **-19.9%** |
| Programmatic Valid Citation Rate | N/A (ungrounded) | **100.0%** | Grounded |
| Citation Hallucinations (Post-Repair / Repairs) | N/A | **0** (0 repairs) | Zero Hallucination |
| Evidence Store Dedup Ratio | 0.0% | **43.2%** | - |
| Query Dedup Hit Rate | 0.0% | **8.8%** | - |
| Early Stops Triggered | 0 | **5** | - |

- **Paired Flips (Baseline -> Pro)**: `+2` Fail->Pass, `-0` Pass->Fail (net `+2`, McNemar exact `p = 0.5`)

## Category Breakdown

| Category | Baseline Pass (Coverage) | Pro Pass (Coverage) | Baseline Avg Tokens | Pro Avg Tokens (Delta) | Baseline Latency | Pro Latency |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid_research` | 1/3 (61.1%) | **3/3 (66.7%)** | 40,116 | **56,653** (+41.2%) | 197.74s | **179.07s** |
| `local_multihop` | 3/3 (95.8%) | **3/3 (87.5%)** | 97,645 | **70,540** (-27.8%) | 139.25s | **90.75s** |
