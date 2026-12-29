# Open Deep Research: Baseline vs Pro Comparison Report

| Metric | Baseline (`pro_mode=False`) | Pro (`pro_mode=True`) | Delta |
|---|---:|---:|---:|
| Sample Count (Errors) | 15 (0) | 15 (0) | - |
| Overall Pass Rate | 12/15 (80.0%) | **14/15 (93.3%)** | **+13.3%** |
| Avg Key-Point Coverage | 80.6% | **83.1%** | **+2.5%** |
| Avg Faithfulness (0-10) | 7.3 | **7.87** | **+0.57** |
| Avg Total Tokens / Run | 10,606 | **12,356** | **+16.5%** |
| Avg Latency (s) | 175.81s | **170.92s** | **-2.8%** |
| Programmatic Valid Citation Rate | N/A (ungrounded) | **100.0%** | Grounded |
| Citation Hallucinations (Post-Repair / Repairs) | N/A | **0** (0 repairs) | Zero Hallucination |
| Evidence Store Dedup Ratio | 0.0% | **15.0%** | - |
| Query Dedup Hit Rate | 0.0% | **4.0%** | - |
| Early Stops Triggered | 0 | **0** | - |

- **Paired Flips (Baseline -> Pro)**: `+2` Fail->Pass, `-0` Pass->Fail (net `+2`, McNemar exact `p = 0.5`)

## Category Breakdown

| Category | Baseline Pass (Coverage) | Pro Pass (Coverage) | Baseline Avg Tokens | Pro Avg Tokens (Delta) | Baseline Latency | Pro Latency |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid_research` | 4/5 (56.7%) | **5/5 (90.0%)** | 10,284 | **11,508** (+11.9%) | 198.22s | **182.94s** |
| `local_multihop` | 8/10 (92.5%) | **9/10 (79.6%)** | 10,767 | **12,781** (+18.7%) | 164.61s | **164.91s** |
