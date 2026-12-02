# Numerical code for "The causal-set Möbius function as a Paneitz resolvent"

Every number in the tables of the paper is produced by the scripts below. `run_all.sh` lists the exact commands,
random seeds and batch sizes used (batch sizes fix how the random stream is consumed, so they are needed to reproduce
the Monte Carlo numbers digit for digit). Requirements: Python ≥ 3.10 with the packages in `requirements.txt`
(`pip install -r requirements.txt`).

| Script | Produces | Paper reference |
|---|---|---|
| `exact_values.py` | exact columns of Tables 3, 4, 5 and the diagonal of Table 6; golden-ratio check; sd(μ) at X=160; 4D lemmas (closed form of G, τG(1/4)=√φ/4, contour formula, Φ₄ bounds); tube inequality | Lemma 3.2, Cor. 3.3, Lemmas 4.6, 6.6, 6.7, Thms 6.4, 6.5, 6.8, 6.10, eqs. (6.19), (6.31), (7.13) |
| `symbolic_checks.py` | SymPy checks of algebraic steps: double zero of Φ, Park–Woodard = −⅓δB₀₀, gₙ closed forms, I_n = −45/32, I_c = 45/32, plane-wave σ, □σ, Van Vleck Δ, cone coefficient χ⁴/18, pp-wave consistency | Thm 4.7, Cor. 4.8, Lemma 6.6, Thm 7.4, Thm 4.12, Cor. 4.13 |
| `bach_vertex_checks.py` | Table 1 (40-digit arithmetic) | Thm 4.7, Lemma 4.5 |
| `planewave_tests.py` | Table 2: exact r₁ from the 1D volume formula, Monte Carlo r₂ | Sec. 5, eq. (5.3) |
| `mc_mobius.py` | Table 3 Monte Carlo columns (μ in exact integer arithmetic) | Sec. 6 |
| `mc_variance.py` | Table 4 Monte Carlo columns (modes `f1`, `uv`, `cov`, `K2`) | Thm 6.1, Cor. 6.2 |
| `bd_cross_quadrature.py` | Table 6 cross term 𝒳(ρ) by quadrature of eq. (7.16) | Sec. 7, Lemma 7.2, eq. (7.15) |
| `bd_montecarlo.py` | Table 6 MC column (direct sprinklings) | Sec. 7 |
| `betti_order_complex.py` | Table 7 (reduced Betti numbers over F₂ via GUDHI) | Sec. 8 |
| `comparability_graph.py` | comparability-graph fractions quoted in Sec. 8 | Sec. 8 |
| `common_sprinkle.py` | shared sprinkling / causal-matrix / chain-kernel routines | App. C |

Run everything with `bash run_all.sh` (outputs go to `output/`). Approximate run times on one CPU core:
exact/symbolic/vertex checks a few minutes (the `noise` section of `exact_values.py` is the slowest, about 5–10 min);
Table 3 ≈ 10 min; Table 4 ≈ 15 min; Table 6 quadrature ≈ 2 min, MC ≈ 2 min; Table 7 ≈ 6 min; Table 2 ≈ 4 min.

Conventions: 2D sprinklings use the unit light-cone square (u,v) ∈ (0,1)² with area element du dv and N points per
unit area (Poisson); 4D sprinklings use the Alexandrov interval {|x| < t, |x| < 1 − t}. Fixed endpoints are never
sampled points. Standard errors of variances and covariances are from 50 batch estimates.
