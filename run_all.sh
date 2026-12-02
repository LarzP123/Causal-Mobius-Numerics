#!/usr/bin/env bash
# Exact commands (and random seeds / batch sizes) used for every table in the paper.
# Batch sizes matter for reproducing the exact Monte Carlo numbers, because they fix how the random stream is consumed.
set -e
mkdir -p output

# ---- Exact values and proof checks (Tables 3-6 exact columns, Sections 3, 6, 7, 8) ----
python3 exact_values.py all                 > output/exact_values.txt
python3 symbolic_checks.py                  > output/symbolic_checks.txt

# ---- Table 1: Bach form-factor vertex checks ----
python3 bach_vertex_checks.py               > output/table1_bach_vertex.txt

# ---- Table 2: plane waves (exact r1; MC r2 with two seeds, 8e6 pairs each) ----
python3 planewave_tests.py 101 8000000      > output/table2_planewave_seed101.txt
python3 planewave_tests.py 202 8000000      > output/table2_planewave_seed202.txt

# ---- Table 3: Moebius function Monte Carlo  (args: d N samples seed batch) ----
for N in 5 10 20 40 80 120; do python3 mc_mobius.py 2 $N 1000000 $((500+N)) 2000; done > output/table3_mc_2d.txt
{ python3 mc_mobius.py 4 10  200000 610 2000
  python3 mc_mobius.py 4 20  200000 620 1000
  python3 mc_mobius.py 4 40  200000 640 500
  python3 mc_mobius.py 4 80  100000 680 200
  python3 mc_mobius.py 4 160  40000 760 100
  python3 mc_mobius.py 4 320  15000 920 40; } > output/table3_mc_4d.txt

# ---- Table 4: variance / covariance / Johnston Monte Carlo  (args: mode d lam N samples seed a batch) ----
{ python3 mc_variance.py f1 2 0.25 60  1000000 11 0 2000
  python3 mc_variance.py f1 2 0.5  60  1000000 12 0 2000
  python3 mc_variance.py f1 2 0.5  150  300000 13 0 500
  python3 mc_variance.py f1 4 0.5  40   300000 14 0 500
  python3 mc_variance.py f1 4 0.5  100  100000 15 0 100
  python3 mc_variance.py uv 2 0.5  80  1000000 16 0 2000
  python3 mc_variance.py uv 2 0.2  200  200000 17 0 300
  python3 mc_variance.py cov 2 0.5 40  1000000 18 0.7 2000
  python3 mc_variance.py cov 2 0.3 80  1000000 19 0.6 1000
  python3 mc_variance.py cov 2 1.0 30  1000000 20 0.8 2000
  for N in 50 100 200; do
    python3 mc_variance.py K2 2 0.25 $N 200000 $((30+N)) 0 500
    python3 mc_variance.py K2 2 0.1  $N 200000 $((40+N)) 0 500
  done
  python3 mc_variance.py K2 2 0.25 400 50000 431 0 100
  python3 mc_variance.py K2 2 0.1  400 50000 441 0 100; } > output/table4_mc.txt

# ---- Table 6: Benincasa-Dowker variance ----
python3 bd_cross_quadrature.py 50 200 800 3200 12800   > output/table6_cross.txt
{ python3 bd_montecarlo.py 50 2000000 7
  python3 bd_montecarlo.py 50 400000 2026
  python3 bd_montecarlo.py 200 200000 8; } > output/table6_mc.txt
# The rho=50 MC entry in the paper is the inverse-variance-weighted combination of the two rho=50 runs.

# ---- Table 7 and Section 8: order-complex homology  (args: d N seed samples) ----
{ python3 betti_order_complex.py 2 30 101 2000
  python3 betti_order_complex.py 2 45 102 2000
  python3 betti_order_complex.py 4 60 103 2000
  python3 betti_order_complex.py 4 150 104 2000; } > output/table7_betti.txt
python3 comparability_graph.py > output/sec8_comparability.txt
