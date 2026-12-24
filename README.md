# Cavity-QED quantum-dot single-photon source (QuTiP -> Perceval)

A two-level quantum dot coupled to a leaky cavity mode (Jaynes-Cummings + dissipation, QuTiP) whose purity g²(0) and
indistinguishability I are passed into a noisy Hong-Ou-Mandel circuit (Perceval).

![pipeline](figures/fig4_perceval_bridge.png)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py      # ~20 s -> figures/fig1..fig4, results/results.json
```

## Model (units of γ = 1/T1; one unit ≈ 1 ns)
H = Δ a†a + g(a†σ₋ + aσ₊) [+ (Ω/2)(σ₊+σ₋)]; collapse operators √κ a, √γ σ₋, √(γ*/2) σ_z. Defaults g = 11, κ = 100, γ = 1 (bad-cavity: κ > 4g).

| Part | Result |
|---|---|
| Purcell factor (Δ=0) | QuTiP 5.15, exact eigenvalue 5.16, bad-cavity formula 4.84 |
| g²(0), weak resonant drive | 0.003 (laser 1.000, thermal 2.000) |
| Indistinguishability, γ* = γ | 0.33 (free-space dot) → 0.76 (in cavity) |
| Perceval HOM visibility | 0.333 / 0.757 / 0.747 (cavity + 0.5 % laser leakage) |

## Layout
```
qd_cavity.py        physics: Purcell, g2, indistinguishability (QuTiP)
perceval_bridge.py  noisy HOM visibility from (I, g2, T)
run_all.py          reproduces every figure and number
figures/ results/ report/ (report.tex, report.pdf: 2 pages)
```

## Limitations
One two-level emitter; no phonon sideband, spectral diffusion or fine structure; g²(0) from CW weak driving (pulsed re-excitation
not modelled); background light via a simple incoherent-mixing assumption; parameters illustrative, not fitted to a device; Fock space truncated at 3.

## References
Somaschi et al., Nat. Photon. 10, 340 (2016), doi:10.1038/nphoton.2016.23 (I = 0.9956, g²(0) = 0.0028; verified); Heurtel et al., Quantum 7, 931 (2023) (verified);
Kiraz et al., PRA 69, 032305 (2004); Johansson et al., CPC 183, 1760 (2012); Senellart et al., Nat. Nano. 12, 1026 (2017) (last three from memory: check).
MIT licence.
