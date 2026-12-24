"""run_all.py -- reproduces every figure and number of Project 1 (about 2 minutes)."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qd_cavity as q
from perceval_bridge import hom_visibility, hom_coincidence

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 130})
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
OUT = {}
t0 = time.time()
g, kappa, gamma = q.G, q.KAPPA, q.GAMMA
print(f"Parameters (units of gamma): g={g}, kappa={kappa}, gamma={gamma}; "
      f"bad-cavity check kappa > 4g: {kappa > 4*g}")

# =============== Part 1: Purcell effect ===============
deltas = np.linspace(-3 * kappa, 3 * kappa, 41)
F_qutip = np.array([q.decay_rate(d)[0] - gamma for d in deltas]) / gamma
F_exact = np.array([q.exact_decay_rate(d) - gamma for d in deltas]) / gamma
dd = np.linspace(-3 * kappa, 3 * kappa, 400)
F_formula = q.purcell_factor(delta=dd)
OUT["purcell"] = {
    "F0_formula": float(q.purcell_factor()),
    "F0_qutip": float(F_qutip[len(deltas)//2]),
    "F0_exact_eigenvalue": float(F_exact[len(deltas)//2]),
    "max_abs_dev_qutip_vs_exact": float(np.max(np.abs(F_qutip - F_exact))),
}
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
ax[0].plot(dd / kappa, F_formula, "k--", label=r"bad-cavity formula $\frac{4g^2}{\kappa\gamma}\frac{1}{1+(2\Delta/\kappa)^2}$")
ax[0].plot(deltas / kappa, F_exact, color="tab:green", lw=1.5, label="exact (eigenvalue of $H_{eff}$)")
ax[0].plot(deltas / kappa, F_qutip, "o", color="tab:blue", ms=4, label="QuTiP master equation")
ax[0].set_xlabel(r"detuning $\Delta/\kappa$"); ax[0].set_ylabel(r"Purcell factor $\Gamma_{cav}/\gamma$")
ax[0].set_title("Purcell enhancement vs detuning"); ax[0].legend(fontsize=7.5)
for d, c in [(0, "tab:red"), (kappa, "tab:orange"), (3 * kappa, "tab:gray")]:
    G_, t, pe = q.decay_rate(d)
    m = t < 1.2
    ax[1].semilogy(t[m], pe[m], c=c, label=fr"$\Delta/\kappa$={d/kappa:.0f}:  $\Gamma_{{tot}}$={G_:.2f}$\gamma$")
ax[1].set_ylim(1e-3, 1.2); ax[1].set_xlabel(r"time ($1/\gamma$)"); ax[1].set_ylabel(r"excited-state population")
ax[1].set_title("Faster decay on resonance"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig1_purcell.png"); plt.close(fig)
print("Part 1 done", OUT["purcell"], f"{time.time()-t0:.0f}s")

# =============== Part 2: g2(tau) ===============
Gam0 = q.decay_rate(0)[0]
tau = np.linspace(0, 3.0, 600)
g2_sps = q.g2_dot_cavity(0.1 * Gam0, tau)
g2_las = q.g2_coherent(tau)
g2_th = q.g2_thermal(tau)
om = np.array([0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]) * Gam0
g20 = np.array([q.g2_dot_cavity(o, np.array([0.0, 0.01]))[0] for o in om])
OUT["g2"] = {"dot_cavity_g2_0_at_Omega=0.1Gamma": float(g2_sps[0]),
             "laser_g2_0": float(g2_las[0]), "thermal_g2_0": float(g2_th[0])}
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
ax[0].plot(tau, g2_th, label="thermal (g2(0)=2)", c="tab:orange")
ax[0].plot(tau, g2_las, label="laser (g2=1)", c="tab:gray")
ax[0].plot(tau, g2_sps, label=f"dot-cavity, weak drive (g2(0)={g2_sps[0]:.3f})", c="tab:blue", lw=2)
ax[0].set_xlabel(r"delay $\tau$ ($1/\gamma$)"); ax[0].set_ylabel(r"$g^{(2)}(\tau)$")
ax[0].set_title("Hanbury Brown-Twiss: antibunching"); ax[0].legend(fontsize=8); ax[0].set_ylim(0, 2.2)
ax[1].loglog(om / Gam0, g20, "o-", c="tab:blue")
ax[1].set_xlabel(r"drive strength $\Omega/\Gamma_{tot}$"); ax[1].set_ylabel(r"$g^{(2)}(0)$")
ax[1].set_title("Purity vs drive strength"); 
fig.tight_layout(); fig.savefig("figures/fig2_g2.png"); plt.close(fig)
print("Part 2 done", OUT["g2"], f"{time.time()-t0:.0f}s")

# =============== Part 3: indistinguishability ===============
gstars = np.array([0, 0.25, 0.5, 1, 2, 3, 5])
I_cav, I_bare, Gam_c = [], [], None
for gs in gstars:
    Ic, Gam_c = q.indistinguishability(gs)
    Ib, Gam_b = q.indistinguishability(gs, g=0.0, emitter_only=True)
    I_cav.append(Ic); I_bare.append(Ib)
I_cav, I_bare = np.array(I_cav), np.array(I_bare)
gs_f = np.linspace(0, 5, 200)
OUT["indist"] = {"Gamma_cav": float(Gam_c), "Gamma_bare": float(Gam_b),
                 "gamma_star": gstars.tolist(), "I_cavity": I_cav.tolist(), "I_bare": I_bare.tolist(),
                 "max_dev_bare_vs_formula": float(np.max(np.abs(I_bare - Gam_b/(Gam_b+2*gstars)))),
                 "max_dev_cav_vs_formula": float(np.max(np.abs(I_cav - Gam_c/(Gam_c+2*gstars))))}
# I vs Purcell factor at fixed dephasing
gs_fix = 1.0
gvals = np.array([0, 3, 5, 7, 9, 11, 13, 16, 20.0])
I_F, F_g = [], []
for gv in gvals:
    if gv == 0:
        I_, Gm = q.indistinguishability(gs_fix, g=0.0, emitter_only=True)
    else:
        I_, Gm = q.indistinguishability(gs_fix, g=gv)
    I_F.append(I_); F_g.append(Gm / gamma - 1)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
ax[0].plot(gs_f, Gam_b/(Gam_b+2*gs_f), "k--", label=r"bare: $\Gamma/(\Gamma+2\gamma^*)$, $\Gamma=\gamma$")
ax[0].plot(gs_f, Gam_c/(Gam_c+2*gs_f), ":", c="tab:red", label=fr"$\Gamma_{{tot}}=${Gam_c:.2f}$\gamma$ (Purcell)")
ax[0].plot(gstars, I_bare, "s", c="tab:gray", label="QuTiP: free-space dot")
ax[0].plot(gstars, I_cav, "o", c="tab:red", label="QuTiP: dot in cavity")
ax[0].axhline(0.9, c="g", lw=.8, ls="-."); ax[0].text(3.2, 0.915, "I = 0.9", color="g", fontsize=8)
ax[0].set_xlabel(r"pure dephasing $\gamma^*/\gamma$"); ax[0].set_ylabel("indistinguishability $I$")
ax[0].set_title("Dephasing degrades $I$; Purcell rescues it"); ax[0].legend(fontsize=8); ax[0].set_ylim(0, 1.05)
Fx = np.linspace(0, max(F_g), 100)
ax[1].plot(1 + Fx, (1 + Fx) / (1 + Fx + 2 * gs_fix), "k--", label=r"$\Gamma/(\Gamma+2\gamma^*)$")
ax[1].plot(1 + np.array(F_g), I_F, "o", c="tab:red", label="QuTiP")
ax[1].set_xlabel(r"$\Gamma_{tot}/\gamma = 1+F_P$"); ax[1].set_ylabel("$I$")
ax[1].set_title(fr"$I$ vs Purcell factor ($\gamma^*=${gs_fix}$\gamma$)"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig3_indistinguishability.png"); plt.close(fig)
print("Part 3 done", OUT["indist"], f"{time.time()-t0:.0f}s")

# =============== Part 4: Perceval bridge ===============
# HOM dip vs time delay (two exponentially decaying photons, I from QuTiP)
delay = np.linspace(-3, 3, 600)
gs_ex = 1.0
I_b = np.interp(gs_ex, gstars, I_bare); I_c = np.interp(gs_ex, gstars, I_cav)
# effective background -> g2 seen by Perceval:  g2 = g2_s (1-f)^2 + 2 f (1-f) + f^2
def g2_with_background(g2_s, f): return g2_s * (1 - f) ** 2 + 2 * f * (1 - f) + f ** 2
g2_s = float(g2_sps[0])
cases = {"ideal source": (1.0, 0.0, 1.0),
         "free-space dot": (I_b, g2_s, 0.7),
         "dot in cavity": (I_c, g2_s, 0.7),
         "dot in cavity + 0.5% laser leakage": (I_c, g2_with_background(g2_s, 0.005), 0.7)}
OUT["perceval"] = {}
for name, (I_, g2_, T_) in cases.items():
    OUT["perceval"][name] = {"I": float(I_), "g2": float(g2_), "T": T_,
                             "V_perceval": float(hom_visibility(I_, g2_, T_)),
                             "V_ideal_formula_(=I)": float(I_)}
    print(f"  {name:38s} I={I_:.3f} g2={g2_:.4f} T={T_}  -> V_Perceval={OUT['perceval'][name]['V_perceval']:.3f}")
# visibility vs gamma* from Perceval
Vp0 = [hom_visibility(i, 0.0, 1.0) for i in I_cav]
Vp1 = [hom_visibility(i, g2_with_background(g2_s, 0.005), 0.7) for i in I_cav]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for lab, Ii, Gm, c in [("free-space dot", I_b, gamma, "tab:gray"), ("dot in cavity", I_c, Gam_c, "tab:red")]:
    ax[0].plot(delay, q.hom_dip(delay, Ii, Gm), label=f"{lab}  (I={Ii:.2f}, $\\Gamma$={Gm:.2f}$\\gamma$)", c=c, lw=2)
ax[0].axhline(.5, c="k", ls="--", lw=.8)
ax[0].set_xlabel(r"delay between the photons ($1/\gamma$)"); ax[0].set_ylabel("coincidence probability")
ax[0].set_title(fr"HOM dip, $\gamma^*=${gs_ex}$\gamma$"); ax[0].legend(fontsize=8); ax[0].set_ylim(0, .55)
ax[1].plot(gstars, I_cav, "k--", label="$I$ from QuTiP (target $V$)")
ax[1].plot(gstars, Vp0, "o-", c="tab:blue", label="Perceval $V$: $g^{(2)}$=0, $T$=1")
ax[1].plot(gstars, Vp1, "s-", c="tab:orange", label=f"Perceval $V$: $g^{{(2)}}$={g2_with_background(g2_s,0.005):.3f}, $T$=0.7")
ax[1].set_xlabel(r"pure dephasing $\gamma^*/\gamma$"); ax[1].set_ylabel("HOM visibility $V$")
ax[1].set_title("QuTiP emitter  $\\rightarrow$  Perceval HOM"); ax[1].legend(fontsize=8); ax[1].set_ylim(0, 1.05)
fig.tight_layout(); fig.savefig("figures/fig4_perceval_bridge.png"); plt.close(fig)
json.dump(OUT, open("results/results.json", "w"), indent=2)
print("all done", f"{time.time()-t0:.0f}s")
