"""
qd_cavity.py -- Cavity-QED model of a quantum-dot single-photon source (QuTiP).

Physical model (rotating frame of the emitter, hbar = 1):
    H = Delta a^dag a + g (a^dag sigma_- + a sigma_+)  [+ (Omega/2)(sigma_+ + sigma_-)]
    c_ops = sqrt(gamma) sigma_-            emitter decay into non-cavity modes
            sqrt(kappa) a                  cavity leakage (the collected photon)
            sqrt(gamma_star/2) sigma_z     pure dephasing (phonons / charge noise)
All rates are in units of gamma (the free-space decay rate, 1/T1).  With a
typical T1 ~ 1 ns, one unit of time = 1 ns and gamma = 1 ns^-1 ~ 0.66 ueV.
"""
import numpy as np
import qutip as qt

# ---------- default parameters (units of gamma) ----------
GAMMA = 1.0      # emitter decay rate into leaky modes
KAPPA = 100.0    # cavity decay rate (Q ~ 1e4 micropillar for gamma ~ 1/ns)
G     = 11.0     # coupling; bad-cavity condition kappa > 4g satisfied (100 > 44)


def purcell_factor(g=G, kappa=KAPPA, gamma=GAMMA, delta=0.0):
    """Analytical bad-cavity Purcell factor Gamma_cav/gamma (Lorentzian in Delta)."""
    return 4 * g**2 / (kappa * gamma) / (1 + (2 * delta / kappa) ** 2)


def operators(n_cav=4):
    """Return (a, sm) on the cavity (x) emitter space."""
    a = qt.tensor(qt.destroy(n_cav), qt.qeye(2))
    sm = qt.tensor(qt.qeye(n_cav), qt.destroy(2))   # |1> = excited, |0> = ground
    return a, sm


def build(delta=0.0, g=G, kappa=KAPPA, gamma=GAMMA, gamma_star=0.0,
          omega=0.0, n_cav=4, n_th=0.0):
    a, sm = operators(n_cav)
    sz = 2 * sm.dag() * sm - 1
    H = delta * a.dag() * a + g * (a.dag() * sm + a * sm.dag())
    if omega:
        H = H + 0.5 * omega * (sm + sm.dag())
    c_ops = [np.sqrt(kappa) * a, np.sqrt(gamma) * sm]
    if gamma_star > 0:
        c_ops.append(np.sqrt(gamma_star / 2) * sz)
    return H, c_ops, a, sm


def excited_state(n_cav=4):
    return qt.tensor(qt.basis(n_cav, 0), qt.basis(2, 1))


# ---------- 1. Purcell effect ----------
def decay_rate(delta, g=G, kappa=KAPPA, gamma=GAMMA, gamma_star=0.0, tmax=None):
    """Total decay rate of the excited dot, Gamma_tot, from an exponential fit
    of P_e(t) = <sigma+ sigma-> after the short cavity transient (t > 6/kappa)."""
    H, c_ops, a, sm = build(delta, g, kappa, gamma, gamma_star, n_cav=3)
    tmax = tmax or 25.0 / gamma
    t = np.concatenate([np.linspace(0, 0.5, 400, endpoint=False),
                        np.linspace(0.5, tmax, 2500)])
    res = qt.mesolve(H, excited_state(3), t, c_ops, e_ops=[sm.dag() * sm])
    pe = res.expect[0]
    t0 = 6.0 / kappa
    mask = (t > t0) & (pe > 1e-6)
    # fit only over the first ~4 lifetimes of the slow decay
    slope0 = -np.polyfit(t[mask][:200], np.log(pe[mask][:200]), 1)[0]
    mask &= t < t0 + 4.0 / slope0
    slope = -np.polyfit(t[mask], np.log(pe[mask]), 1)[0]
    return slope, t, pe


def exact_decay_rate(delta, g=G, kappa=KAPPA, gamma=GAMMA):
    """Exact single-excitation (no approximation) population decay rate:
    slowest eigenvalue of H_eff = [[-i gamma/2, g], [g, delta - i kappa/2]]."""
    Heff = np.array([[-0.5j * gamma, g], [g, delta - 0.5j * kappa]])
    ev = np.linalg.eigvals(Heff)
    return -2 * ev.imag.max()


# ---------- 2. g2(tau) ----------
def g2_dot_cavity(omega, taulist, delta=0.0, g=G, kappa=KAPPA, gamma=GAMMA,
                  gamma_star=0.0):
    """HBT g2(tau) of the cavity output under weak CW resonant driving of the dot."""
    H, c_ops, a, sm = build(delta, g, kappa, gamma, gamma_star, omega=omega)
    return qt.coherence_function_g2(H, None, taulist, c_ops, a)[0].real


def g2_coherent(taulist, kappa=KAPPA, eps=1.0, n_cav=25):
    """Laser-like light: driven, damped cavity mode (Poissonian, g2 = 1)."""
    a = qt.destroy(n_cav)
    H = eps * (a + a.dag())
    return qt.coherence_function_g2(H, None, taulist, [np.sqrt(kappa) * a], a)[0].real


def g2_thermal(taulist, kappa=KAPPA, n_th=1.0, n_cav=40):
    """Thermal light: cavity mode in contact with a hot bath (g2(0) = 2)."""
    a = qt.destroy(n_cav)
    c = [np.sqrt(kappa * (n_th + 1)) * a, np.sqrt(kappa * n_th) * a.dag()]
    return qt.coherence_function_g2(0 * a.dag() * a, None, taulist, c, a)[0].real


# ---------- 3. Indistinguishability ----------
def indistinguishability(gamma_star=0.0, delta=0.0, g=G, kappa=KAPPA, gamma=GAMMA,
                         tmax=None, nt=240, ntau=240, emitter_only=False):
    """Two-photon (HOM) indistinguishability of photons from successive pulses,
        I = 2 * int_0^inf dt int_0^inf dtau |G1(t,tau)|^2 / (int_0^inf n(t) dt)^2
    with G1(t,tau) = <a^dag(t) a(t+tau)>, n(t) = <a^dag a>(t)
    (Kiraz et al., PRA 69, 032305 (2004)).  The denominator makes I independent
    of the collection efficiency.  Bare-emitter limit: I = Gamma/(Gamma + 2 gamma*).
    emitter_only=True uses sigma_- instead of the cavity field (free-space dot).
    Returns I, Gamma_tot."""
    Gam, _, _ = decay_rate(delta, g, kappa, gamma, 0.0)
    tmax = tmax or 9.0 / Gam
    def grid(n):   # dense at short times to resolve the fast cavity transient
        return np.unique(np.concatenate([np.linspace(0, 0.3, n // 2),
                                         np.linspace(0.3, tmax, n - n // 2)]))
    tl, taul = grid(nt), grid(ntau)
    H, c_ops, a, sm = build(delta, g, kappa, gamma, gamma_star, n_cav=3)
    op = sm if emitter_only else a
    psi0 = excited_state(3)
    n_t = qt.mesolve(H, psi0, tl, c_ops, e_ops=[op.dag() * op]).expect[0]
    # reverse=True gives <A(t) B(t+tau)> -> A = op^dag, B = op
    G1 = qt.correlation_2op_2t(H, psi0, tl, taul, c_ops, op.dag(), op, reverse=True)
    inner = np.trapezoid(np.abs(G1) ** 2, taul, axis=1)
    num = 2 * np.trapezoid(inner, tl)
    den = np.trapezoid(n_t, tl) ** 2
    return num / den, Gam


def hom_dip(delay, indist, Gam):
    """Coincidence probability vs. delay for two exponentially decaying photons:
        P(delta) = 1/2 [1 - I exp(-Gamma |delta|)]."""
    return 0.5 * (1 - indist * np.exp(-Gam * np.abs(delay)))
