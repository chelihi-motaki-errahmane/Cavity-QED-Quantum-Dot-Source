"""perceval_bridge.py -- feed the QuTiP emitter parameters into a Perceval HOM circuit."""
import numpy as np
import perceval as pcvl


def hom_coincidence(indist, g2=0.0, transmittance=1.0, brightness=1.0):
    """Probability of a two-detector coincidence (both outputs click) at the output of
    a 50:50 beam splitter fed by two photons from a noisy source, post-selected on
    >= 2 detected photons.  Threshold detectors: any output with >=1 photon in
    BOTH modes counts as a coincidence (|1,1>, |2,1>, |1,2>, ...)."""
    indist = float(np.clip(indist, 0.0, 1.0))   # remove ~1e-3 quadrature overshoot
    nm = pcvl.NoiseModel(brightness=brightness, indistinguishability=indist,
                         g2=g2, transmittance=transmittance)
    proc = pcvl.Processor("SLOS", pcvl.BS(), nm)
    proc.with_input(pcvl.BasicState([1, 1]))
    proc.min_detected_photons_filter(2)
    res = pcvl.algorithm.Sampler(proc).probs()["results"]
    return sum(p for s, p in res.items() if s[0] > 0 and s[1] > 0)


def hom_visibility(indist, g2=0.0, transmittance=1.0):
    """V = 1 - C(I) / C(I=0): dip depth relative to the distinguishable plateau,
    with the SAME g2 and transmittance in both terms."""
    return 1.0 - hom_coincidence(indist, g2, transmittance) / \
        hom_coincidence(0.0, g2, transmittance)
