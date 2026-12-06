import numpy as np
from scipy.stats import binomtest, wilcoxon

BOOTSTRAP_DRAWS = 10000


def paired_stats(diff, seed=0):
    """Estatísticas de uma diferença emparelhada (positivo = favorece o primeiro modelo).

    Teste dos sinais (empates excluídos), Wilcoxon e IC a 95% por bootstrap da média sobre épocas.
    """
    diff = np.asarray(diff, dtype=float)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    sign_p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else np.nan
    try:
        wilcoxon_p = wilcoxon(diff).pvalue if (diff != 0).any() else np.nan
    except ValueError:
        wilcoxon_p = np.nan
    draws = np.random.default_rng(seed).choice(diff, (BOOTSTRAP_DRAWS, len(diff))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"n": len(diff), "mean_diff": diff.mean(), "wins": f"{wins}/{len(diff)}", "ties": len(diff) - wins - losses,
            "sign_p": sign_p, "wilcoxon_p": wilcoxon_p, "boot_ci_low": low, "boot_ci_high": high}
