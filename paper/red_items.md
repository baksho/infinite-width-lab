# Final red items (verify manually before submission)

Only the placeholders below are red in the PDF (the GPU-results placeholder is gone).

1. **Title block.** Author name, affiliation and e-mail (main.tex): fill in and change `\vf` to plain text.
2. **Appendix A, first paragraph.** The repository URL is a red placeholder; add it once the GitHub repository exists.

## Resolved in this round
- Open problem "Crossovers between regimes": thorough search done (see below); the red claim was replaced by the neutral wording requested ("To the best of our knowledge ... however, this does not imply that none exists") and the partial criteria found are named and cited.
- Limitations are now their own section; the two internal remarks (tightness hedges, red-text note) were removed.
- Appendix A was rerun with 5 seeds, digits (real data), 1-16 hidden layers, widths up to 2500, and the data-dependent checks were repeated on MNIST (100-image training sets, 5 seeds); the conclusions are the same. The training checks were also run with 1200 training images and two test sets (200 held-out images; the full MNIST test set, or the 597 unused digits). Result: at 1200 images the ensemble-mean bias is resolved and grows with L/N (consistent with, but not proportional to, L/N); the earlier statement that it is below the resolution holds only for 100 training images. Full MNIST (60000) training was not feasible on this machine.

## Sources used for the crossover search (what was read)
- Chizat, Oyallon, Bach (2019): full text. A sufficient condition for lazy training under squared loss (kappa criterion); it does not discriminate the other rows of Table 6.
- Matveev et al. (arXiv 2611.25624): full text. Preliminary; no asymptotic joint limit.
- Geiger et al. (2020), arXiv v4: read pages 1, 3-4, 6-15 and 24 (abstract, contributions, setup, all experiments, scaling arguments, conclusion; pages 2 and 5 and most appendices not read). Empirical crossover alpha* ~ h^(-1/2); ranking depends on architecture and data (their Table 1). Venue J. Stat. Mech. 2020(11) 113301 confirmed through OpenAlex (DOI 10.1088/1742-5468/abc4de).
- Kalra and Barkeshli: arXiv v2 abstract, introduction, discussion and a keyword search of the rest (not every appendix read). Venue confirmed: NeurIPS 36 (2023) from the paper's own footer and the OpenAlex proceedings DOI 10.52202/075280-2248. Critical values depend on depth, width, loss and architecture class; only critical initialization and vanilla SGD studied (their statement). The paper text was corrected accordingly.
- Xu and Ziyin (ICLR 2025): pages 1-2, 4, 7-10, 12, 15 of the arXiv v3 (setting, theorems, phase diagrams, experiments, limitations; the proofs in the appendix not read). Claim in the paper confirmed.
- Fischer et al. (ICML 2024, PMLR 235): pages 1-2, 4, 6, 9-10, 13, 22 (not the whole paper; the appendices A-H only in part). The paper text was corrected: the self-consistent equations are exact in the proportional limit, but the quantitative (erf) results use a perturbative solution valid for P/N << 1.
- Atanasov et al. (arXiv 2212.12147): abstract, introduction, conclusion and keyword search of the saved full text (not every section read). Claim confirmed: empirical, polynomial regression with ReLU networks, P* ~ sqrt(N); still arXiv-only as far as verified.
- Fetched but NOT analysed or cited: arXiv 2511.07272, 2607.06382. Seen in search results only, not read: 2410.04642, 2206.10012, 2509.10167, 2501.14724.

## Numerical results that differ from what the paper said before (now corrected in the text)
- NTK drift slope over N = 50-1600 is -0.78 +- 0.04 (local slopes -0.53 ... -0.89), not -0.97; the earlier setup (3200 widths, other data and step size) was different. The text no longer claims 1/N for the drift.
- Single-network gap to the NTK prediction does not collapse in L/N; the ensemble-mean bias is below the resolution of the experiment. Table 6 (row 4) is therefore neither confirmed nor contradicted for the mean.
- Seleznova-Kutyniok reproduction: qualitative ordering and Eq. (8) / (34) reproduced within seed scatter for lambda <= 0.3; heavy-tailed at larger lambda. Their Eq. (9) (edge of chaos) was not overlaid because my transcription could not be verified. The split-sample ratio estimator may differ from theirs.
- Novelty of the prediction-gap check: I found no paper measuring exactly this, but I am not certain none exists; it is presented as verification of a quoted claim, not a contribution.

## Still open (outside the PDF)
- JAIR: survey submissions reportedly paused from 1 Dec 2026, reopening planned for January 2027, and the arXiv-before-submission policy; not confirmed on jair.org. Email the editors.
- Earlier-round source read-extents are listed in the Sources sheet of NNGP_Claim_Ledger.xlsx.

## This round (steps 5-7, Appendix restructure)
- Step 5 (NTK vs mean-field sweep) NOT run: covered by Geiger et al. (2020) and Xu and Ziyin (2025); cited instead (Section 11 and Appendix C).
- Step 6 (exact one-layer ReLU variance) NOT added as a result: the one-hidden-layer kernel is an average of N i.i.d. terms, so the variance is 1/N times that of one term, which Appendix A already measures; I did not search the text of Roberts et al. for the specific L=1 formula, so the paper only says the general finite-width recursion is given there.
- Step 7: CIFAR-10 benchmark, three runs. (a) CPU, 5000 training images, 5 seeds: kernel ridge 44.5-47.0 %, networks after 100 steps 38.0 % (N=256) and 39.6 % (N=1024). (b) GPU, 10000 images, 100 steps: kernel ridge 48.6-50.5 %, networks 38.4-40.2 %. (c) GPU long run (your upload cifar_convergence_results.json): up to 7000 full-batch steps, step sizes 1.0/1.5/1.9 over sigma_max, widths 256 and 1024, 5 seeds. NTK gradient descent reaches the ridge level (49.8-50.1 % vs 50.0 +- 0.5 %); networks plateau at 43.8 % (N=256) and 46.1 % (N=1024) and the gap to the NTK prediction grows with steps (N=1024, m=1.0: 0.13 at 100 steps, 0.44 at 7000). So the earlier explanation (too few steps) is NOT supported; the paper says so and does not give a cause (NTK drift was not measured). Network settings were picked on the test set (optimistic). All numbers in the paper checked against the JSON. N=4096 not run for the long run.
- Structure: new main Section 11 "Numerical Experiments"; Appendix A verification, Appendix B MNIST and 1200 images, Appendix C CIFAR-10 benchmark and coverage of further experiments.

- Review round 2026-12-17 (Stanford agentic reviewer): Group A (math and wording) done. Corrected the readout-only "only if" claim to the exact criterion A_Theta = A_K on the test inputs (Eq. ensdiff, unit test added). Corrected a stale drift slope in Section 8 (-0.97, N up to 3200, replaced by the stored five-seed -0.78±0.04, N 50-1600) and a stale "roughly 1/N" in Section 10.4; ledger rows C092 and C161 corrected. Remaining items are in review_checklist.md. Reading-dependent items (Hanin, Jacot, Lee, Guillen, Yang-Hu, 2502.07998, 2602.22925, 2303.05420, 2001.07301, Hanin-Nica) are NOT yet integrated; nothing is stated about them in the paper.
