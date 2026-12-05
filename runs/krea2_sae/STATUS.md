# krea 2 sae and steering status (done, round 3)
- runpod3 old 16k: image fvu .0806, dead .586, alive 2957, style-clean 122, content-clean 1310.
- runpod4 first fix: dead .662, stopped at step 2000 gate.
- runpod5 8k pca-whitened: image fvu .0734, dead .002 (held out .010 at step 2000), alive 7557, style-clean 78, content-clean 2490, noop 0.0.
- steering scored: runs/krea2_steer/summary.json, chart runs/krea2_steer/tradeoff.png. no arm separates dino from csd.
- 16k variant not run (budget). hf: tensorkelechi/chameleon-krea2-cache sae/, sae_m8192/, steer/.
- spend: runpod5 0.95; phase 3 about 2.33 of 3.00. no pods left.
