# sheets

image sheets: reference at the left of each row, then one render per arm; under each render csd and dino to the unedited reference (csd higher = more style, dino lower = less copying). rows are the two scenes.

- sheets/image_s01.jpg: red night cel, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s02.jpg: abstract impasto, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s03.jpg: chalk gouache, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s04.jpg: retro cel scenery, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s05.jpg: surreal pastel blue, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s06.jpg: blue noir photo, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s07.jpg: soft pastel, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s08.jpg: red black ink, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s09.jpg: geometric poster, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s10.jpg: crimson toile, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s11.jpg: red teal blur, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s12.jpg: lilac ink sketch, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s13.jpg: saturated portrait, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s14.jpg: flat sport comic, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s15.jpg: faceted sunset, arms: baseline, k1 fisher variant; two scenes
- sheets/image_s16.jpg: summer linework, arms: baseline, k1 fisher variant; two scenes

## glossary

- baseline: style tokens reach every dit block
- old space (219 styles): the current code space
- k1 pca space: style-mean pca on 219 krea styles + 1000 k1 styles (old default recipe)
- k1 fisher space: fisher fit on the same krea-only styles (ideas C2 recipe)
- k1 fisher variant: picture path through the k1 fisher encoder
- csd = style match, higher is better; dino = copying, lower is better
- code sheets: no reference exists, so csd / dino under a code render compare it with the same code's first-prompt render in that arm

code sheets: one row per shared prompt (p1..p6), arms across; under each render csd and dino to the same code's p1 render in that arm (the p1 row is the anchor and has no numbers; no reference exists for a code).

- sheets/code_271828.jpg: code 271828 (the copying code), arms: old space (219 styles), k1 pca space, k1 fisher space
- sheets/code_80801.jpg: code 80801, arms: old space (219 styles), k1 pca space, k1 fisher space
- sheets/code_515099.jpg: code 515099, arms: old space (219 styles), k1 pca space, k1 fisher space
- sheets/code_902104.jpg: code 902104, arms: old space (219 styles), k1 pca space, k1 fisher space
- sheets/code_1415926.jpg: code 1415926, arms: old space (219 styles), k1 pca space, k1 fisher space
- sheets/code_333777.jpg: code 333777, arms: old space (219 styles), k1 pca space, k1 fisher space
- sheets/code_884210.jpg: code 884210, arms: old space (219 styles), k1 pca space, k1 fisher space
