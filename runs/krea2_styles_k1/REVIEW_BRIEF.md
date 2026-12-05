# k1 style review brief

Images are generated with Krea-2-Turbo from "<subject_prompt>, rendered in <style_prompt>." A style encoder learns
style from these images, so the subject text must carry content only and the style text must carry the look only.

Schema per line (keep it): style_id, style_name, category, source, inspiration, style_prompt,
subjects[{subject_id, family, subject_prompt}] x 4. Keep style_id, order, category and source unchanged.

Rules:
1. subject_prompt 18-40 words, a concrete scene: vary viewpoint / framing (low angle, overhead, close-up, wide,
   three-quarter, from behind), pose / action, weather / season (rain, snow, fog, wind ok), setting, props, number of
   figures, age, clothing materials. Vary across the 4 subjects and across styles.
2. subject_prompt must be STYLE-NEUTRAL: 0 hits for this case-insensitive regex:
   \b(risograph|anime|cel|gouache|watercolou?r|sepia|ink|print\w*|illustrat\w*|paint\w*|render\w*|grainy|halftone|crosshatch\w*|artistic|style|styliz\w*|vintage|retro|monochrom\w*|colou?r\w*|crimson|scarlet|red|black|white|cream|blue|green|yellow|orange|purple|pink|brown|gr[ae]y|beige|amber|golden|sunlit|glowing|illuminat\w*|backlit|dimly lit|well lit|moody|atmospheric|dramatic|chiaroscuro|shadows?|muted|pastel|vibrant|soft light|warm light|cool light|drawn|drawing|depict\w*|lighting|cast(?:s|ing)? light|reflect(?:s|ing)? light|neon|moonlit|dusk|sunset|golden hour|night)\b
   Also no words describing the style's look (faceted, low-poly, embroidered, knitted, felted, mosaic, etc.) in subjects.
3. The 4 subjects use 4 DIFFERENT families: portrait_person, animal_creature, still_life_object,
   architecture_interior, street_vehicle_urban, landscape_environment. Fix mislabelled families. When replacing a
   duplicate, prefer still_life_object / street_vehicle_urban / architecture_interior / landscape_environment.
   subject_id = prefix (p, a, o, i, s, l for the families in that order) + 2 digits + _slug, unique within the style.
4. Subjects must suit the style (no cars in a medieval tapestry unless a cart; macro styles get small subjects; aerial
   styles get scenes that read from above). Keep a good original subject idea, just expand it.
5. style_prompt 35-75 words, concrete (medium, technique, palette, texture, light, composition, finish). No living
   artist names, brand / trademark / film-stock / camera / studio / game names, real-person names. Lettering-prone
   formats (posters, comics, maps, manuscripts, menus, packaging, diagrams, flyers) end with "no lettering". Avoid the
   same filler words in every prompt (razor-sharp, crisp, luminous, haunting).
6. If two styles in your chunk look near-identical, make the later one distinct (medium / palette / period) and
   update style_name and inspiration.

Validate before finishing:
  python3 /tmp/claude-1000/-home-tensor-Shared-code-ml-chameleon/aa9f2e1f-3ef1-4a54-8240-35409387ea48/scratchpad/check_styles.py <your_output>
  -> 0 issues, right row count; plus a python check: 4 distinct families per style, regex hits = 0.
