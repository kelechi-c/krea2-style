# krea 2 style matrix, 1k new styles: spec

Goal: 1,000 new, highly aesthetic, artistically diverse styles for Krea 2. Each has 4 subjects written for that style. The output trains the
random-code (`--sref <int>`) space of chameleon-k2. Averaging the 4 renders per style must cancel the subject and leave only the style.
So the style prompt must fully define the look, and the 4 subjects must differ a lot from each other.

## One JSON object per line (jsonl)
{"style_id": "k1_<nnnn>_<short_slug>", "style_name": "Title Case Name", "category": "<category>", "source": "<author model>",
 "inspiration": "short note: movement / technique / tradition / photo practice it draws on (no living artists' names)",
 "style_prompt": "...", "subjects": [{"subject_id": "<family_initial><nn>_<slug>", "family": "<family>", "subject_prompt": "..."}, x4]}

## style_prompt (35-75 words)
- Concrete visual description:
  - medium and mark-making / capture method
  - palette (named colours)
  - light behaviour
  - texture and surface
  - edge quality
  - composition tendencies
  - finish / grain / print artefacts
- Specific enough that two people would picture the same look. Avoid empty adjectives like "beautiful", "stunning", "masterpiece", "8k".
- No living artists' names, no brand names, no text, letters, logos or watermarks (say "no lettering" if a poster style tends to add it).
- Historical movements and techniques are fine (ukiyo-e, fauvism, cyanotype, risograph...).
- Must not duplicate anything in existing_styles.txt or another new style. Near-variants must differ visibly (palette AND technique, not one word).
- Written so it reads after the subject as "<subject_prompt>, rendered in <style_prompt>."

## subjects (4 per style, each 18-40 words)
- 4 DIFFERENT families out of: portrait_person, animal_creature, still_life_object, architecture_interior, street_vehicle_urban,
  landscape_environment. Balance families across your whole set.
- Vary them on purpose:
  - composition: close-up, wide establishing, overhead, low angle, profile, symmetric, off-centre
  - conditions: weather, season, time of day (unless the style fixes the lighting)
  - setup: indoor/outdoor, single subject/crowd, motion/stillness
  - people: age, culture, body type, gender
- Compatible with the style:
  - an editorial lighting style gets people / products / fashion
  - an architectural blueprint style gets buildings and machines
  - a botanical plate style gets plants / animals / objects, and so on
- A subject must not fight the style. No colours of light, medium or rendering words in the subject when the style defines them.
- Concrete nouns, poses and places. No text in the scene.

## categories and quotas (1,000 total)
claude-opus-5-5 writes (500):
  photography_editorial_lighting 100 (lighting schemes: rembrandt, butterfly, split, clamshell, rim, gelled two-tone, hard on-camera flash,
    window light, cross-polarised product, strip-box fashion, practical-lit, overcast softbox...; fashion / beauty / still-life editorial;
    film stocks; documentary and street practice), painting_fine_art 90, melting_fluid_paint 40 (melting, dripping, poured, liquid chrome,
    wax), mono_accent_interleaved 30 (monochrome with bright colour interleaved: spot colour, colour bands, selective colour),
    printmaking_graphic 80, illustration_editorial 80, textile_material_craft 40, world_traditional_art 40
gemini-4-neon writes (500):
  animation_comics 80, digital_render_game 70, tactile_3d_craft 60, surreal_experimental 70, design_poster_graphic 50,
  cinematic_genre_film 60, technical_scientific_visual 40, decorative_ornamental_arts 40, alt_process_nature_photo 30
  (plus melting-paint and monochrome+bright interleaved variants in its own categories where they fit, ~20)

ids: claude k1_0001..k1_0500, neon k1_0501..k1_1000. Subject ids are unique within a style.
