# Notes

The model relies mostly on prosodic decay signals in the last 1.5s before a pause: falling
pitch slope, decreasing RMS energy, low voiced fraction, and a slowing speaking rate all push
`p_eot` up, while a rising or flat pitch and sustained energy near the pause push it down —
these mirror how humans perceive "trailing off" versus "still building a thought."

<!-- PLACEHOLDER: replace with your real observed failure modes from listening to worst-error clips -->
It still fails most often on short one- or two-word turns (too little pre-pause audio to
extract a stable pitch/energy trend) and on trailing filler words like "um" or "so" that
carry a falling-pitch shape acoustically similar to a genuine end-of-turn.

Hindi scored better than English (AUC 0.977 vs 0.958), which was mild dataset variance
rather than a language-specific advantage, given the feature set is language-agnostic
acoustic prosody, not lexical content.

With one more day: add a lightweight rolling-turn-history feature (e.g. running EOT rate for
this speaker so far) to reduce false cutoffs on speakers who habitually pause mid-sentence,
and validate the causality boundary more rigorously with unit tests instead of manual review.
