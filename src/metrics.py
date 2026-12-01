import numpy as np
import pretty_midi

MAJOR_SCALE = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE = {0, 2, 3, 5, 7, 8, 10}
METRICS = ["note_density", "pc_entropy", "scale_consistency", "pitch_range", "groove_consistency", "rep_4gram_ratio"]

def evaluate_segment(midi_path, t_start=8.0, t_end=24.0):
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [
        n for inst in pm.instruments if not inst.is_drum
        for n in inst.notes if t_start <= n.start < t_end
    ]
    notes.sort(key=lambda n: (n.start, n.pitch))
    duration = t_end - t_start

    if len(notes) < 4:
        return {
            "valid": False, "note_count": len(notes),
            "note_density": np.nan, "pc_entropy": np.nan,
            "scale_consistency": np.nan, "pitch_range": np.nan,
            "groove_consistency": np.nan, "rep_4gram_ratio": np.nan,
        }

    pitches = [n.pitch for n in notes]
    pcs = [p % 12 for p in pitches]

    counts = np.bincount(pcs, minlength=12)
    probs = counts[counts > 0] / len(pcs)
    pc_entropy = float(-np.sum(probs * np.log2(probs)))

    best_scale = max(
        sum(1 for pc in pcs if pc in {(r + iv) % 12 for iv in tmpl}) / len(pcs)
        for r in range(12) for tmpl in (MAJOR_SCALE, MINOR_SCALE)
    )

    n_wins, bins = int(duration // 2.0), 16
    grooves = np.zeros((n_wins, bins), dtype=int)
    for n in notes:
        rel = n.start - t_start
        w, b = int(rel // 2.0), int(((rel % 2.0) / 2.0) * bins)
        if 0 <= w < n_wins and 0 <= b < bins:
            grooves[w, b] = 1
    sims = [1.0 - np.mean(np.abs(grooves[i] - grooves[i + 1])) for i in range(n_wins - 1)]

    tokens = [(n.pitch, round(n.end - n.start, 1)) for n in notes]
    ngrams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
    rep_ratio = 1.0 - (len(set(ngrams)) / len(ngrams)) if ngrams else 0.0

    return {
        "valid": True,
        "note_count": len(notes),
        "note_density": round(len(notes) / duration, 4),
        "pc_entropy": round(pc_entropy, 4),
        "scale_consistency": round(best_scale, 4),
        "pitch_range": int(max(pitches) - min(pitches)),
        "groove_consistency": round(float(np.mean(sims)) if sims else 0.0, 4),
        "rep_4gram_ratio": round(rep_ratio, 4),
    }
