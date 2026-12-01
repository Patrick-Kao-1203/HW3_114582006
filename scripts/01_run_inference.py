import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pretty_midi
import torch
from transformers import AutoModelForCausalLM
from anticipation.convert import events_to_midi, midi_to_events
import anticipation.sample as ant_sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.decoding import GenerationCollapseError, custom_decoding, set_seed
from src.metrics import evaluate_segment

def make_prompt_midi(src_path, dst_path, prompt_sec=8.0):
    orig_pm = pretty_midi.PrettyMIDI(str(src_path))
    prompt_pm = pretty_midi.PrettyMIDI()
    for inst in orig_pm.instruments:
        if inst.is_drum:
            continue
        new_inst = pretty_midi.Instrument(program=inst.program, name=inst.name)
        for n in inst.notes:
            if n.start < prompt_sec:
                new_inst.notes.append(pretty_midi.Note(
                    velocity=n.velocity, pitch=n.pitch,
                    start=n.start, end=min(n.end, prompt_sec)
                ))
        if new_inst.notes:
            prompt_pm.instruments.append(new_inst)
    prompt_pm.write(str(dst_path))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment_config.json")
    parser.add_argument("--pop909-dir", default="data/POP909-Dataset")
    parser.add_argument("--out-csv", default="results/formal_results.csv")
    parser.add_argument("--midi-dir", default="data/generated_midis")
    args = parser.parse_args()

    cfg_data = json.loads(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(cfg_data["model_id"]).to(device)
    if device == "cuda":
        model = model.half()
    model.eval()

    all_mids = {
        p.stem: p for p in sorted(Path(args.pop909_dir).rglob("*.mid"))
        if "versions" not in str(p) and p.stem.isdigit()
    }
    midi_dir = Path(args.midi_dir)
    midi_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    records, done_keys = [], set()
    if out_csv.exists():
        df_old = pd.read_csv(out_csv, dtype={"song_id": str})
        records = df_old.to_dict("records")
        done_keys = set(zip(df_old["song_id"], df_old["config"], df_old["seed"].astype(int)))

    for sid in cfg_data["selected_songs"]:
        song_path = all_mids[sid]
        if (sid, "human_gt", 0) not in done_keys:
            hm = evaluate_segment(song_path, 8.0, 24.0)
            hm.update({"song_id": sid, "config": "human_gt", "group": "human",
                       "T": np.nan, "top_p": np.nan, "rp": np.nan, "seed": 0,
                       "collapsed": False, "gen_sec": 0.0, "error": ""})
            records.append(hm)
            done_keys.add((sid, "human_gt", 0))

        prompt_path = midi_dir / f"{sid}_prompt.mid"
        if not prompt_path.exists():
            make_prompt_midi(song_path, prompt_path, 8.0)
        prompt_events = midi_to_events(str(prompt_path))

        for cfg in cfg_data["configs"]:
            for seed in cfg["seeds"]:
                if (sid, cfg["name"], seed) in done_keys:
                    continue
                t0 = time.time()
                set_seed(seed)
                try:
                    with custom_decoding(cfg["T"], cfg["top_p"], cfg["rp"], max_notes=cfg_data["max_notes_cutoff"]):
                        gen_events = ant_sample.generate(
                            model, start_time=8, end_time=24, inputs=prompt_events, top_p=cfg["top_p"]
                        )
                    out_mid = midi_dir / f"{sid}_{cfg['name']}_s{seed}.mid"
                    events_to_midi(gen_events).save(str(out_mid))
                    m = evaluate_segment(out_mid, 8.0, 24.0)
                    m.update({"song_id": sid, "config": cfg["name"], "group": cfg["group"],
                              "T": cfg["T"], "top_p": cfg["top_p"], "rp": cfg["rp"], "seed": seed,
                              "collapsed": False, "gen_sec": round(time.time() - t0, 2), "error": ""})
                except GenerationCollapseError as e:
                    m = {"valid": False, "note_count": cfg_data["max_notes_cutoff"],
                         "note_density": np.nan, "pc_entropy": np.nan, "scale_consistency": np.nan,
                         "pitch_range": np.nan, "groove_consistency": np.nan, "rep_4gram_ratio": np.nan,
                         "song_id": sid, "config": cfg["name"], "group": cfg["group"],
                         "T": cfg["T"], "top_p": cfg["top_p"], "rp": cfg["rp"], "seed": seed,
                         "collapsed": True, "gen_sec": round(time.time() - t0, 2), "error": str(e)}
                records.append(m)
                done_keys.add((sid, cfg["name"], seed))
        pd.DataFrame(records).to_csv(out_csv, index=False)
        print(f"Saved progress through song {sid} ({len(done_keys)} rows)")

if __name__ == "__main__":
    main()
