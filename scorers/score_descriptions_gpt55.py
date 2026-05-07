import csv
import os
import re
import ast
import concurrent.futures
import time
from absl import app
from google3.learning.deepmind.boq.data.ditto.client import ditto
from google3.learning.gemini.human_evals.sampling import openai

BASE = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project/all updated results"
FRAME_ABLATION_BASE = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project"

MODEL_NAME = "gpt-5.5-2026-04-23"
BATCH_SIZE = 20
MAX_WORKERS = 5

SCORER_PROMPT_TEMPLATE = """
You are an expert evaluator. For each item in the provided list, decide whether the action in 'true_label' is the same as the action that the 'response' (which contains ONLY the model's thinking/description, with the final answer removed) ultimately describes.

General principles:
Read the entire description for meaning, not just keywords. The true_label must be the action the model’s overall description supports.

Negation-aware:
If the true label is explicitly negated (“not X”, “unlikely to be X”, “rather than X”, etc.), this counts against it. However, if other parts of the description strongly support the true label, it can still match.

Positive cue matching:
Treat the following as positive cues when they appear near the label (either order): “is”, “shows”, “depicts”, “represents”, “looks like”, “best described as”, “most consistent with”, “clearly”, “demonstrates”, “doing”
Also count: “best match(es)”, “matches”, “consistent with”, “resembles”, “most likely”
Near means the cue appears in the same sentence or within ~80 characters of the label name (including across line breaks/bullets).

Descriptive fallback:
If the true label name is not mentioned positively, check whether the description includes defining features or keywords characteristic of that action (e.g., “flapping/wing-like arm motions” for chicken dance). Use label-specific descriptors when available (examples you may see in responses):
360_spin: rotate, spin, full rotation, turn in place, “360”
jump_up_to_grab: jump up, reach up, grab overhead, extend arms upward
mop_floor: mop/mopping, push-pull with handle, cleaning the floor
lean_forward: bend/lean forward, torso incline
sit_on_high_stool / sit_on_step_stool: high/elevated stool, step stool, perch on stool
nursery_rhyme: nursery rhyme, sing-song, rhythmic hand/clap
laugh: laugh/laughing/chuckle
This fallback only applies if competing labels are not positively supported or are explicitly negated.

Match decision:
Mark label_match = 1 if any of these hold:
1. The true label has more positive than negative evidence.
2. The true label has at least one positive cue, and all other labels are either not positively supported or are negated.
3. The descriptive fallback applies (the text clearly matches the true label’s characteristic motion and other labels are unsupported).
Otherwise, mark label_match = 0.

Error rows:
If the response contains "ERROR:", ignore that row when calculating the percentage match.

Synonym handling:
Normalize close synonyms and wording changes (e.g., “pick up” = “pickthisup”; “embrace” = “hug”; “stand_up” = “standup”; “sit_down/sits” = “sitdown”; “walking” = “walk”; “run/running” = “jog”).

Data to evaluate (provided as a Python list of dicts):
{batch_data}

Please output your evaluation as a JSON list of objects, each containing 'video_name' and 'label_match' (0 or 1).
Example output format:
[
  {{"video_name": "vid1.avi", "label_match": 1}},
  {{"video_name": "vid2.avi", "label_match": 0}}
]
Do not include any other text or explanation outside the JSON list.
"""

FILES = [
    # === SOCIAL INTERACTIONS ===
    ("GPT-4o", "Social", "Label", "Social Interations/GPT-4o/Final_results_LABEL_INTERACTIONS_COT_gpt_4o.csv"),
    ("GPT-4o", "Social", "Intention", "Social Interations/GPT-4o/Final_results_INTENTION_INTERACTIONS_COT_gpt_4o.csv"),
    ("GPT-5", "Social", "Label", "Social Interations/GPT-5/Final_results_LABEL_INTERACTIONS_COT_gpt_5.csv"),
    ("GPT-5", "Social", "Intention", "Social Interations/GPT-5/Final_results_INTENTION_INTERACTIONS_COT_gpt_5.csv"),
    ("Gemini 2.5 Pro", "Social", "Label", "Social Interations/Gemini 2.5/results_LABEL_INTERACTIONS_COT_gemini_2.5_pro.csv"),
    ("Gemini 2.5 Pro", "Social", "Intention", "Social Interations/Gemini 2.5/results_INTENTION_INTERACTIONS_COT_gemini_2.5_pro.csv"),
    ("Gemini 3.1 Pro", "Social", "Label", "FRAME_ABLATION:results_LABEL_COT_gemini3.1_manera_frame_ablation_8frame_indiv.csv"),
    ("Gemini 3.1 Pro", "Social", "Intention", "FRAME_ABLATION:results_INTENTION_COT_gemini3.1_manera_frame_ablation_8frame_indiv.csv"),
    ("Claude Opus-4.1", "Social", "Label", "Social Interations/Claude-Opus/final_benchmark_results_INTERACTION_LABEL_anthropic_claude-opus-4-1.csv"),
    ("Claude Opus-4.1", "Social", "Intention", "Social Interations/Claude-Opus/benchmark_results_INTERACTION_INTENTION_anthropic_claude-opus-4-1.csv"),
    ("Claude Opus-4.7", "Social", "Label", "Social Interations/Opus_4.7/results_LABEL_INTERACTIONS_COT_claude_opus_4_7.csv"),
    ("Claude Opus-4.7", "Social", "Intention", "Social Interations/Opus_4.7/results_INTENTION_INTERACTIONS_COT_claude_opus_4_7.csv"),
    ("Claude Sonnet-4", "Social", "Label", "Social Interations/Claude-Sonnet/final_benchmark_results_INTERACTION_LABEL_anthropic_claude-sonnet-4-20250514.csv"),
    ("Claude Sonnet-4", "Social", "Intention", "Social Interations/Claude-Sonnet/Final_results_INTENTION_INTERACTIONS_COT_claude_sonnet_4_20250514.csv"),
    ("QWEN-2.5-VL-72B", "Social", "Label", "Social Interations/Qwen/final_benchmark_results_INTERACTION_LABEL_qwen_qwen2.5-vl-72b-instruct.csv"),
    ("QWEN-2.5-VL-72B", "Social", "Intention", "Social Interations/Qwen/Final_results_INTENTION_INTERACTIONS_COT_qwen2.5_vl_72b_instruct.csv"),

    # === SINGLE ACTOR (CMU) ===
    ("GPT-4o", "Single", "Label", "Single/GPT-4o/benchmark_results_SINGLE_LABEL_openai_gpt-4o.csv"),
    ("GPT-4o", "Single", "Intention", "Single/GPT-4o/benchmark_results_SINGLE_INTENTION_openai_gpt-4o.csv"),
    ("GPT-5", "Single", "Label", "Single/GPT-5/Final_results_SINGLE_LABEL_COT_gpt_5.csv"),
    ("GPT-5", "Single", "Intention", "Single/GPT-5/benchmark_results_SINGLE_INTENTION_openai_gpt-5.csv"),
    ("Gemini 2.5 Pro", "Single", "Label", "Single/Gemini 2.5/results_CMU_COT_label_gemini_2.5_pro.csv"),
    ("Gemini 2.5 Pro", "Single", "Intention", "Single/Gemini 2.5/results_CMU_INTENTION_COT_gemini_2.5_pro.csv"),
    ("Gemini 3.1 Pro", "Single", "Label", "FRAME_ABLATION:results_LABEL_COT_gemini3.1_cmu_frame_ablation_8frame_indiv.csv"),
    ("Gemini 3.1 Pro", "Single", "Intention", "FRAME_ABLATION:results_INTENTION_COT_gemini3.1_cmu_frame_ablation_8frame_indiv.csv"),
    ("Claude Opus-4.1", "Single", "Label", "Single/Opus_4.1/benchmark_results_SINGLE_LABEL_anthropic_claude-opus-4-1.csv"),
    ("Claude Opus-4.1", "Single", "Intention", "Single/Opus_4.1/Final_results_SINGLE_INTENTION_COT_claude_opus_4_1.csv"),
    ("Claude Opus-4.7", "Single", "Label", "Single/Opus_4.7/results_CMU_label_COT_claude_opus_4_7.csv"),
    ("Claude Opus-4.7", "Single", "Intention", "Single/Opus_4.7/results_CMU_intention_COT_claude_opus_4_7.csv"),
    ("Claude Sonnet-4", "Single", "Label", "Single/Claude Sonnet/benchmark_results_SINGLE_LABEL_anthropic_claude-sonnet-4-20250514.csv"),
    ("Claude Sonnet-4", "Single", "Intention", "Single/Claude Sonnet/benchmark_results_SINGLE_INTENTION_anthropic_claude-sonnet-4-20250514.csv"),
    ("QWEN-2.5-VL-72B", "Single", "Label", "Single/Qwen 2.5/Final_results_SINGLE_LABEL_COT_qwen2.5_vl_72b_instruct.csv"),
    ("QWEN-2.5-VL-72B", "Single", "Intention", "Single/Qwen 2.5/Final_results_SINGLE_INTENTION_COT_qwen2.5_vl_72b_instruct.csv"),
]

def get_vlm_response_gpt(prompt):
    contents = [openai.Content(type="text", text=prompt)]
    ditto_client = ditto.DittoClient("gemini_evals_openai_tier2", use_cache=True, rotate_key=True)
    openai_client = openai.OpenAIClient(ditto_client)
    messages = [openai.UserMessage(content=contents)]
    try:
        response = openai_client.complete(model=MODEL_NAME, messages=messages)
        return response["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"Error calling GPT via Ditto: {e}")
        raise e

def score_batch(batch):
    valid_items = []
    for row in batch:
        resp = row.get("response", "").strip()
        if "ERROR:" not in resp:
            resp_no_ans = re.sub(r"<answer>.*?</answer>", "", resp, flags=re.DOTALL | re.IGNORECASE).strip()
            valid_items.append({
                "video_name": row.get("video_name", ""),
                "true_label": row.get("true_label", ""),
                "response": resp_no_ans
            })
            
    if not valid_items:
        return []
        
    prompt = SCORER_PROMPT_TEMPLATE.format(batch_data=str(valid_items))
    
    for attempt in range(3):
        try:
            resp_text = get_vlm_response_gpt(prompt)
            m = re.search(r'\[.*\]', resp_text, re.DOTALL)
            if m:
                results = ast.literal_eval(m.group(0))
                return results
            else:
                print(f"Failed to parse JSON list from response: {resp_text}")
                time.sleep(5)
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(5)
    return []

def score_file(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)
            
    batches = [rows[i:i + BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE)]
    
    scored_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_batch = {executor.submit(score_batch, b): b for b in batches}
        
        for future in concurrent.futures.as_completed(future_to_batch):
            batch = future_to_batch[future]
            batch_results = future.result()
            
            res_dict = {res['video_name']: res['label_match'] for res in batch_results}
            
            for row in batch:
                vid = row.get("video_name", "")
                row['desc_match'] = res_dict.get(vid, 0)
                scored_rows.append(row)
                
    # Save to a new file
    out_path = path.replace(".csv", "_desc_scored.csv")
    if "desc_match" not in fieldnames:
        fieldnames.append("desc_match")
        
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored_rows)
        
    print(f"Saved scored file to {out_path}")
    
    # Compute summary
    total = len(scored_rows)
    matched = sum(row.get('desc_match', 0) for row in scored_rows)
    acc = (matched / total * 100) if total > 0 else 0
    return acc, matched, total

def main(argv):
    results = {}
    for model, dataset, task, relpath in FILES:
        if relpath.startswith("FRAME_ABLATION:"):
            fname = relpath[len("FRAME_ABLATION:"):]
            path = os.path.join(FRAME_ABLATION_BASE, fname)
        else:
            path = os.path.join(BASE, relpath)
            
        if not os.path.exists(path):
            print(f"Skipping {model} {dataset} {task}: File not found at {path}")
            continue
            
        print(f"Scoring {model} {dataset} {task}...")
        acc, matched, total = score_file(path)
        print(f"Result: {acc:.1f}% ({matched}/{total})")
        
        if model not in results:
            results[model] = {}
        results[model][f"{dataset}_{task}"] = acc
        
    # Print table
    print("\n\n")
    print("Table 1")
    print("Description Match Accuracies for All Models Across Conditions (Excluding Answer Tags)")
    print("-" * 75)
    print(f"{'Model':<20} {'Social Label':>12} {'Social Intent':>14} {'Single Label':>12} {'Single Intent':>14}")
    print("-" * 75)
    
    for model in sorted(results.keys()):
        res = results[model]
        sl = res.get("Social_Label", "N/A")
        si = res.get("Social_Intention", "N/A")
        snl = res.get("Single_Label", "N/A")
        sni = res.get("Single_Intention", "N/A")
        
        def fmt(v):
            return f"{v:.1f}%" if isinstance(v, float) else v
            
        print(f"{model:<20} {fmt(sl):>12} {fmt(si):>14} {fmt(snl):>12} {fmt(sni):>14}")

if __name__ == "__main__":
    app.run(main)
