"""Build the English report using local, measured evidence and the supplied team details."""

import argparse
import json
from pathlib import Path

from layout import AMBER, Report

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
SECTIONS = [
    "Task Description",
    "Data Collection",
    "Policy Training",
    "Experimental Results",
    "Discussion",
    "Work Distribution",
    "Resources",
]


def section(doc, number, title, *, first=True):
    name = SECTIONS[number - 1]
    doc.page(
        f"{number:02d}   /   {name}",
        title,
        bookmark=f"{number}. {name}" if first else None,
    )


def pct(value):
    return "N/A" if value is None else f"{value:.1%}"


def interval(group):
    if not group["trials"]:
        return "N/A"
    return f"{group['wilson_low'] * 100:.1f}–{group['wilson_high'] * 100:.1f}%"


def ratio(group):
    n = group["trials"]
    return f"{group['successes']}/{n}" if n else "N/A"


def change_range(group):
    span = group["bootstrap_change_95"]
    if span["low"] is None:
        return "N/A"
    return f"{span['low'] * 100:+.0f} to {span['high'] * 100:+.0f}"


def result(group):
    return f"{ratio(group)} ({pct(group['rate'])})" if group["trials"] else "N/A"


def task(doc, facts):
    section(doc, 1, "Cup Stacking with ACT")
    doc.lead(
        "Can an imitation policy stack cups when they start beyond the positions it has seen? We compare two ways to spend the same budget of 50 additional demonstrations."
    )
    doc.figure(FIGURES / "task.pdf")
    doc.caption(
        "Figure 1. Front camera from the official state machine, seed 73, first trial. The robot lifts the blue cup over the pink cup and releases it. These frames show the intended behavior. Only learned-policy rollouts count toward the results."
    )
    doc.heading("The 20-second task")
    doc.paragraph(
        "A simulated Franka Panda must pick up the blue cup and place it on the pink one. The public evaluator checks the difference between their root positions after every control step. It stops on the first simultaneous match on all three axes or when time runs out."
    )
    doc.table(
        ["Quantity", "Requirement", "Interpretation"],
        [
            [
                "Horizontal x",
                "|x blue − x pink| ≤ 20 mm",
                "Independent tolerance along x",
            ],
            [
                "Horizontal y",
                "|y blue − y pink| ≤ 20 mm",
                "Independent tolerance along y",
            ],
            ["Vertical z", "80 ≤ z blue − z pink ≤ 100 mm", "Blue must be above pink"],
            ["Time limit", "20 s at 60 Hz", "Up to 1,200 control steps"],
        ],
        [23, 37, 40],
    )
    doc.paragraph(
        "The test does not demand a sustained stack or an open gripper at termination. Brief contact can therefore count as success. We separately check whether an expert demonstration still has the desired geometry at its last recorded frame."
    )
    doc.heading("What the policy observes")
    doc.paragraph(
        "At each policy query, ACT receives two 640 × 480 RGB views and nine joint positions. It predicts seven absolute arm joint targets in radians and a gripper signal. Negative closes the gripper and zero or positive opens it. Exact cup poses, lighting values and task text play no role in ACT inference."
    )
    doc.callout("Held-out result", facts["headline"])


def collection(doc, facts):
    c = facts["collections"]
    audit = facts["acquisition_audit"]
    n = audit["distinct"]
    total = sum(r["outcomes"]["accepted"] for r in c.values())
    section(doc, 2, "What the robot saw during collection")
    lead = f"We retained {total} demonstrations from the course state machine (100%). Keyboard control and independent controllers supplied 0% each."
    if "standard" in c:
        overlap = len(audit["matched_overlap"])
        lead += f" The matched additions shared {overlap} trajectory hashes, leaving {n} distinct trajectories."
    else:
        lead += f" We verified {n} distinct trajectories. Each additional collection used a separate seed."
    doc.lead(lead)
    rows = []
    labels = {
        "e1": "E1 original",
        "random": "E2 random addition",
        "target": "E3 targeted addition",
        "balanced": "E5 balanced",
        "standard": "E7 control addition",
        "delayed": "E8 delayed addition",
    }
    for key, record in c.items():
        a = record["outcomes"]
        rows.append(
            [
                labels[key],
                str(record["seed"]),
                record["attempts"],
                a["accepted"],
                record["attempts"] - a["accepted"] - a.get("quota_complete", 0),
                a.get("quota_complete", 0),
                record["transient_hits"],
            ]
        )
    doc.table(
        ["Source", "Seed", "Tried", "Saved", "Rejected", "Unused", "Brief hits"],
        rows,
        [28, 10, 10, 11, 14, 12, 15],
        numeric=(1, 2, 3, 4, 5, 6),
        row_height=18,
    )
    doc.caption(
        "We ran four attempts per round. Unused slots passed after the quota was full. Brief hits met the pose criterion temporarily, then failed the final check. They are included in rejections."
    )
    doc.figure(FIGURES / "visualizer.pdf", height=263)
    viz = json.loads((FIGURES / "visualizer.json").read_text())
    doc.caption(
        f"Figure 2. Official LeRobot dataset visualizer recording, E1 episode {viz['episode']} (zero based). The two views correspond to the first saved frame, gripper closure, maximum blue height and final placement. The joint panel compares the measured angle with its target. The gap is the sum of both finger positions."
    )
    doc.heading("Independent quality checks")
    timing = ""
    if "matched" in audit:
        delayed = audit["matched"]["delayed"].get("blue_gap", 0)
        timing = f" Our timing change applied to {delayed}/{total} retained demonstrations ({delayed / total:.1%})."
    doc.paragraph(
        "We excluded pilots and diagnostic runs."
        + timing
        + " After five skipped steps, LeRobot v3 saved 595 samples at 60 Hz per episode. The 30 Hz cameras can repeat images."
    )
    doc.paragraph(
        "We checked time alignment, video lengths, finite states and actions, gripper transitions and the final cup offsets. We also read both camera streams and compared all 17 state and action channels in the visualizer export with the original Parquet rows."
    )


def training(doc, facts):
    section(doc, 3, "A shared ACT training protocol")
    doc.lead(
        "One observation predicts the next 100 actions. The baseline executes the entire chunk before computing a new one from the latest camera views and joint positions, about once every 1.67 seconds."
    )
    doc.heading("Architecture")
    doc.paragraph(
        "We trained the LeRobot 0.4.4 Action Chunking Transformer (ACT) [1, 2]. A ResNet-18 initialized with ImageNet weights encodes the front and wrist views. The Transformer combines visual features, the current joint state and a 32-dimensional latent variable to predict a sequence of eight-dimensional commands."
    )
    doc.paragraph(
        "During training, a conditional variational autoencoder infers a latent distribution from the joint state and demonstrated actions. The objective adds a KL penalty to the L1 action error. Padding masks exclude future actions beyond the end of the episode. Inference uses a zero latent vector."
    )
    doc.table(
        ["Setting", "Shared training configuration"],
        [
            ["Control and horizon", "60 Hz, 100 predicted steps, 100 executed steps"],
            ["Transformer", "Width 512, 8 heads, 4 encoder layers, 1 decoder layer"],
            ["Feed-forward block", "Width 3,200, ReLU, dropout 0.1"],
            ["Latent encoder", "4 layers, latent width 32, KL weight 10"],
            ["Optimizer", "AdamW, learning rate 0.00001 including backbone"],
            ["Regularization", "Weight decay 0.0001, gradient norm limit 10"],
            ["Updates", "20,000 steps, batch 16, seed 1000, full precision"],
            ["Checkpointing", "Every 5,000 steps. Evaluate the last step."],
            [
                "Augmentation and smoothing",
                "No image augmentation or temporal ensembling",
            ],
        ],
        [35, 65],
        row_height=20,
    )
    doc.heading("Data and compute budget")
    passes = ", ".join(
        f"{320000 / (episodes * 595):.2f} for {episodes} episodes"
        for episodes in sorted({m["episodes"] for m in facts["models"].values()})
    )
    doc.paragraph(
        f"Each fit draws 320,000 training windows. The equivalent number of passes varies with dataset size ({passes}). We used the same ResNet initialization for every fit. E4 and E6 reuse weights and only change the policy query interval."
    )
    doc.paragraph(
        "The preprocessor uses ImageNet image statistics and training-set mean and standard deviation for states and actions. The postprocessor converts predictions back to physical units. The official loader can rewrite its configuration during inference, so each evaluation uses a separate checkpoint copy."
    )
    doc.heading("Runtime checks")
    doc.paragraph(
        "One RTX PRO 6000 Blackwell Max-Q ran Isaac Sim 5.1 and another ran ACT with PyTorch 2.7.0 and CUDA 12.8. The host cache decoded both immutable camera streams with PyAV. We checked exact pixel, state, action and padding-mask agreement at five indices, then reloaded the trained policy and verified a finite eight-value prediction."
    )
    doc.caption(
        "LeRobot 0.4.4 supports temporal ensembling when n_action_steps is 1. The main runs leave the coefficient unset. Each rollout resets the action queue between rounds."
    )


def is_ready(credits, facts):
    members = credits["members"]
    if members and (
        sum(m["share"] for m in members) != 100
        or not all(m["name"] and m["work"] and 0 < m["share"] <= 100 for m in members)
    ):
        raise ValueError("Check the student contributions and total")
    return bool(
        credits["group_id"]
        and members
        and credits["published_commit"]
        and set(facts["models"]) <= set(credits["datasets"])
        and credits["checkpoint"]
        and credits["verified_public_access"]
    )


def resources(doc, facts, credits):
    section(doc, 6, "Team contributions")
    if credits["members"]:
        doc.paragraph("Group " + str(credits["group_id"] or "TODO"))
        doc.table(
            ["Student", "Responsibilities", "Share"],
            [(m["name"], m["work"], str(m["share"]) + "%") for m in credits["members"]],
            [23, 64, 13],
            numeric=(2,),
        )
    else:
        doc.paragraph(
            "TODO   Add the group ID, student names, responsibilities and confirmed contribution percentages totaling 100%.",
            color=AMBER,
        )
    doc.sections.append(("7. Resources", doc.page_number - 1))
    doc.y -= 5
    doc.line(doc.y)
    doc.y -= 26
    doc.put(46, doc.y, "07   /   Resources", "Sans-Bold", 12.5, "#006B61")
    doc.y -= 12
    doc.heading("Project artifacts")
    finals = final_runs(facts)
    best = max(r["final"]["groups"]["overall"]["successes"] for r in finals.values())
    leaders = [
        f"{key.upper()} ({r['model'].upper()} weights, {r['horizon']} actions)"
        for key, r in finals.items()
        if r["final"]["groups"]["overall"]["successes"] == best
    ]
    doc.paragraph(
        f"The development rule selected {facts['selected'].upper()} before testing. The highest observed final score was {best}/100 for {', '.join(leaders)}."
    )
    for key, model in facts["models"].items():
        record = credits["datasets"].get(key)
        if record:
            doc.link(
                f"{model['label']} · Hugging Face dataset · {record['revision'][:12]}",
                record["url"],
            )
    if set(facts["models"]) - set(credits["datasets"]):
        doc.paragraph(
            "TODO   Add public Hugging Face dataset links and immutable revisions for every training set.",
            color=AMBER,
        )
    if credits["checkpoint"]:
        record = credits["checkpoint"]
        doc.link("Hugging Face checkpoint · " + record["revision"][:12], record["url"])
    else:
        doc.paragraph(
            "TODO   Add the public Hugging Face link and revision for the highest-scoring final checkpoint.",
            color=AMBER,
        )
    if credits["published_commit"] and credits["verified_public_access"]:
        doc.link(
            "Project repository · " + credits["published_commit"][:12],
            credits["repository"] + "/tree/" + credits["published_commit"],
        )
    else:
        doc.paragraph(
            "TODO   Confirm a public project revision. The configured GitHub address returned HTTP 404 without login on 20 December 2026.",
            color=AMBER,
            gap=3,
        )
        doc.caption(credits["repository"])
    doc.heading("Local reproducibility record")
    rows = [
        [m["label"], m["dataset_sha256"][:14], m["weights"][:14], m["git"][:10]]
        for m in facts["models"].values()
    ]
    doc.table(
        ["Training set", "Data manifest", "ACT weights", "Training code"],
        rows,
        [26, 26, 26, 22],
        font_size=9.2,
    )
    doc.caption(
        "Data and weight columns show SHA-256 prefixes for the file manifest and model.safetensors. The last column identifies the training Git commit. Full hashes, commands, paired results and the report build instructions are in the project records."
    )
    doc.heading("References")
    doc.link(
        "[1]  Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware",
        "https://arxiv.org/abs/2304.13705",
    )
    doc.caption(
        "T. Z. Zhao, V. Kumar, S. Levine and C. Finn. Robotics: Science and Systems, 2023.",
        gap=6,
    )
    doc.link("[2]  LeRobot", "https://github.com/huggingface/lerobot")
    doc.caption(
        "Hugging Face. Dataset v3, ACT implementation and preprocessing, version 0.4.4.",
        gap=6,
    )
    doc.link(
        "[3]  Course project code",
        "https://github.com/HCIS-lab/physical-ai26-course-project",
    )
    doc.caption(
        "HCIS Lab. Public Cup Stacking evaluation, demonstration generator and verification tools. Course Project: Robot Learning from Evaluation Feedback, sections 3.5, 5.4–5.8 and 6–7.",
        gap=6,
    )
    doc.link(
        "[4]  LeRobot Dataset Visualizer",
        "https://huggingface.co/spaces/lerobot/visualize_dataset",
    )
    doc.caption(
        "We rendered the local Rerun recording produced by the LeRobot dataset visualizer."
    )


def pose_coverage(doc, facts):
    section(doc, 4, "Where did the demonstrations start?")
    doc.lead(
        "The public evaluator places each cup over a 20 × 20 cm region. The original generator samples a smaller rectangle for each cup, especially for the pink target."
    )
    doc.paragraph(
        "We fixed the Object Poses requirement (VB-POSE) before training. Blue ranges from x = 8.80 to 9.00 m, pink from 9.00 to 9.20 m and both from y = 6.38 to 6.58 m. A 4 × 4 grid resolves 5 cm differences. Requiring two starts per cell tests repeat coverage and is feasible with 32 perfectly balanced episodes. Pairs must start at least 11 cm apart."
    )
    doc.figure(FIGURES / "coverage.pdf", height=320)
    doc.caption(
        "Figure 3. Each number counts first recorded poses in the official verification store. Rows show separate marginal grids. A demonstration contributes once per cup unless its first position falls outside the bounds. Colors use the same thresholds in all panels."
    )
    table = []
    for k in facts["models"]:
        m = facts["models"][k]
        table.append(
            [
                m["label"],
                m["episodes"],
                f"{m['covered']['blue_cup']}/16",
                f"{m['covered']['pink_cup']}/16",
                m["pose_violations"],
                m["pose_warnings"],
                "Met" if m["pose_met"] else "Unmet",
            ]
        )
    doc.table(
        ["Dataset", "Demos", "Blue", "Pink", "Violations", "Warnings", "Spec"],
        table,
        [23, 11, 10, 10, 15, 15, 16],
        numeric=(1, 2, 3, 4, 5),
        row_height=19,
    )
    c = facts["collections"]["e1"]
    doc.paragraph(
        f"The simulator records rollout poses immediately after reset. Training records start at step six. In E1, {c['changed_either_cell']} of 50 accepted episodes changed at least one cell between these times. A warning can reflect a small settling displacement. We kept the original grid and the official counts."
    )


def acquisition(doc, facts):
    section(doc, 4, "From development failures to new data", first=False)
    base = facts["trials"]["e1"]["dev"]
    doc.lead(
        f"On the 32 development trials, E1 succeeded in {ratio(base['groups']['overall'])}. The official comparison placed {base['groups']['out']['trials']} trials outside its two-cup pose coverage."
    )
    doc.heading("What changed after E1")
    doc.paragraph(
        "E1 starts blue at x = 8.90–9.00 m and y = 6.47–6.57 m. Pink spans just 3 cm on each axis (x = 9.09–9.12 m, y = 6.45–6.48 m), making a nearly fixed placement a plausible shortcut."
    )
    doc.paragraph(
        "E2 and E3 retain E1 and add 50 distinct demonstrations each. After merging we checked video hashes, frame order, task labels, statistics and 100-step action windows."
    )
    doc.heading("Random addition · E2")
    doc.paragraph(
        "We sampled both cups uniformly within their public rectangles and rejected pairs closer than 11 cm. Rejection and filtering for successful placement can make the distribution of saved examples uneven."
    )
    doc.heading("Targeted addition · E3")
    doc.paragraph(
        "We first prioritized cells below two examples. Within each group we ranked by ascending count, subtracting 0.25 per E1 failure (up to three) and adding 0.15 per attempt. After eight proposals to a persistent gap, only one slot retained priority to prevent repeated failures occupying all four slots."
    )
    doc.paragraph(
        "A 7 mm interior margin reduced boundary crossings. We updated counts with first recorded poses. E3 changed both the frequency of cells and the distribution within each one."
    )
    doc.heading("Feedback beyond the primary comparison")
    far = facts["acquisition_audit"]["distal"]["target_first60"]
    doc.paragraph(
        f"Among the first 60 E3 attempts, the two far blue cells (x < 8.90 m, y ≥ 6.53 m) yielded {far['accepted']}/{far['attempts']} demonstrations. E5 started afresh with broader lighting and more emphasis on new pairs of cells."
    )
    if "matched" in facts["acquisition_audit"]:
        doc.paragraph(
            "E7 and E8 each kept E5 and added 50 demonstrations. We cycled through batches targeting blue gaps, pink gaps where available, and covered cells. Only E8 delayed closure by 15 steps in blue-gap batches. The E5 development grid and previous proposals fixed both sequences independently of which demonstrations passed."
        )
        doc.paragraph(
            "Counts of attempts determined priority within each batch. We favored cells with more E5 failures and fewer training examples. Both arms used identical light draws and a 100-step policy horizon."
        )
    doc.heading("Demonstration quality")
    rows = []
    for key in facts["models"]:
        m = facts["models"][key]
        rows.append(
            [
                m["label"],
                f"{m['frames']:,}",
                f"{m['gripper_pairs']}/{m['episodes']}",
                f"{m['max_abs_dx_mm']:.1f}",
                f"{m['max_abs_dy_mm']:.1f}",
                f"{m['min_dz_mm']:.1f}–{m['max_dz_mm']:.1f}",
            ]
        )
    doc.table(
        ["Dataset", "Frames", "Close/open", "Max |Δx|", "Max |Δy|", "Δz range"],
        rows,
        [22, 14, 17, 14, 14, 19],
        numeric=(1, 2, 3, 4, 5),
        row_height=17,
    )
    doc.caption(
        "Final offsets are in millimetres. Close/open counts episodes with two gripper command transitions."
    )
    doc.paragraph(
        "The expert checks only 5 cm horizontal tolerances. We also required the public geometry on the last step. This filter can exclude hard starts. Rollout evaluation ends at the first valid placement."
    )


def learn(doc, facts):
    section(doc, 4, "Learning curves and model selection", first=False)
    doc.figure(FIGURES / "loss.pdf", height=162)
    doc.caption(
        "Figure 4. Total ACT loss. Faint curves show 50-step means and markers trace 400-step means."
    )
    rows = []
    for m in facts["models"].values():
        first = m["curve"][0][1]
        last = m["curve"][-1][1]
        rows.append(
            [
                m["label"],
                f"{first:.3f}",
                f"{m['tail_mean']:.3f}",
                f"{last:.3f}",
                f"{m['interval']['seconds'] / 60:.1f} min",
            ]
        )
    doc.table(
        ["Training set", "First 50", "Last 500", "Last 50", "Fit time"],
        rows,
        [30, 15, 18, 17, 20],
        numeric=(1, 2, 3, 4),
        row_height=16,
    )
    doc.paragraph(facts["fit_notes"])
    doc.heading("Development evaluation")
    doc.paragraph(
        "We tested each final checkpoint on 32 matched starts (seed 4107) using eight parallel environments."
    )
    rows = []
    for key, r in facts["trials"].items():
        g = r["dev"]["groups"]
        rows.append(
            [
                r["short"],
                r["horizon"],
                result(g["overall"]),
                interval(g["overall"]),
                ratio(g["in"]),
                ratio(g["out"]),
            ]
        )
    doc.table(
        ["Configuration", "Horizon", "Success", "95% CI", "Inside", "Outside"],
        rows,
        [24, 11, 22, 18, 11, 14],
        numeric=(1, 2, 3, 4, 5),
        font_size=9.0,
        row_height=16,
    )
    doc.caption(
        "Inside requires both cups to start in covered cells. N/A denotes an empty group. Intervals use the Wilson method."
    )
    doc.paragraph(
        "E4 and E6 query E3 and E5 every 25 steps (0.42 s). We ranked by hits, breaking ties by the original horizon and then the earlier experiment."
    )
    doc.callout("Choice before held-out evaluation", facts["selection_notes"])


def final_runs(facts):
    return {k: r for k, r in facts["trials"].items() if "final" in r}


def heldout(doc, facts):
    section(doc, 4, "Performance on 100 unseen starts", first=False)
    doc.lead(facts["heldout_lead"])
    doc.figure(FIGURES / "heldout.pdf", height=194)
    doc.caption(
        "Figure 5. Success and Wilson 95% intervals on the same 100 starts (seed 95173), lights and instructions."
    )
    doc.heading("Success by each dataset’s own coverage")
    rows = []
    for v in final_runs(facts).values():
        g = v["final"]["groups"]
        rows.append(
            [
                v["short"],
                result(g["in"]),
                interval(g["in"]),
                result(g["out"]),
                interval(g["out"]),
            ]
        )
    doc.table(
        ["Configuration", "Inside", "95% CI", "Outside", "95% CI"],
        rows,
        [21, 22, 17, 22, 18],
        numeric=(1, 2, 3, 4),
        font_size=9.1,
        row_height=17,
    )
    doc.paragraph(facts["inside_notes"])
    doc.heading("Changes on the same trials in the primary comparison")
    rows = []
    for pair in (
        "e1-vs-e2",
        "e1-vs-e3",
        "e2-vs-e3",
        "e3-vs-e4",
    ):
        record = facts["pairs"]["final"][pair]
        group = record["groups"]["overall"]
        rows.append(
            [
                pair.replace("-vs-", " to ").upper(),
                group["both_succeeded"],
                group["gained"],
                group["lost"],
                group["both_failed"],
                f"{group['rate_change'] * 100:+.0f}",
                change_range(group),
            ]
        )
    doc.table(
        [
            "Comparison",
            "Both won",
            "Gained",
            "Lost",
            "Both failed",
            "Δ (pp)",
            "95% range",
        ],
        rows,
        [19, 14, 12, 9, 15, 11, 20],
        numeric=(1, 2, 3, 4, 5, 6),
        row_height=18,
        font_size=9.1,
    )
    doc.caption(
        "Gains turn failures into successes. Losses reverse them. Δ and its 2.5th–97.5th percentile bootstrap range use percentage points. We resampled 100 matched starts with replacement and counted all possible totals."
    )
    doc.paragraph(facts["paired_notes"])


def spatial(doc, facts):
    section(doc, 4, "Which starts were difficult?", first=False)
    doc.figure(FIGURES / "regional.pdf", height=296)
    doc.caption(
        "Figure 6. Each trial contributes to one blue cell and one pink cell. Many cells have few trials. The regional tables include Wilson intervals."
    )
    doc.paragraph(facts["spatial_notes"])
    doc.heading("How close was a complete demonstration?")
    doc.paragraph(
        "We matched both cups to the same demonstration. For each candidate, we took the larger horizontal cup displacement. The minimum over candidates defines the distance for that trial."
    )
    bands = ("0–<25 mm", "25–<50 mm", "50–<100 mm", "100+ mm")
    rows = []
    for v in final_runs(facts).values():
        d = v["final"]["proximity"]
        rows.append(
            [
                v["short"],
                *[ratio(d["groups"][b]) for b in bands],
                f"{d['median_distance_mm']:.1f} mm",
            ]
        )
    doc.table(
        ["Configuration", *bands, "Median"],
        rows,
        [21, 14, 17, 19, 13, 16],
        numeric=(1, 2, 3, 4, 5),
        font_size=8.9,
        row_height=18,
    )
    doc.caption(
        "Entries are successes over trials. Each median covers all 100 trials. Distances change with the training data."
    )
    doc.paragraph(facts["proximity_notes"])


def fixed_groups(doc, facts):
    section(doc, 4, "Coverage changes on the same starts", first=False)
    doc.lead(
        "As coverage expands, the trials counted as inside can become harder. We held the E1 groups fixed."
    )
    rows = []
    for key, v in facts["pairs"]["final"].items():
        if key.startswith("e1-vs-"):
            model = key.split("-")[-1].upper()
            groups = v["groups"]
            counts = [
                ratio(groups[name]["candidate"])
                for name in (
                    "baseline_in",
                    "baseline_out",
                    "newly_covered",
                    "outside_both",
                )
            ]
            rows.append(
                [
                    model,
                    *counts,
                    groups["baseline_out"]["gained"],
                    groups["baseline_out"]["lost"],
                ]
            )
    g = facts["trials"]["e1"]["final"]["groups"]
    doc.paragraph(
        f"E1 succeeded in {ratio(g['in'])} inside its coverage and {ratio(g['out'])} outside. Each row uses these same two groups."
    )
    doc.table(
        [
            "Policy",
            "Inside E1",
            "Outside E1",
            "Newly covered",
            "Outside both",
            "Gained",
            "Lost",
        ],
        rows,
        [11, 14, 16, 19, 18, 12, 10],
        numeric=(1, 2, 3, 4, 5, 6),
        row_height=16,
        font_size=9.0,
    )
    doc.caption(
        "Newly covered and outside both split the original outside group. Gains and losses refer to this same group."
    )
    doc.paragraph(facts["fixed_notes"])
    doc.heading("Sensitivity to when a position is measured")
    rows = []
    for k in facts["models"]:
        d = facts["trials"][k]["final"]["proximity"]
        train = d["training"]
        rows.append(
            [
                k.upper(),
                train["changed_episodes"],
                "/".join(map(str, train["reset_covered"])),
                "/".join(map(str, train["recorded_covered"])),
                train["observed_pairs"],
                d["changed_trials"],
            ]
        )
    doc.table(
        ["Dataset", "Moved", "At reset", "Recorded", "Pairs seen", "Reclassified"],
        rows,
        [16, 13, 15, 17, 17, 22],
        numeric=(1, 2, 3, 4, 5),
        row_height=16,
    )
    doc.caption(
        "Moved counts grid crossings. Counts give blue/pink covered cells. Reclassified counts test trials switching groups if training used reset poses."
    )
    doc.heading("Lighting as a separate diagnostic")
    doc.paragraph(
        "V-AUG requires two examples per cell across three intensity bins (2,500–8,000) and three temperature bins (3,000–6,500 K). E1–E3 span 4,500–5,500 and 5,300–5,900 K."
    )
    rows = []
    for key, v in final_runs(facts).items():
        m = facts["models"][v["model"]]
        f = v["final"]
        rows.append(
            [
                v["short"],
                str(9 - m["light_violations"]) + "/9",
                m["light_violations"],
                result(f["light_in"]),
                result(f["light_out"]),
            ]
        )
    doc.table(
        ["Configuration", "Cells", "Violations", "Inside lighting", "Outside lighting"],
        rows,
        [22, 13, 16, 23, 26],
        numeric=(1, 2, 3, 4),
        row_height=16,
        font_size=9,
    )
    doc.paragraph(facts["light_notes"])


def case_study(doc, facts):
    section(doc, 4, "Two policies, one starting scene", first=False)
    shot = json.loads((FIGURES / "matched.json").read_text())
    a, b = shot["cases"].keys()
    first, second = shot["cases"].values()
    doc.paragraph(
        f"These held-out rollouts use seed {first['seed']} and episode {shot['episode']} (zero based). The example is the {shot['reason']} in episode order for the {a} and {b} comparison. It illustrates individual behavior. The tables above include every trial."
    )
    doc.figure(FIGURES / "matched_frames.pdf", height=245)
    doc.caption(
        "Figure 7. ACT wrist camera near the scripted grasp time and the front camera during transfer and at the end. Labels show simulation time. Each video ends before automatic reset, so the last image may precede the measured outcome by up to five control steps."
    )
    doc.figure(FIGURES / "matched_traces.pdf", height=227)
    doc.caption(
        "Figure 8. Measured finger gap, signed blue height relative to pink and the larger absolute horizontal error. Green bands show the two geometric requirements. Points mark each last pre-reset sample. All values come from the simulator trace, including the terminal step."
    )
    doc.paragraph(
        f"At termination, {a} had a maximum horizontal error of {first['last_xy_mm']:.1f} mm and a signed height difference of {first['last_z_mm']:.1f} mm. For {b}, the corresponding values were {second['last_xy_mm']:.1f} mm and {second['last_z_mm']:.1f} mm."
    )
    doc.paragraph(facts["case_notes"])


def demonstration_timing(doc, facts):
    section(doc, 4, "Why some starts yielded no demonstrations", first=False)
    study = facts["expert_timing"]
    results = study["groups"]
    doc.lead(
        "The random collection produced no valid final placement in ten attempts with blue at x below 8.90 m and y at least 6.53 m. We replayed all ten position pairs with the state machine to investigate the gap."
    )
    doc.paragraph(
        "First we started the descent 15 steps earlier, keeping the original closing time. That changed the approach interpolation but left the lift count unchanged. Next we kept the original approach and allowed 15 additional steps to descend with open fingers. Closure, lift and release moved 0.25 s later. We shortened the final retreat to retain the same ten-second duration."
    )
    rows = []
    for group, label in [
        ("initial_0", "First 10 · original"),
        ("initial_15", "First 10 · earlier descent"),
        ("initial_late", "First 10 · later closure"),
        ("fresh_0", "New 20 · original"),
        ("fresh_late", "New 20 · later closure"),
    ]:
        r = results[group]
        rows.append(
            [
                label,
                f"{r['median_xy']:.1f}",
                f"{r['median_z']:+.1f}",
                ratio(r["rise"]),
                ratio(r["any"]),
                ratio(r["terminal"]),
            ]
        )
    doc.table(
        ["Scripted attempts", "XY", "Z", "Lift", "Any hit", "Final hit"],
        rows,
        [35, 10, 12, 12, 15, 16],
        numeric=(1, 2, 3, 4, 5),
        row_height=17,
        font_size=9.1,
    )
    doc.caption(
        "XY is the median horizontal hand-to-blue distance and Z is the median signed vertical offset just before closing, both in mm. Lift counts peak rises of at least 80 mm. Any hit and final hit use all three geometric thresholds. These are scripted diagnostics, excluded from training and ACT scores."
    )
    doc.figure(FIGURES / "timing.pdf", height=229)
    a, b = study["example"]
    reason = (
        "the first gain" if b["terminal"] and not a["terminal"] else "the first trial"
    )
    doc.caption(
        f"Figure 9. Wrist view before the close command and two front views. We show {reason} in the fresh timing comparison, seed {a['seed']}, episode {a['episode']}. The two controllers received the same initial positions."
    )
    doc.paragraph(facts["timing_notes"])


def first_closing(doc, facts):
    section(doc, 4, "Where did the gripper first close?", first=False)
    doc.lead("We measured the hand’s position even when the failure stage was unclear.")
    doc.figure(FIGURES / "closing.pdf", height=215)
    doc.caption(
        "Figure 10. Fraction of trials in which the hand first closed within a given distance of blue. The left panel enlarges the first 25 mm. Dotted lines mark 10 and 25 mm."
    )
    doc.paragraph(
        "After the first 0.5 s, we looked for six consecutive finger gaps of at least 75 mm, then the first gap at or below 60 mm. At that instant we measured the horizontal distance from the simulator’s end-effector frame to the blue cup root. A missing reading stays unobserved. The median uses observed trials."
    )
    doc.heading("How often did the blue cup clear the target?")
    rows = []
    for key, trial in final_runs(facts).items():
        r = trial["final"]["first_closing"]
        groups = r["groups"]
        rows.append(
            [
                key.upper(),
                r["observed"],
                "N/A" if r["median_mm"] is None else f"{r['median_mm']:.1f}",
                *[
                    ratio(groups[g]["clearance"])
                    for g in ("0–10 mm", ">10–25 mm", ">25 mm", "unobserved")
                ],
            ]
        )
    doc.table(
        [
            "Policy",
            "Seen",
            "Median (mm)",
            "≤10 mm",
            ">10–25 mm",
            ">25 mm",
            "Unobserved",
        ],
        rows,
        [11, 10, 17, 14, 17, 14, 17],
        numeric=(1, 2, 3, 4, 5, 6),
        row_height=17,
        font_size=9.1,
    )
    doc.caption(
        "Each fraction counts sustained clearance at any time over trials in that offset band. A later recovery is possible. We chose these bands after inspecting E1 development. They describe hand position and do not determine the official outcome."
    )
    doc.paragraph(facts["closing_notes"])
    doc.callout("What the evaluator observes", facts["hit_notes"])


def extension(doc, facts):
    section(doc, 4, "A separate test of broader coverage", first=False)
    timing = facts["expert_timing"]
    before = timing["groups"]["grid_0"]["terminal"]
    after = timing["groups"]["grid_late"]["terminal"]
    delta = timing["pairs"]["grid"]
    delay = facts["acquisition_audit"]["delay_steps"]
    decision = "delayed closure by 15 steps" if delay else "kept the original timing"
    doc.lead("E5 tests the combined effect of changing pose sampling and lighting.")
    doc.paragraph(
        f"Two batches covered every cell once per cup (seeds 2213 and 2214). Delaying closure changed final placements from {ratio(before)} to {ratio(after)}, with {delta['gained']} gains and {delta['lost']} losses. Our rule required at least as many placements to adopt the delay, so we {decision} for E5."
    )
    doc.paragraph(
        "E5 used E3’s ranking from zero counts without failure weights. Each previous use of a cell pair added eight to its rank sum. We sampled both lighting variables over their full public ranges."
    )
    doc.figure(FIGURES / "extension.pdf", height=228)
    doc.caption(
        "Figure 11. E5 demonstration counts (top) and held-out successes over trials (bottom). Vertical axes show y in metres or color temperature in kelvin. A dash marks an empty test cell."
    )
    pairs = ["e3-vs-e5", "e4-vs-e6", "e3-vs-e4", "e5-vs-e6"]
    if "matched" in facts["acquisition_audit"]:
        arms = facts["acquisition_audit"]["matched"]
        gap = arms["blue_gap"]
        other = arms["other"]
        doc.heading("A second collection based on E5 failures")
        doc.paragraph(
            f"The E7 and E8 additions had {arms['common']} paired starts under identical lighting. On blue-gap starts, later closure changed terminal hits from {ratio(gap['baseline'])} to {ratio(gap['candidate'])} ({gap['gained']} gains, {gap['lost']} losses). Other starts used the original timing in both runs ({ratio(other['baseline'])} and {ratio(other['candidate'])}). Each fit used the first 50 accepted additions."
        )
        pairs.extend(["e5-vs-e7", "e5-vs-e8", "e7-vs-e8"])
    doc.heading("Paired changes in held-out policy performance")
    rows = []
    for key in pairs:
        g = facts["pairs"]["final"][key]["groups"]["overall"]
        share = g["share_gained_among_changes"]
        rows.append(
            [
                key.replace("-vs-", " to ").upper(),
                ratio(g["baseline"]),
                ratio(g["candidate"]),
                g["gained"],
                g["lost"],
                change_range(g),
                pct(share["rate"]),
                interval(share),
            ]
        )
    doc.table(
        [
            "Comparison",
            "Before",
            "After",
            "Gained",
            "Lost",
            "Δ range",
            "Gain share",
            "95% CI",
        ],
        rows,
        [16, 10, 10, 10, 8, 15, 13, 18],
        numeric=(1, 2, 3, 4, 5, 6, 7),
        font_size=8.7,
        row_height=16,
    )
    doc.caption(
        "Δ range uses the paired bootstrap in percentage points. Gain share and its Wilson interval use changed trials only."
    )
    doc.paragraph(facts["extension_notes"])


def discussion(doc, facts):
    section(doc, 5, "What limited the policy?")
    doc.lead(facts["discussion_lead"])
    doc.heading("How far the robot got")
    cols = ("approach", "grasp", "lift", "transport", "alignment", "release", "unknown")
    rows = []
    for key, run in final_runs(facts).items():
        r = run["final"]
        s = r["stages"]
        n = r["groups"]["overall"]["successes"]
        if sum(s.values()) != 100 - n:
            raise ValueError("Unaccounted failures")
        rows.append([key.upper(), n, *[s.get(k, 0) for k in cols]])
    doc.table(
        [
            "Policy",
            "Hit",
            "Approach",
            "Grasp",
            "Lift",
            "Carry",
            "Align",
            "Release",
            "Unknown",
        ],
        rows,
        [12, 8, 15, 10, 8, 10, 10, 13, 14],
        numeric=(1, 2, 3, 4, 5, 6, 7, 8),
        row_height=19,
        font_size=8.8,
    )
    doc.caption(
        "Each trial appears once. Hit uses the official result. Carry denotes a transport failure. All remaining labels describe failure stages inferred from the trajectory. Missing or ambiguous evidence stays unknown."
    )
    doc.paragraph(
        "For diagnosis we measured the settled cup positions between 0.25 and 0.50 s. We required sustained events to last 0.10 s. A full lift required blue to rise 80 mm and clear pink by 80 mm. We then checked whether it approached within 60 mm horizontally, aligned to the official tolerance, and separated from an opening gripper."
    )
    doc.paragraph(
        "When the cup stayed still we considered the hand’s distance to blue and the finger gap. A hand always more than 85 mm away suggests an approach miss. A near hand with a persistently open or nearly empty closing grasp suggests grasp failure. The full rules are archived. No force sensor confirms contact."
    )
    doc.paragraph(facts["failures"])
    doc.heading("Limits of the evidence")
    repeats = facts["development_repeats"]
    n = sum(len(r["episodes"]) for r in repeats.values())
    gains = sum(r["gains"] for r in repeats.values())
    losses = sum(r["losses"] for r in repeats.values())
    doc.paragraph(
        f"After a camera warning in E7 we repeated the first eight development starts for each policy. With the same recorded factors, {gains + losses}/{n} verdicts changed ({gains} gains, {losses} losses). The repeats shared eight starts and did not enter selection or scoring."
    )
    doc.paragraph(facts["limits"])
    doc.paragraph(
        "We trained each primary condition once and reused paired starts under one public evaluation seed. Trial-level intervals do not measure retraining variability. The study cannot isolate the effect of dataset size from a wider reset distribution in E1 versus E2. Selection by development score and filtering failed demonstrations introduce further uncertainty."
    )
    doc.callout("Next experiment", facts["next_experiment"])


def build(facts, credits, path):
    doc = Report(draft=not is_ready(credits, facts))
    for part in (
        task,
        collection,
        training,
        pose_coverage,
        acquisition,
        learn,
        heldout,
        spatial,
        fixed_groups,
        case_study,
        demonstration_timing,
        first_closing,
        extension,
        discussion,
    ):
        part(doc, facts)
    resources(doc, facts, credits)
    doc.save(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--facts", type=Path, default=HERE / "facts.json")
    p.add_argument("--credits", type=Path, default=HERE / "credits.json")
    p.add_argument("--notes", type=Path, default=HERE / "interpretation.json")
    p.add_argument("--out", type=Path, default=HERE.parent / "report.pdf")
    args = p.parse_args()
    measured = json.loads(args.facts.read_text())
    notes = json.loads(args.notes.read_text())
    if measured.keys() & notes.keys():
        raise ValueError("Interpretation cannot override measured results")
    build({**measured, **notes}, json.loads(args.credits.read_text()), args.out)
