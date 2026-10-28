"""Build the Word report from the notebook's outputs. Run the notebook first."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from har.data import ACTIVITIES, TARGET_HZ, load_export, load_session  # noqa: E402
from har.features import FEATURES, window_features  # noqa: E402

FIG = ROOT / "figures"
OUT = ROOT / "report" / "HMM_Activity_Recognition_Report.docx"
DRIVE = "https://drive.google.com/file/d/{}/view"
VIDEO_IDS = json.loads((ROOT / "report" / "video_ids.json").read_text())

metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
files = pd.read_csv(ROOT / "data" / "clean" / "files.csv")
A = np.array(metrics["transition"])
LL = metrics["log_likelihood"]
dwell = 1 / (1 - np.diag(A))
indoor = metrics["indoor"]

# Every statistic quoted in the text is computed here from the clean files.
rows = []
for f in files.itertuples():
    _, values, labels = load_session(ROOT / "data" / "clean" / f.file)
    x, starts = window_features(values, TARGET_HZ)
    centre = ((starts + 1.0) * TARGET_HZ).astype(int)
    for r, a in zip(x, labels[centre]):
        rows.append(dict(zip(FEATURES, r), activity=a, split=f.split))
W = pd.DataFrame(rows)
mean = W.groupby("activity").mean(numeric_only=True)
walk_peaks = sorted(W.loc[W.activity == "walking", "vert_dom_freq"].unique())
jump_peaks = sorted(W.loc[W.activity == "jumping", "vert_dom_freq"].unique())
jitter = max(np.abs(np.diff(t) - np.median(np.diff(t))).max()
             for t, _, _ in (load_export(ROOT / "data" / "raw" / r) for r in manifest.recording_id))
single = files[files.activity != "mixed"]
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.2))
sec.top_margin = sec.bottom_margin = Cm(2)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(10.5)
normal.paragraph_format.space_after = Pt(5)
normal.paragraph_format.line_spacing = 1.1
for name, size in (("Heading 1", 13), ("Heading 2", 11)):
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.paragraph_format.space_before = Pt(10 if name == "Heading 1" else 6)
    st.paragraph_format.space_after = Pt(3)


def para(text, bold_lead=None, style=None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    return p


def bullet(text, bold_lead=None):
    return para(text, bold_lead, style="List Bullet")


def caption(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic, r.font.size = True, Pt(9)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def shade(cell, hex_fill):
    tc = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tc.append(sh)


def table(header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size = True, Pt(9)
        shade(c, "DCE6F0")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            if isinstance(v, tuple):
                add_link(cells[i].paragraphs[0], *v)
            else:
                cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(9)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
    return t


def add_link(paragraph, text, url):
    part = paragraph.part
    rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                         is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rid)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    for tag, val in (("w:color", "1F5FBF"), ("w:u", "single"), ("w:sz", "18")):
        e = OxmlElement(tag)
        e.set(qn("w:val"), val)
        rpr.append(e)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def figure(path, width_cm, text):
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    caption(text)


def figure_pair(left, right, text):
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, path in zip(t.rows[0].cells, (left, right)):
        cell.paragraphs[0].add_run().add_picture(str(path), width=Cm(7.6))
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cell.paragraphs[0].paragraph_format.keep_with_next = True
    caption(text)


title = doc.add_paragraph()
r = title.add_run("Recognizing Human Activity from Phone Motion with a Hidden Markov Model")
r.bold, r.font.size = True, Pt(16)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
sub = doc.add_paragraph()
r = sub.add_run("Machine Learning Techniques II · Formative 2: Hidden Markov Models · "
                "Code and data: GitHub repository hmm-activity-recognition")
r.font.size, r.font.color.rgb = Pt(9.5), RGBColor(0x55, 0x55, 0x55)

doc.add_heading("1. Background and motivation", level=1)
para("My use case is a phone-only activity log. A phone already carries an accelerometer and a gyroscope "
     "everywhere its owner goes, so it could record what that person is doing without a wearable or a camera. "
     "That record could count active minutes or flag long stretches of standing or sitting still. Activity "
     "recognition suits a Hidden Markov Model. The activity is hidden: the phone only sees noisy motion "
     "readings caused by it. Activities also persist, so what I was doing a second ago is strong evidence "
     "of what I am doing now. A classifier that labels every window independently throws that information "
     "away. An HMM keeps it in the transition matrix, and Viterbi decoding uses it to produce the most likely "
     "sequence of activities rather than a series of unrelated guesses.")

doc.add_heading("2. Data collection and pre-processing", level=1)
doc.add_heading("2.1 Collection", level=2)
para("I recorded everything myself with Sensor Logger 1.68 on an iPhone 13, logging the accelerometer and "
     "gyroscope at a requested 10 ms interval. The timestamps give a measured rate of 100.2 Hz for every "
     "session. I collected alone with one phone, so this is the only sampling rate in the dataset. Each "
     "session is one start/stop recording. I recorded in two blocks. In the morning I recorded indoors with "
     "the phone at chest height. In the afternoon I recorded on an outdoor terrace with the phone held in "
     "front of me at about waist height, as the brief asks; still means the phone lying flat on a table. In "
     "the afternoon block I also kept one recording running while I walked and then stopped and stood, to "
     "capture a real change of activity. Sensor Logger writes user acceleration with gravity removed (m/s²), "
     "raw acceleration including gravity (g) and angular velocity (rad/s), and I use all three.")
counts = []
for act in ACTIVITIES:
    r = [act.capitalize()]
    for sp in ("train", "test", "test_indoor"):
        sub = single[(single.activity == act) & (single.split == sp)]
        r.append(f"{len(sub)} ({sub.seconds.sum():.0f} s)")
    counts.append(r)
mixed = files[files.activity == "mixed"]
counts.append(["Mixed (walk → stand)", f"{len(mixed)} ({mixed.seconds.sum():.0f} s)", "–", "–"])
table(["Activity", "Training sessions", "Test: later block", "Test: indoor, morning"], counts,
      [4.0, 3.6, 3.6, 3.6])
caption(f"Table 1. Clean sessions per activity and split (clean seconds). {len(files)} files in total, "
        "one CSV per session in data/clean/.")
vids = [[act.capitalize(), (f"{act}.mov", DRIVE.format(VIDEO_IDS[act]))] for act in ACTIVITIES]
table(["Activity", "Video of me recording it (face, whole body and phone in view)"], vids, [4.0, 10.8])
caption("Table 2. One video per activity, filmed from about 3–4 m on a second device.")

doc.add_heading("2.2 Cleaning, rate harmonization and windowing", level=2)
para("Every session starts and ends with me handling the phone: pressing start, getting into position, "
     "reaching for stop. I trimmed those parts using the signal (shaded regions in Figure 1). Each session "
     "becomes one clean file of 5–10 s, saved as a CSV with a timestamp column and an activity column; I never "
     "cut a session into several files, and no session appears in more than one split. Two exports needed a "
     "decision. One I had named walking shows me standing in its video and has standing-level motion, so I "
     "labelled it standing. One named standing shows walking-level motion and has no video to check, so I left "
     "it out.", "Cleaning. ")
para("The pipeline does not trust the app's nominal rate. It measures the rate from the median timestamp gap, "
     f"interpolates onto an exact grid at that rate to remove jitter (no gap differed from the 10 ms median by "
     f"more than {jitter * 1000:.2f} ms), then resamples to a common 50 Hz with a polyphase anti-aliasing filter. "
     "Any recording with a gap longer than five samples is rejected rather than filled in. I chose 50 Hz "
     "because it is the rate of the UCI HAR benchmark. Its 25 Hz Nyquist limit is far above human movement, "
     "and recordings from phones that log at 50 Hz can join the dataset without being upsampled.",
     "Sampling rate. ")
para("Windows are 2 s long (100 samples at 50 Hz) with a 1 s hop. The length follows from the sampling rate "
     "and the motion: the FFT resolution of a window is 1 / length, so 2 s gives 0.5 Hz bins, enough to see a "
     "1–3 Hz step or jump rhythm, and each window holds several cycles. A 1 s window would only resolve 1 Hz. "
     "A 4 s window would leave a 5 s session with just two observations, too few for the HMM to use temporal "
     "context. Windows run across each session file at a fixed hop, so consecutive observations are always "
     "exactly 1 s apart. In the mixed session, windows are formed without looking at labels and each takes "
     "the activity at its centre.", "Windowing. ")
figure(FIG / "raw_signals.png", 15.5,
       "Figure 1. Raw acceleration and rotation magnitudes, first 12 s of one session per activity; "
       "shaded = kept after trimming.")

doc.add_heading("2.3 Features and normalization", level=2)
para("Each window gives 12 features: 7 time-domain and 5 from the FFT. For the frequency features I project "
     "user acceleration onto the gravity direction to get a signed vertical signal. The plain magnitude |a| "
     "is rectified and reports twice the real bounce frequency.")
sd = mean["acc_std"]
table(["Feature", "Domain", "Why it separates the activities"], [
    ["Acceleration std, RMS and SMA", "time",
     f"Motion intensity; e.g. acceleration std averages {sd['still']:.3f} m/s² still, {sd['standing']:.2f} "
     f"standing, {sd['walking']:.2f} walking, {sd['jumping']:.1f} jumping"],
    ["Mean |correlation| between axes", "time", "Coordinated whole-body motion versus independent sensor noise"],
    ["Gyroscope mean and std", "time", "Rotation: wrist sway when walking, almost none on a table"],
    ["Tilt from horizontal", "time",
     f"Phone flat on the table (≈{mean.loc['still', 'tilt_deg']:.0f}°) versus held in the hand "
     f"({mean.loc['standing', 'tilt_deg']:.0f}–{mean.loc['walking', 'tilt_deg']:.0f}° on average)"],
    ["Vertical dominant frequency", "FFT",
     f"Jumps at {jump_peaks[0]:g}–{jump_peaks[-1]:g} Hz, steps at {walk_peaks[0]:g}–{walk_peaks[-1]:g} Hz, "
     "no stable peak at rest"],
    ["Vertical spectral energy", "FFT", "Integrated power spectral density of the bounce"],
    ["Locomotion-band ratio (0.5–3.5 Hz)", "FFT", "Periodic movement versus broadband hand tremor"],
    ["Spectral entropy", "FFT", "Low for rhythmic jumping, high for noise"],
    ["Gyroscope spectral energy", "FFT", "Strength of rotational movement"],
], [4.6, 1.5, 8.7])
caption("Table 3. Features computed for each 2 s window.")
para("The seven magnitude and energy features span about four orders of magnitude between still and jumping "
     "and are strongly right-skewed, so I take log10 first. That is a modelling choice to give one Gaussian per "
     "state a more reasonable shape; I did not test it against the raw scale. I then z-score all 12 features "
     "with the mean and standard deviation of the training windows only, and apply the same parameters to the "
     "test windows, so nothing about the test set leaks into training. A diagonal Gaussian already divides each "
     "feature by its own variance, so z-scoring does not change which state wins. I use it for numerical "
     "conditioning, and so the single variance floor means the same thing for every feature.", "Normalization. ")

doc.add_heading("3. HMM setup and implementation", level=1)
table(["Component", "In my model"], [
    ["Hidden states Z", "Standing, walking, jumping, still"],
    ["Observations X", "12-dimensional z-scored feature vector per 2 s window"],
    ["Transitions A", "4×4 matrix of P(next window's activity | current activity), windows exactly 1 s apart"],
    ["Emissions B", "One diagonal Gaussian per activity, N(x; μᵢ, diag σᵢ²)"],
    ["Initial π", "P(first window's activity)"],
], [3.5, 11.3])
caption("Table 4. Model components.")
para("I implemented the HMM from scratch in NumPy (har/hmm.py). I use two algorithms, each for the job the "
     "evaluation needs:")
bullet("learns π, A and B. I start each state from the labelled training windows of its activity, then let "
       "EM refine them. It runs in the log domain to avoid underflow, keeps every session as a separate "
       "sequence so a file boundary is never counted as a transition, and floors variances at 10⁻³. It stops "
       "when the objective changes by less than 10⁻⁶ relative, once both values are finite, and raises an error "
       "if the objective ever decreases.", "Baum–Welch (forward–backward EM) ")
bullet("returns the single most likely activity sequence for an unseen session. Sensitivity, specificity "
       "and accuracy are all computed from that path, so Viterbi is what the metrics evaluate. Forward "
       "likelihoods would score whole sequences, not label each window.", "Viterbi ")
para("Almost every training file holds one activity, so plain Baum–Welch sees only one real switch (walking "
     "to standing in the mixed session) and sets every other change of activity to probability zero. Viterbi "
     "could then never make those changes. I added a Dirichlet prior on each row of A, worth 10 windows of "
     "evidence and expecting each activity to last about 10 s. This turns the M-step into a MAP estimate. EM "
     f"converged after {metrics['em_iterations']} iterations, quickly because the label-based start is already "
     f"close to the optimum; the log-likelihood went from {LL[0]:.1f} to {LL[-1]:.1f}.", "Sticky transitions. ")

doc.add_heading("4. Results and interpretation", level=1)
para("I used two unseen sets, both made of whole sessions never used in training. The first is a later "
     "block on the terrace, recorded after the training block, plus a separate still session. The second "
     "is my morning indoor sessions: a different room and the phone at chest height instead of waist height, "
     "which tests a different environment and placement.", "Unseen data. ")
rows = []
for r in metrics["per_activity"]:
    n = int(((files.split == "test") & (files.activity == r["activity"])).sum())
    rows.append([r["activity"].capitalize(), f"{r['windows']} windows ({n} session{'s' if n != 1 else ''})",
                 f"{r['sensitivity']:.3f}", f"{r['specificity']:.3f}", f"{r['accuracy']:.3f}"])
table(["State (activity)", "Number of samples", "Sensitivity", "Specificity", "Overall accuracy"],
      rows, [3.2, 4.0, 2.4, 2.4, 2.8])
caption(f"Table 5. Results on the later terrace block. Overall accuracy across all {metrics['test_windows']} "
        f"windows: {metrics['overall_accuracy']:.3f}. The last column is one-vs-rest accuracy.")
ind = ", ".join(f"{r['activity']} {r['windows']}" for r in indoor["per_activity"])
para(f"On the indoor morning sessions ({indoor['windows']} windows: {ind}) overall accuracy was "
     f"{indoor['overall_accuracy']:.3f}, with every activity's sensitivity and specificity at "
     f"{min(min(r['sensitivity'], r['specificity']) for r in indoor['per_activity']):.3f} or above.")
figure_pair(FIG / "transition.png", FIG / "confusion.png",
            "Figure 2. Learned transition matrix A (left) and confusion matrix on the later terrace block (right).")
d = np.diag(A)
para(f"Every unseen window in both sets was labelled correctly. The diagonal of A ranges from {d.min():.2f} to "
     f"{d.max():.2f} (standing {d[0]:.2f}, walking {d[1]:.2f}, jumping {d[2]:.2f}, still {d[3]:.2f}), which "
     f"means expected stays of about {dwell[0]:.0f}, {dwell[1]:.0f}, {dwell[2]:.0f} and {dwell[3]:.0f} s. The "
     f"walking → standing entry ({A[1, 0]:.2f}) is the only one backed by an observed switch; the rest of the "
     "off-diagonal mass comes from the prior. Figure 3 shows why the emissions separate so cleanly. Still sits "
     "far from the others on rotation and tilt, jumping on acceleration spread, and walking differs from "
     "standing in rhythm and rotation. The windows overlap, so they are not independent trials. Figure 4 "
     "shows Viterbi holding one activity through each test session; when I join them into one stream it "
     "switches only at the real boundaries.")
figure(FIG / "emissions.png", 11.5, "Figure 3. Emission densities: each activity's Gaussian for four of the 12 features.")
figure(FIG / "decoded_stream.png", 15.5,
       "Figure 4. Viterbi path (black) over the test sessions joined end to end; dots are true labels.")
para("Partly. The model kept working in a different room with the phone at a different height, which is a "
     "real test of generalization. But it is still one person, one phone and one day, and jumping has only "
     "one session in the later block. I would not claim it works for other people or a phone in a pocket "
     "without testing that.", "Does it generalize? ")

doc.add_heading("5. Discussion and conclusion", level=1)
g = mean["gyro_mean"]
bullet(f"Still is the easiest: on the table the gyroscope averages about {g['still']:.3f} rad/s and the tilt "
       f"is {mean.loc['still', 'tilt_deg']:.1f}°, while in my hand there is always tremor and a tilt. Jumping is "
       f"next, with acceleration spread around {sd['jumping']:.1f} m/s² against {sd['walking']:.2f} for walking. "
       f"The closest pair is standing and walking: walking's acceleration spread is about "
       f"{sd['walking'] / sd['standing']:.0f} times standing's, and what separates them is rhythm (a "
       f"{walk_peaks[0]:g}–{walk_peaks[-1]:g} Hz vertical peak) and about {g['walking'] / g['standing']:.0f} "
       "times more rotation. Still and standing are only this easy because the brief defines still as the "
       "phone on a table. I haven't tested a phone resting in a pocket while I stand, but with near-zero "
       "rotation and a small tilt it would probably be read as still.", "Easiest and hardest. ")
bullet("Real behaviour is uneven. People stand or sit still for minutes, walk in shorter bursts and rarely "
       "jump for long, and going straight from jumping to a phone lying on a table is unusual. My one mixed "
       "session shows the natural walking → standing change, but the other switches still come from an even "
       "prior. More continuous sessions that change activity would let A reflect real patterns.",
       "Transition realism. ")
bullet(f"Timing was clean: one phone, no timestamp gap more than {jitter * 1000:.2f} ms away from the 10 ms "
       "median, no missing samples. Sampling rate was therefore not a source of error, and 50 Hz kept "
       "everything below 10 Hz that matters. Noise mattered in a different way. With gravity removed, a phone "
       "at rest reads near zero whether it is in my hand or on the table, so my hand's tremor and the tilt "
       "from the raw accelerometer carry the standing/still distinction. That tremor is a few hundredths of a "
       f"m/s² while jumping reaches about {sd['jumping']:.0f} m/s², which is why I put the magnitude features "
       "on a log scale.", "Sensor noise and sampling rate. ")
bullet("More data comes first: 50 separate sessions and over 90 s per activity, and more jumping test "
       "sessions. Beyond that: more continuous sessions that switch between activities, so A is measured "
       "rather than assumed; other phone placements such as a pocket; other people and phones; and richer "
       "emissions (full covariance or Gaussian mixtures) once there is enough data to estimate them.",
       "Improvements. ")
para("The from-scratch Gaussian HMM, with Baum–Welch, a convergence check and Viterbi decoding, recognizes "
     "my four activities on unseen sessions from 12 features of phone motion, including sessions from a "
     "different room and phone height. In my data, tilt and rotation are what separate still from standing, "
     "and the sticky prior is what lets Viterbi switch activity at all; I have not run ablations to rank the "
     "other features. The weakest part is the amount of data, so more sessions per activity and more "
     "continuous mixed recordings are the next steps.", "Conclusion. ")

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print(OUT)
