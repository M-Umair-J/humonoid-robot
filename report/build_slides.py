"""Build the 12-slide presentation (plus 2 backup slides) as a PowerPoint file.

    .venv\\Scripts\\python.exe -m report.build_slides

Needs analysis/figures/ (analysis.plots) and videos/ (src.evaluate --videos). Slides 4-7 follow Member
A's draft in docs/report/slides_4-7_member_a.md. Speaker notes are in the notes pane. Videos are
embedded and play on click. Writes report/slides.pptx.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGURES, VIDEOS, DATA = ROOT / "analysis" / "figures", ROOT / "videos", ROOT / "analysis" / "data"
POSTERS = ROOT / "report" / "posters"

NAVY, BLUE, ORANGE, AQUA = "0E2A55", "257DE0", "F47230", "00B894"
INK, MUTED, PALE, WHITE, GRAY = "191919", "5A5A5A", "EEF5FD", "FFFFFF", "9C9C9C"
FONT = "Arial"


def rgb(color: str) -> RGBColor:
    return RGBColor.from_string(color)


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        # title-only layout: set the title style once, for every slide
        self.layout = self.prs.slide_layouts[5]
        title = self.layout.placeholders[0]
        title.left, title.top, title.width, title.height = (Inches(v) for v in (0.6, 0.35, 12.1, 0.9))
        for ph in list(self.layout.placeholders)[1:]:
            ph._element.getparent().remove(ph._element)

    def slide(self, title: str, notes: str, dark: bool = False):
        s = self.prs.slides.add_slide(self.layout)
        if dark:
            s.background.fill.solid()
            s.background.fill.fore_color.rgb = rgb(NAVY)
        frame = s.shapes.title.text_frame
        frame.text = title
        frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        frame.margin_left = frame.margin_right = 0
        p = frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        style(p.runs[0], 32, WHITE if dark else NAVY, bold=True)
        s.notes_slide.notes_text_frame.text = notes
        if not dark:
            text(s, 12.2, 7.0, 0.6, 0.3, [str(len(self.prs.slides))], 11, MUTED, align=PP_ALIGN.RIGHT)
        return s


def style(run, size: float, color: str, bold: bool = False) -> None:
    run.font.name, run.font.size, run.font.bold = FONT, Pt(size), bold
    run.font.color.rgb = rgb(color)


def text(s, x, y, w, h, lines: list, size=16, color=INK, gap=6, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullet=False):
    """``lines``: strings; ``**bold**`` parts are bold."""
    frame = s.shapes.add_textbox(*(Inches(v) for v in (x, y, w, h))).text_frame
    fill_frame(frame, lines, size, color, gap, align, anchor, bullet)
    return frame


def fill_frame(frame, lines, size, color, gap=6, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullet=False):
    frame.word_wrap, frame.vertical_anchor = True, anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        if bullet:
            ppr = p._p.get_or_add_pPr()
            ppr.set("marL", "228600"), ppr.set("indent", "-228600")
            ppr.append(ppr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"}))
        for j, part in enumerate(line.split("**")):
            if part:
                run = p.add_run()
                run.text = part
                style(run, size, color, bold=j % 2 == 1)


def card(s, x, y, w, h, big: str, small: str, fill=PALE, big_color=BLUE, small_color=INK, big_size=34):
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *(Inches(v) for v in (x, y, w, h)))
    shape.adjustments[0] = 0.07
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background()
    shape.shadow.inherit = False
    text(s, x + 0.2, y + 0.15, w - 0.4, big_size / 72 * 1.25, [f"**{big}**"], big_size, big_color)
    text(s, x + 0.2, y + 0.22 + big_size / 72 * 1.25, w - 0.4, h - big_size / 72 * 1.25 - 0.35, [small], 16, small_color)


def picture(s, name: str, x, y, w, alt: str):
    pic = s.shapes.add_picture(str(FIGURES / f"{name}.png"), Inches(x), Inches(y), width=Inches(w))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def video(s, name: str, x, y, w, caption: str, color=INK):
    """Embed videos/<name>.mp4 (4:3) with a poster frame from the middle of the clip."""
    POSTERS.mkdir(exist_ok=True)
    poster, path = POSTERS / f"{name}.png", VIDEOS / f"{name}.mp4"
    reader = imageio.get_reader(path)
    frame = reader.get_data(reader.count_frames() // 2)
    reader.close()
    imageio.imwrite(poster, frame)
    s.shapes.add_movie(str(path), Inches(x), Inches(y), Inches(w), Inches(w * 0.75),
                       poster_frame_image=str(poster), mime_type="video/mp4")
    text(s, x, y + w * 0.75 + 0.1, w, 0.6, [caption], 14, color)


def table(s, x, y, widths, rows, size=14, row_h=0.42, bold_rows=(), right_from=99):
    shape = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)),
                               Inches(row_h * len(rows)))
    t = shape.table
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else (PALE if i in bold_rows else WHITE))
            fill_frame(cell.text_frame, [f"**{value}**" if i == 0 or i in bold_rows else value], size,
                       WHITE if i == 0 else INK, 0, PP_ALIGN.RIGHT if j >= right_from else PP_ALIGN.LEFT)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.12)


def bar_chart(s, x, y, w, h, title, categories, values, colors, fmt="#,##0", maximum=None, size=13):
    """Native (editable) horizontal bar chart with one color per bar."""
    data = CategoryChartData()
    data.categories = categories
    data.add_series(title, values)
    chart = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, *(Inches(v) for v in (x, y, w, h)), data).chart
    chart.font.name, chart.font.size, chart.font.color.rgb = FONT, Pt(size), rgb(INK)
    chart.has_legend, chart.has_title = False, True
    chart.chart_title.text_frame.text = title
    style(chart.chart_title.text_frame.paragraphs[0].runs[0], 14, INK, bold=True)
    chart.category_axis.reverse_order = True
    chart.category_axis.format.line.color.rgb = rgb(GRAY)
    chart.category_axis.has_major_gridlines = False
    chart.value_axis.visible = chart.value_axis.has_major_gridlines = False
    chart.value_axis.minimum_scale = 0
    if maximum:
        chart.value_axis.maximum_scale = maximum
    plot = chart.plots[0]
    plot.gap_width, plot.has_data_labels = 60, True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, color in enumerate(colors):
        fill = plot.series[0].points[i].format.fill
        fill.solid()
        fill.fore_color.rgb = rgb(color)


# ------------------------------------------------------------------------------- content
def build() -> Path:
    d = Deck()
    final = pd.read_csv(DATA / "final_eval_summary.csv").set_index("method")
    robust = pd.read_csv(DATA / "robustness_summary.csv").set_index(["method", "perturbation", "value"])
    episodes = int(final["episodes"].sum())
    ours = final.loc["SAC (ours)"]

    # 1 ------------------------------------------------------------------------- title
    s = d.slide("Learning to walk", "Good morning. We trained a simulated humanoid to balance and walk with reinforcement "
                "learning. [Member B presents slides 1-3 and 8-12, Member A slides 4-7.] (~20 s)", dark=True)
    title = s.shapes.title
    title.left, title.top, title.width, title.height = (Inches(v) for v in (0.6, 2.1, 6.2, 1.0))
    style(s.shapes.title.text_frame.paragraphs[0].runs[0], 48, WHITE, bold=True)
    text(s, 0.6, 3.2, 6.0, 1.2, ["Soft Actor-Critic on MuJoCo Humanoid-v4"], 22, "CFE3FB")
    text(s, 0.6, 5.6, 6.2, 1.0, ["[Member A name, ID] · [Member B name, ID]",
                                 "CS-368 Reinforcement Learning, SEECS, NUST"], 16, WHITE)
    video(s, "7_sac_fwd2x_1M", 7.2, 1.3, 5.5, "Our best agent: 16 m in 15 s", WHITE)

    # 2 ------------------------------------------------------------------------- environment
    s = d.slide("The task: keep a 17-joint body upright and moving",
                "The agent sees 376 numbers and outputs 17 torques, 67 times per second. It gets 5 points for every step it "
                "does not fall, a bit for moving forward, and a small penalty for effort. [Play video] With random actions it "
                "falls after 24 steps, a third of a second. (~35 s)")
    video(s, "0_random", 0.6, 1.6, 5.4, "Random actions: falls after 0.3 s")
    card(s, 6.5, 1.6, 3.0, 1.7, "376", "observations: joints, body inertia, forces, contacts")
    card(s, 9.75, 1.6, 3.0, 1.7, "17", "continuous joint torques in [−0.4, 0.4]")
    table(s, 6.5, 3.65, [2.6, 3.65], [
        ["Reward per step", ""], ["Not falling", "+5"], ["Moving forward", "+1.25 × velocity"],
        ["Effort", "−0.1 × Σ torque²"], ["Episode ends", "fall, or 1000 steps (15 s)"]], 15, 0.47)

    # 3 ------------------------------------------------------------------------- why hard
    s = d.slide("Why Humanoid is hard",
                "Four reasons. The last one matters most for our results: standing still already earns about 5000 points, "
                "which can look like a solved task. So we always report speed and distance, not only return. (~35 s)")
    for i, (big, small) in enumerate([
            ("376 → 17", "Largest observation and action spaces of the standard MuJoCo walkers. Hopper has 11 → 3."),
            ("24 steps", "That is how long random actions stay upright. Early data holds almost no good behavior."),
            ("3¹⁷ ≈ 129 M", "actions if each joint had only 3 levels. Methods for discrete actions, like DQN, do not fit.")]):
        card(s, 0.6 + 4.1 * i, 1.6, 3.85, 2.2, big, small, big_size=30)
    card(s, 0.6, 4.15, 12.05, 1.9, "Standing still earns ≈ 5000",
         "The bonus for not falling is 5 × 1000 steps. A high return does not prove that the agent walks, "
         "so we also measure velocity and distance.", NAVY, WHITE, WHITE, 34)

    # 4 ------------------------------------------------------------------------- why SAC (Member A)
    s = d.slide("Why Soft Actor-Critic?",
                "We went through every algorithm family in the brief. Value-based methods are out because the action space is "
                "continuous; discretizing even coarsely explodes combinatorially. REINFORCE and PPO are on-policy, so a batch is "
                "thrown away after updating on it. SAC is off-policy, explores through its entropy bonus, and has two built-in "
                "safeguards: twin critics against overestimation, and automatic temperature tuning. (~65 s)")
    table(s, 0.6, 1.6, [5.2, 6.9], [
        ["Humanoid challenge", "SAC feature"],
        ["17 continuous joint torques", "Gaussian policy outputs torques directly"],
        ["Millions of samples needed", "Off-policy: the replay buffer reuses every transition"],
        ["Falls after 24 steps when acting randomly", "Entropy bonus keeps the policy exploring"],
        ["Value overestimation", "Twin critics (clipped double-Q)"],
        ["Hyperparameter sensitivity", "Temperature α is tuned automatically"]], 17, 0.68)
    text(s, 0.6, 6.1, 12, 0.5, ["DQN needs discrete actions. REINFORCE and PPO discard each batch. DDPG fails on Humanoid "
                                "(Haarnoja et al., 2018)."], 14, MUTED)

    # 5 ------------------------------------------------------------------------- how SAC works (Member A)
    s = d.slide("SAC in one picture",
                "The actor outputs a Gaussian per joint. We sample, squash with tanh, and scale to the torque limits. The critic "
                "target uses the smaller of the two target networks. Note (1 - d): d is 1 only when the robot falls. Hitting the "
                "1000-step time limit is not a real end, so we keep bootstrapping there. The actor maximizes Q plus entropy, and "
                "alpha adapts on its own. (~70 s)")
    picture(s, "pipeline", 1.2, 1.45, 10.9, "Training loop: environment, replay buffer, SAC update, actor")
    for i, (head, body) in enumerate([
            ("Critic", "y = r + γ(1−d)(min Q̄(s′,a′) − α log π(a′|s′))"), ("Actor", "maximize min Q(s,a) − α log π(a|s)"),
            ("Temperature", "push the policy entropy toward −17")]):
        text(s, [0.6, 5.9, 9.3][i], 5.35, [5.1, 3.2, 3.5][i], 1.3, [f"**{head}**", body], 15)

    # 6 ------------------------------------------------------------------------- implementation (Member A)
    s = d.slide("Our implementation: from 7 hours to 25 minutes per run",
                "The algorithm was correct on day one, but too slow. The networks are small, so the GPU finished each operation "
                "instantly and then waited for the CPU to launch the next one. CUDA graphs record the whole update once and replay "
                "it in one go. That speed-up made three seeds, 22 sweep runs and the extra experiments possible. (~75 s)")
    bar_chart(s, 0.6, 1.5, 6.2, 3.0, "Training speed (steps per second)",
              ["Ours, first version", "Stable-Baselines3 SAC", "Ours, CUDA graphs"], [43, 86, 805], [GRAY, AQUA, BLUE],
              maximum=950)
    text(s, 7.3, 1.6, 5.4, 4.8, [
        "**Written from scratch in PyTorch**, unit-tested, verified on Pendulum first",
        "**Problem:** the GPU sat idle. Each small kernel costs 44 µs to launch, and one update needs hundreds",
        "**Fix 1, CUDA graphs:** the whole update becomes one launch, 19× faster",
        "**Fix 2, replay buffer on the GPU:** each observation stored once, 1.5 GB instead of 3 GB, so 3 seeds fit on one 8 GB GPU",
        "**Reproducible:** same seed, identical results"], 17, gap=11, bullet=True)
    card(s, 0.6, 4.8, 2.95, 1.7, "19×", "faster than our first version")
    card(s, 3.85, 4.8, 2.95, 1.7, "½", "of the usual replay memory")

    # 7 ------------------------------------------------------------------------- experiments (Member A)
    s = d.slide("What we trained: 14 million steps on one laptop",
                "The 3 seeds measure reliability, PPO tests on-policy against off-policy, SB3-SAC checks our implementation, and "
                "the sweeps are the sensitivity study. The reward-shaping run came from noticing that a high return did not mean "
                "fast walking, which Member B shows next. (~60 s)")
    table(s, 0.6, 1.6, [6.6, 3.2, 2.3], [
        ["Experiment", "Runs", "Steps each"], ["Our SAC (main result)", "3 seeds", "1M"], ["PPO baseline", "1", "2M"],
        ["Stable-Baselines3 SAC (implementation check)", "1", "1M"],
        ["Sweeps: learning rate, α, batch size, obs. normalization", "7 variants × 3 seeds", "300k"],
        ["Reward shaping (forward reward ×2)", "1", "1M"]], 16, 0.62, bold_rows=(1,), right_from=2)
    text(s, 0.6, 5.7, 12, 0.8, [f"**Evaluation:** {episodes} final episodes on new starting states, deterministic actions, plus "
                                "4500 robustness episodes."], 16)

    # 8 ------------------------------------------------------------------------- convergence
    s = d.slide("SAC learns to balance within 450k steps",
                "Left: return. Our SAC in blue, band over three seeds. It jumps between 200k and 450k steps, when the agent learns "
                "to balance. The SB3 reference in green lies on top of ours, so our implementation is correct. PPO needs 6 to 8 "
                "times more samples to reach 3000. Middle: episodes reach the full length. Right: speed keeps rising slowly, but "
                "stays near half a meter per second. Remember that number. (~45 s)")
    picture(s, "learning_curves", 0.6, 1.5, 12.1, "Return, episode length and velocity during training")
    for i, (big, small) in enumerate([("6–8×", "fewer samples than PPO to reach a return of 3000"),
                                      ("3 of 3", "seeds pass a return of 5000, between 280k and 450k steps"),
                                      ("= SB3", "our SAC matches the reference implementation")]):
        card(s, 0.6 + 4.1 * i, 5.45, 3.85, 1.45, big, small, big_size=26)

    # 9 ------------------------------------------------------------------------- reward maximization
    s = d.slide(f"Our SAC earns {ours['return_mean'] / final.loc['Random policy', 'return_mean']:.0f}× the return of a random policy",
                "Final evaluation: 20 new episodes per trained policy. Our SAC reaches 5058 over three seeds, equal to SB3 and in "
                "line with published results after one million steps. PPO falls in every episode. 50 of our 60 episodes last the full "
                "15 seconds. But remember: 5000 is also what standing still would earn. (~40 s)")
    names = {"Random policy": "Random", "Zero-action policy": "Zero action", "PPO (SB3, 2M steps)": "PPO (2M steps)",
             "SAC (SB3 reference)": "SAC (SB3)", "SAC (ours)": "SAC (ours, 3 seeds)"}
    bar_chart(s, 0.6, 1.5, 6.4, 4.4, "Mean return (standing still ≈ 5,000)", list(names.values()),
              [final.loc[m, "return_mean"] for m in names], [GRAY, GRAY, ORANGE, AQUA, BLUE], maximum=6200)
    text(s, 7.4, 1.6, 5.3, 0.4, ["**Published SAC results on Humanoid**"], 14)
    table(s, 7.4, 2.05, [3.2, 2.05], [["Source (steps)", "Return"], ["Ours (1M)", "5058"], ["SAC paper (1M)", "≈ 5000"],
                                     ["CleanRL (1M)", "4996"], ["Tianshou (1M)", "5489"], ["SB3 Zoo (2M)", "6232"],
                                     ["SAC paper (10M)", "≈ 8000"]], 15, 0.46, bold_rows=(1,), right_from=1)
    text(s, 7.4, 5.45, 5.3, 0.8, ["Versions v2 to v4 and evaluation protocols differ, so this is a rough comparison."], 12, MUTED)
    text(s, 0.6, 6.2, 12, 0.5, ["17% of our SAC episodes end in a fall, against 100% for PPO."], 16)

    # 10 ------------------------------------------------------------------------ walking
    s = d.slide("High return is not walking: the reward decides",
                "[Play both videos.] Left: our default agent. Return 5671, nearly perfect, but it shuffles. Only 11 percent of its "
                "reward comes from moving. Falling costs thousands of points and walking faster earns a few hundred, so caution is "
                "rational. Right: we doubled the forward reward during training. Judged on the ORIGINAL reward it scores higher, "
                "walks more than twice as fast, and did not fall in 20 episodes. Caveat: one training seed. (~60 s)")
    video(s, "5_sac_1M", 0.6, 1.5, 4.6, "**Original reward:** 9 m in this episode")
    video(s, "7_sac_fwd2x_1M", 5.5, 1.5, 4.6, "**Forward reward ×2:** 16 m in this episode")
    fwd = final.loc["SAC (ours, forward reward x2)"]
    for i, (big, small) in enumerate([
            (f"{fwd['x_velocity_mean'] / ours['x_velocity_mean']:.1f}×", "faster (1.08 against 0.49 m/s)"),
            (f"+{fwd['return_mean'] - ours['return_mean']:,.0f}", "return, on the original reward"),
            ("17% → 0%", "episodes with a fall")]):
        card(s, 10.4, 1.5 + 1.65 * i, 2.4, 1.5, big, small, big_size=24)
    text(s, 0.6, 5.9, 9.5, 0.8, ["Only **11%** of the default agent's reward comes from moving. It found a safe local optimum."], 17)

    # 11 ------------------------------------------------------------------------ sensitivity + robustness
    s = d.slide("What matters, and what breaks it",
                "Left: sensitivity, three seeds each at 300k steps. Temperature and learning rate matter most; learning alpha "
                "beats every fixed value. Batch size 512 is within noise. Right: we changed the physics without retraining. Noise "
                "and gravity are fine. Weak motors, strong pushes and a very slippery floor are not. One surprise: PPO collapses "
                "when the body is only 10 percent heavier, partly because its observation normalization turns the changed masses into "
                "extreme inputs. Full plots are on the backup slides. (~60 s)")
    bar_chart(s, 0.5, 1.4, 6.1, 4.6, "Sensitivity: return at 300k steps, 3 seeds",
              ["Default", "Batch 512", "Learning rate 1e-4", "Batch 128", "Obs. normalization", "Fixed α = 0.05",
               "Learning rate 1e-3", "Fixed α = 0.2"], [3177, 2671, 2118, 2027, 1777, 1728, 866, 773],
              [BLUE] + [GRAY] * 5 + [ORANGE] * 2, maximum=3800)
    conditions = [("Action noise 20%", "action_noise", 0.2), ("Observation noise 20%", "obs_noise", 0.2),
                  ("Gravity +20%", "gravity", 1.2), ("Push 100 N", "push", 100.0), ("Body mass +20%", "mass", 1.2),
                  ("Motors at 80%", "motor_strength", 0.8), ("Push 200 N", "push", 200.0),
                  ("Friction ×0.25", "friction", 0.25)]
    kept = [robust.loc[("SAC", k, v), "return_mean"] / ours["return_mean"] for _, k, v in conditions]
    bar_chart(s, 6.9, 1.4, 6.0, 4.6, "Robustness: share of SAC's return that is kept", [c[0] for c in conditions], kept,
              [BLUE if k >= 0.5 else ORANGE for k in kept], "0%", maximum=1.25)
    text(s, 0.6, 6.2, 5.9, 0.8, ["**Most sensitive:** temperature α and learning rate."], 16)
    text(s, 7.0, 6.2, 5.8, 0.8, ["**Robust to noise**, not to lost strength or strong pushes."], 16)

    # 12 ------------------------------------------------------------------------ conclusion
    s = d.slide("What we learned", "Three findings: SAC works and our implementation is sound; alpha and learning rate matter most; "
                "and the reward decides what is learned. Next we would repeat the shaped run on more seeds and randomize the "
                "physics during training. Thank you, we are happy to take questions. (~30 s)", dark=True)
    for i, (big, small) in enumerate([
            ("SAC works", "Return 5058 over 3 seeds, equal to SB3, with 6–8× fewer samples than PPO"),
            ("Tune α and lr", "A learned temperature beats every fixed value we tried"),
            ("Reward is design", "Doubling one weight gave a 2.2× faster agent that falls less")]):
        card(s, 0.6 + 4.1 * i, 1.6, 3.85, 2.0, big, small, "1B3F7A", WHITE, WHITE, 26)
    text(s, 0.6, 4.0, 5.8, 0.4, ["**Challenges**"], 20, WHITE)
    text(s, 0.6, 4.5, 5.7, 2.2, ["Slow GPU launches and 15 GB of RAM", "Large differences between seeds",
                                 "Return hides what the agent really does"], 16, WHITE, bullet=True)
    text(s, 6.9, 4.0, 5.8, 0.4, ["**Next steps**"], 20, WHITE)
    text(s, 6.9, 4.5, 5.8, 2.2, ["More seeds for the shaped reward", "Randomize mass, motors and pushes in training",
                                 "Train longer: published SAC reaches ≈ 8000 at 10M steps"], 16, WHITE, bullet=True)
    text(s, 0.6, 6.6, 12, 0.5, ["Thank you. Questions?"], 20, "CFE3FB")

    # backup ---------------------------------------------------------------------
    s = d.slide("Backup: sensitivity curves", "Only if asked.")
    picture(s, "sensitivity", 0.9, 1.4, 11.5, "Learning curves for each hyperparameter")
    s = d.slide("Backup: all robustness tests", "Only if asked. Mass: PPO drops from 2905 to 270 at 0.9x; hiding the 13 body-mass "
                "observations brings it back to 889, so normalization explains part of the collapse.")
    picture(s, "robustness_return", 0.9, 1.4, 11.5, "Return against perturbation strength, eight tests")

    out = ROOT / "report" / "slides.pptx"
    d.prs.save(out)
    return out


if __name__ == "__main__":
    path = build()
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
