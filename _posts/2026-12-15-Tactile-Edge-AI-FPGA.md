---
title: "Tactile Edge AI on FPGA: Simulating It from A to Z on WSL2"
# author:
#   name: Life Zero
#   link: https://github.com/lacie-life
date:  2026-12-15 11:11:14 +0700
categories: [Tutorial]
tags: [FPGA, Reservoir Computing, Tactile Sensing, Verilog, Tutorial]
description: "A 3-axis tactile sensor, a multiplier-free reservoir, an integer readout and bit-exact Verilog: nine reproducible steps, simulated end to end on WSL2 with open-source tools."
img_path: /assets/img/post_assest/tactile-fpga/
image:
  path: /assets/img/post_assest/tactile-fpga/tactile-fpga-s1_signals.png
  alt: Shear force traces and spectra of eight simulated materials
math: true
mermaid: true
render_with_liquid: false
---

# Tactile Edge AI on FPGA: Simulating It from A to Z on WSL2

## Introduction

The problem is a generic one. A **3-axis MEMS tactile sensor** measures the normal force and two shear forces. When a fingertip slides over a surface, the forces vibrate at up to **~200 Hz**, so the signal has to be processed at **~1 kHz**. There are **many channels** (one per sensing element), and the hardware behind each channel has to be **cheap**. The question is whether a small FPGA can turn those force streams into a material label, and what the cheapest circuit that still does it looks like.

**Why reservoir computing fits hardware.** A reservoir is a fixed, randomly wired recurrent network. Nothing inside it is trained: only a linear readout on top learns. On an FPGA that means no weight updates, no backpropagation, and, if the weights are chosen as signs and powers of two, no multipliers at all. A ring-shaped reservoir needs a single wire from each neuron to its neighbour. The trained part, the readout, is a handful of small multiply-accumulates.

**Result in one sentence:** a 64-neuron ring reservoir built only from adders, shifts and comparators, followed by an int8 readout, classifies 8 simulated materials with 0.944 accuracy, and its Verilog matches the Python model bit for bit on all 360 test windows.

```mermaid
flowchart LR
  S["3-axis MEMS sensor<br/>Fz, Fx, Fy @ 1 kHz"] --> Q["Q4.12<br/>16-bit fixed point"]
  Q --> D["raw + difference<br/>channels"]
  D --> R["ring reservoir<br/>add / shift / clip only"]
  R --> F["window sums<br/>Σx, Σ|x|"]
  F --> O["int8 readout<br/>centre + shift, 8x8 MAC"]
  O --> L["argmax<br/>material label"]
```

### Results at a glance

| Step | What it shows | Key number (printed on my machine) |
|---|---|---|
| 1 | Where the information is in a tactile signal | stick-slip at 6–13 Hz, texture up to ~200 Hz |
| 2 | Q4.12 fixed point | 43.3 dB SNR on the weakest vibration |
| 3 | One neuron = one low-pass filter | RTL bit-exact, cocotb `TESTS=3 PASS=3` |
| 4 | Ablation of the reservoir | 0.954 full, 0.587 without the difference channel |
| 5 | Integer readout | 0.944 with 8 × 8-bit MACs |
| 6 | Pulse-density front end + LIF | RTL matches on all 16,384 ticks |
| 7 | Prediction error as a feature | 0.942 with 8 per-material predictors |
| 8 | Parallel vs. time-multiplexed | both bit-exact; TDM uses 16.7× fewer LUTs |
| 9 | Whole chain in RTL | labels and features == golden, 0.944 on 360 windows |

Everything below is reproducible: each section matches one tagged commit of the companion repository [tactile-fpga-example](https://github.com/lacie-life/tactile-fpga-example), and every number in the tables was printed by the scripts in that repository when I ran them for this post.

> **All data in this post is SIMULATED** (`src/tactile_data.py`: 8 materials, press then slide, randomised speed, force, direction, gain and noise). The numbers are useful to understand mechanisms and to compare design options. They are not measurements on a real sensor.
{: .prompt-warning }

## The toolchain

Everything runs on Ubuntu inside WSL2. No board is needed.

| Tool | Role in this post |
|---|---|
| [Icarus Verilog](https://steveicarus.github.io/iverilog) | Event-driven Verilog simulator: unit testbenches for each circuit (steps 3, 6, 8) |
| [Verilator](https://verilator.org) | Compiles Verilog to C++: fast simulation of the full classifier (step 9) |
| [GTKWave](https://gtkwave.sourceforge.net) | Waveform viewer for the `.vcd` dumps (`make wave`) |
| [cocotb](https://www.cocotb.org) | Testbenches written in Python, driving the Verilog simulator (step 3) |
| [Yosys](https://yosyshq.net/yosys) | Open-source synthesis: LUT / flip-flop / DSP estimates for Xilinx 7-series (steps 8, 9) |
| Python (numpy, matplotlib, scikit-learn) | Data generation, analyses, bit-exact golden models, ridge readouts |

```bash
git clone https://github.com/lacie-life/tactile-fpga-example.git
cd tactile-fpga-example
./setup.sh      # once: apt (iverilog, verilator, yosys, gtkwave) + .venv (numpy, matplotlib, scikit-learn, cocotb)
make all        # every step; or make step1 ... make step9
```

The method is the same in every step: write a small integer model in Python, write the Verilog, and require the two to agree **bit for bit**.

## Step 1: What a tactile signal contains

When a fingertip slides at speed $v$ over a surface with a texture period $\lambda$, the force vibrates at

$$f = \frac{v}{\lambda}.$$

Materials differ in three ways: the **friction ratio** $F_x/F_z$ (the DC part of the shear force), the **vibration band**, and the **vibration amplitude**. Some materials (glass, rubber) also show **stick-slip**: the finger sticks, then jerks forward, producing a low-frequency sawtooth.

![Shear force traces and mean spectra of the 8 simulated materials](tactile-fpga-s1_signals.png)
_Top: shear force $F_x$ for four materials (press, then slide from about sample 100). Bottom: mean spectrum of $F_x$ during sliding; the dotted line marks 200 Hz._

| Material | $\lambda$ (mm) | $f = v/\lambda$, $v$ = 20–60 mm/s | $F_x/F_z$ | spectral peak (10–90 %) | vibration RMS |
|---|---|---|---|---|---|
| glass | 0.25 | 80–240 Hz | 0.86 | **6–13 Hz** | 47.1 mN |
| paper | 0.40 | 50–150 Hz | 0.44 | 58–138 Hz | 20.6 mN |
| cotton | 1.00 | 20–60 Hz | 0.53 | 22–54 Hz | 32.5 mN |
| denim | 0.70 | 29–86 Hz | 0.58 | 35–80 Hz | 44.2 mN |
| fine sandpaper | 0.30 | 67–200 Hz | 0.65 | 77–186 Hz | 67.7 mN |
| coarse sandpaper | 1.20 | 17–50 Hz | 0.72 | 19–48 Hz | 109.3 mN |
| rubber | 2.00 | 10–30 Hz | 1.05 | **6–13 Hz** | 84.5 mN |
| wood | 1.50 | 13–40 Hz | 0.48 | 16–38 Hz | 36.1 mN |

**Analysis.**
- The sliding speed varies by a factor of 3, so the vibration bands **overlap**: cotton, denim and wood all sit around 20–80 Hz. Frequency alone is not enough; it has to be combined with friction and amplitude.
- For glass and rubber the spectral peak is at 6–13 Hz, not at $v/\lambda$: **stick-slip dominates the texture**. The hardware must be sensitive both at very low frequencies and near 200 Hz.
- The closest pair is paper vs. wood (friction 0.44 vs. 0.48). They can only be told apart by their vibration band. Step 4 shows which circuit actually captures that.

```bash
git checkout step-01
make step1      # -> figs/s1_signals.png
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-01>

**Read alongside:**
- J. A. Fishel, G. E. Loeb, "Bayesian Exploration for Intelligent Identification of Textures", *Frontiers in Neurorobotics* 6:4, 2012. [doi:10.3389/fnbot.2012.00004](https://doi.org/10.3389/fnbot.2012.00004). Fine textures only become distinguishable when the finger slides and the surface makes it vibrate; the paper describes textures by traction, roughness and fineness. This is the basis for the "press, then slide" model and for $f = v/\lambda$.
- R. Araki et al., "Miniaturization and High-Density Arrangement of Microcantilevers in Proximity and Tactile Sensor for Dexterous Gripping Control", *Micromachines* 9(6):301, 2018. [doi:10.3390/mi9060301](https://doi.org/10.3390/mi9060301). How microcantilevers embedded in an elastomer separate normal and shear force: where $F_z, F_x, F_y$ come from.
- R. Araki et al., "Electromotive Manipulator Control by Detection of Proximity, Contact, and Slipping Using MEMS Multiaxial Tactile Sensor", *Electrical Engineering in Japan* 204(2):44–49, 2018. [doi:10.1002/eej.23098](https://doi.org/10.1002/eej.23098). Slip detection from the same kind of signal; related to the stick-slip seen on glass and rubber.
- K. Takahashi et al., "Surface Texture Characterization Using Optical and Tactile Combined Sensor", *Sensors and Materials* 30(5):1091–1101, 2018. [doi:10.18494/SAM.2018.1786](https://doi.org/10.18494/SAM.2018.1786). Surface-texture features measured with a sensor of the same family.

## Step 2: Choosing the number format, Q4.12

An FPGA works with integers. Forces (in newtons) are multiplied by 0.5 and stored as **16-bit signed numbers with 12 fractional bits (Q4.12)**, so 1.0 is represented by 4096. The question is how many fractional bits are needed: enough to resolve the weakest vibration (paper, 20.7 mN RMS) while leaving headroom for sums inside the reservoir.

| Fractional bits | Range | 1 LSB (mN of force) | Clipped | SNR of the weakest vibration (paper) |
|---|---|---|---|---|
| 6 | ±512 | 31.25 | 0 % | 7.2 dB |
| 8 | ±128 | 7.81 | 0 % | 19.2 dB |
| 10 | ±32 | 1.95 | 0 % | 31.3 dB |
| **12** | **±8** | **0.49** | **0 %** | **43.3 dB** |
| 14 | ±2 | 0.12 | 0 % | 55.4 dB |

**Analysis.**
- After scaling by 0.5 the largest force is 0.95 (raw maximum 1.91 N), so every format holds the range. The real issue is **resolution**: each extra bit gives about 6 dB of SNR, exactly the textbook quantisation rule.
- 12 fractional bits give 43 dB on the weakest vibration and still leave about **8× of headroom** (±8 against a maximum of 0.95) for the additions inside the reservoir, where up to 6 inputs are summed.
- **Arithmetic right shift rounds down (floor).** `x >> 2` has a mean error of −0.375 LSB, always towards −∞. A concrete consequence: the leak update $x \mathrel{+}= (1.0 - x) \gg 2$ **stalls at 4093** (3 LSB short) when approaching +1.0, but reaches −4096 exactly on the negative side. The asymmetry is small, but it accumulates in window-mean features. The cocotb test in step 3 checks this exact behaviour.

```bash
git checkout step-02
make step2
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-02>

**Read alongside:**
- B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018, pp. 2704–2713. [doi:10.1109/CVPR.2018.00286](https://doi.org/10.1109/CVPR.2018.00286). Integer-only inference: how to choose scales and why accumulators must be wider than the operands.
- H. Yokoyama et al., "Active Touch Sensing by Multi-axial Force Measurement Using High-Resolution Tactile Sensor with Microcantilevers", *IEEJ Trans. Sensors and Micromachines* 134(3):58–63, 2014 (open access on J-STAGE). The 3-axis force is computed from three cantilever signals by a matrix product, so the input range must be computed after that product. This preprocessing sits just before the input of this tutorial.

## Step 3: One neuron is one filter

The reservoir neuron used throughout this post has no multiplier. Its neighbour's state is fed back with gain 0.75 (a subtraction and a shift), inputs are added with weights $\pm\tfrac{1}{2}$, the non-linearity is a hard-tanh (two comparators), and the state leaks with a power-of-two rate $a = 2^{-L}$:

$$
\begin{aligned}
p &= x_{\text{nb}} - (x_{\text{nb}} \gg 2) + \textstyle\sum_c \pm (u_c \gg 1) + b \\
f &= \operatorname{clip}(p, -1, +1) \\
x &\leftarrow x + \big((f - x) \gg L\big)
\end{aligned}
$$

Ignoring the non-linearity, the leak is a **first-order low-pass filter** with its pole at $1-a$:

$$
H(e^{j\omega}) = \frac{a}{1 - (1-a)\,e^{-j\omega}}, \qquad \tau = \frac{-1}{\ln(1-a)} \text{ samples.}
$$

![Gain of the leak filters and the difference channel](tactile-fpga-s3_neuron_filters.png)
_Lines: theory. Dots: the integer model driven by sine waves. Dashed: the difference channel $u[t]-u[t-1]$ before the $\ll 6$. Grey: the 10–200 Hz texture band._

| $L$ | $a = 2^{-L}$ | $\tau$ | −3 dB cut-off | gain at 200 Hz (theory / integer model) |
|---|---|---|---|---|
| 1 | 0.5 | 1.44 ms | 115 Hz | 0.515 / 0.514 |
| 2 | 0.25 | 3.48 ms | 46 Hz | 0.238 / 0.238 |
| 3 | 0.125 | 7.49 ms | 21 Hz | 0.113 / 0.114 |
| 4 | 0.0625 | 15.49 ms | 10 Hz | 0.055 / 0.054 |

The **difference channel** $d = (u[t] - u[t-1]) \ll 6$ does the opposite: it is a **high-pass** with gain 8.0 at 20 Hz, 39.6 at 100 Hz and 75.2 at 200 Hz.

> Every leak rate is a low-pass filter, cutting off between 10 and 115 Hz. A reservoir fed only raw force cannot see the 200 Hz texture vibration, so a cheap high-pass (difference) channel is required.
{: .prompt-tip }

**Analysis.**
- The integer model matches theory to three digits: shifts replace multiplications without distorting the response.
- **The key conclusion of this step:** all four leak rates are low-pass filters with cut-offs between 10 and 115 Hz. At 200 Hz the vibration is **attenuated 2–18×** before it even reaches the reservoir. Feeding only the raw force would mostly erase fine textures (paper, fine sandpaper). The difference channel restores exactly that band, and step 4 measures what is lost without it.
- Giving different neurons different leak rates means the reservoir contains **a bank of filters at 4 time scales** at no extra hardware cost.

**RTL check.** `rtl/leaky_neuron.v` (self-feedback 0.75, hard-tanh, leak $2^{-2}$) runs in Icarus and is compared sample by sample with the Python model on a tactile signal with both saturations forced:

```text
PASS: 512 samples, RTL == golden bit-exact
```

A second testbench in Python with **cocotb** drives the same RTL with 1000 random inputs, a saturation corner case, and a step input. The saturation test documents the floor-rounding effect from step 2 (the positive side stalls at 4093, the negative side reaches −4096):

```text
** test_leaky_neuron.test_random_inputs   PASS **
** test_leaky_neuron.test_saturation      PASS **
** test_leaky_neuron.test_step_response   PASS **
** TESTS=3 PASS=3 FAIL=0 SKIP=0 **
```

```bash
git checkout step-03
make step3      # -> figs/s3_neuron_filters.png + Icarus bit-exact check
make cocotb     # Python testbench, 3 tests
make wave       # then: gtkwave build/neuron.vcd
```

> Notes from running this on Ubuntu 22.04: Icarus 11 does not print the final `$finish` line that Icarus 12 prints, so the script searches for the `PASS`/`FAIL` line instead of taking a fixed line. If ROS is installed, its `PYTHONPATH` makes pytest (used inside cocotb) load ROS plugins and crash, so `tb/cocotb/Makefile` sets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
{: .prompt-info }

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-03>

**Read alongside:**
- H. Jaeger, M. Lukoševičius, D. Popovici, U. Siewert, "Optimization and applications of echo state networks with leaky-integrator neurons", *Neural Networks* 20(3):335–352, 2007. [doi:10.1016/j.neunet.2007.04.016](https://doi.org/10.1016/j.neunet.2007.04.016). Leaky-integrator neurons, where the leak rate sets the time scale of the reservoir; the section on basic mathematical properties is the theory behind this step.
- M. Lukoševičius, "A Practical Guide to Applying Echo State Networks", in *Neural Networks: Tricks of the Trade*, LNCS 7700, pp. 659–686, Springer, 2012. [doi:10.1007/978-3-642-35289-8_36](https://doi.org/10.1007/978-3-642-35289-8_36). The section on choosing the leak rate.

## Step 4: The reservoir, and which parts of it actually matter

$N$ neurons are wired as a **ring**: neuron $i$ only listens to neuron $i-1$. Each neuron receives a random subset of the 6 inputs (3 raw forces + 3 difference channels) with random signs, a random leak $L \in \{1,2,3,4\}$ and a random bias in $\{0, \pm\tfrac{1}{4}\}$. After a window of 512 samples, two features are taken per neuron: $\sum x$ (the mean, carrying friction and softness) and $\sum \lvert x \rvert$ (the energy, carrying vibration). A linear ridge classifier is trained on these $2N$ features. That is the only trained part.

The ring is a deliberate choice: Rodan and Tiňo showed that a deterministic simple-cycle reservoir performs on par with a random ESN, and in hardware each neuron needs **one wire to its neighbour** instead of an $N \times N$ matrix.

The table is an ablation study: every row changes one thing, keeps the same data split and readout, and is averaged over 3 reservoir seeds.

| Configuration (3 seeds, mean ± std) | Test accuracy |
|---|---|
| Baseline: 12 statistics of the raw signal, no reservoir | 0.653 |
| **Full reservoir, $N=64$** (raw + difference, leak 1..4, bias) | **0.954 ± 0.015** |
| *Inputs:* no difference channel (raw force only) | **0.587 ± 0.042** |
| *Inputs:* difference channel only | 0.962 ± 0.003 |
| *Dynamics:* same leak $L=2$ for every neuron | 0.948 ± 0.005 |
| *Dynamics:* same slow leak $L=4$ | 0.852 ± 0.013 |
| *Dynamics:* no bias | 0.948 ± 0.009 |
| *Dynamics:* ring feedback $\rho$ = 0.5 / 0.875 | 0.935 ± 0.018 / 0.940 ± 0.005 |
| *Features:* only $\sum x$ | 0.819 ± 0.014 |
| *Features:* only $\sum \lvert x \rvert$ | 0.943 ± 0.011 |
| *Size:* $N$ = 8 / 16 / 32 / 128 | 0.771 / 0.842 / 0.930 / 0.944 |

> Without the difference channel the reservoir scores 0.587, below the 0.653 of a reservoir-free baseline. With the difference channel only, it scores 0.962.
{: .prompt-tip }

**Analysis.**
1. **The difference channel is the decisive component.** Without it accuracy drops from 0.95 to 0.59, *below the no-reservoir baseline*. This is exactly what step 3 predicted: every neuron is a low-pass filter, so without the difference channel the texture vibration never enters the reservoir.
2. **The difference channel alone is enough (0.962)** on this data. A plausible reason: the difference still contains the transients at contact and at the start of sliding, from which stiffness and friction can be inferred. This is a conclusion on simulated data. On real data, where static forces differ more, the raw channel may matter more, so it is worth re-checking with recorded signals.
3. **Energy $\sum \lvert x \rvert$ matters more than the mean $\sum x$** (0.943 vs. 0.819), because the discriminative information sits mostly in the vibration.
4. **Multiple leak rates help a little** (0.954 vs. 0.948), but a **leak that is too slow hurts** (0.852): $L=4$ cuts off at 10 Hz and blurs even the stick-slip.
5. **Size saturates around $N \approx 32$**: 128 neurons are not better. This is the number to carry into step 8 when counting resources.
6. $\rho$ and bias have small effects, consistent with the observation in Lukoševičius' guide that a reservoir is fairly robust once its time scales and input scaling are right.

```bash
git checkout step-04
make step4      # 15 configurations x 3 seeds, ~1 min
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-04>

**Read alongside:**
- H. Jaeger, "The 'echo state' approach to analysing and training recurrent neural networks", GMD Report 148, 2001 (open access). Defines the ESN and the echo state property: with $\rho < 1$ the state gradually forgets old inputs; only the readout is trained.
- A. Rodan, P. Tiňo, "Minimum Complexity Echo State Network", *IEEE Trans. Neural Networks* 22(1):131–144, 2011. [doi:10.1109/TNN.2010.2089641](https://doi.org/10.1109/TNN.2010.2089641). The simple cycle reservoir; the reason for the ring topology.
- M. Lukoševičius, "A Practical Guide to Applying Echo State Networks", 2012. [doi:10.1007/978-3-642-35289-8_36](https://doi.org/10.1007/978-3-642-35289-8_36). A checklist for spectral radius, input scaling and leak rate.
- G. Tanaka et al., "Recent advances in physical reservoir computing: A review", *Neural Networks* 115:100–123, 2019. [doi:10.1016/j.neunet.2019.03.005](https://doi.org/10.1016/j.neunet.2019.03.005). Why reservoirs suit hardware (no weight updates), including electronic and FPGA implementations.
- K. E. Friedl, A. R. Voelker, A. Peer, C. Eliasmith, "Human-Inspired Neurorobotic System for Classifying Surface Textures by Touch", *IEEE Robotics and Automation Letters* 1(1):516–523, 2016. [doi:10.1109/LRA.2016.2517213](https://doi.org/10.1109/LRA.2016.2517213). A recurrent spiking network with band-pass filtering on the same kind of task; a good cross-check of "the information is in the vibration".

## Step 5: A readout in integers

The features are window sums, so they are large: their means range from 25,620 to 1,503,925 and their spreads differ 7× between neurons (41,008 to 290,914). On the FPGA the readout should be integer-only, ideally **8 × 8-bit multiply-accumulates**.

| Method | Accuracy | Hardware |
|---|---|---|
| A. Float ridge (reference) | 0.944 | — |
| B. int8 weights with one global scale, raw features | 0.931 | **24 × 8-bit** MACs |
| C. Per-feature bit shift, **no centring** | **0.511** | 8 × 8-bit MACs |
| D. **Subtract the mean, then shift**, keep 4 fractional bits, int8 weights | **0.944** | **8 × 8-bit** MACs |

Method D in integers, per feature $j$ and class $k$:

$$
z_j = \operatorname{clip}\!\big((F_j - \mu_j) \gg s_j,\ -128,\ 127\big), \qquad
\text{score}_k = B_k + \sum_j W_{kj}\, z_j, \qquad
\text{class} = \arg\max_k \text{score}_k .
$$

Sweep of method D (fractional bits kept in $z$ × weight width):

| Fractional bits kept | 4-bit weights | 6-bit weights | 8-bit weights |
|---|---|---|---|
| 0 | 0.542 | 0.492 | 0.550 |
| 2 | 0.794 | 0.897 | 0.900 |
| **4** | 0.828 | 0.939 | **0.944** |
| 6 ($z$ clipped 6.3 %) | 0.803 | 0.858 | 0.897 |

> Subtract a per-feature constant, then shift: the readout becomes int8 × int8 with no loss (0.944). Without the subtraction, it collapses to 0.511.
{: .prompt-tip }

**Analysis.**
- C fails because the features have large means and small spreads. The rounding error multiplied by a large mean **swamps** the small differences that carry the information. Subtracting the mean ($\mu_j$ is a constant in ROM) brings the features near zero, after which 8 bits are enough.
- The number of fractional bits has a sweet spot: too few and resolution is lost; too many and $z$ overflows int8 and gets clipped (6.3 % with 6 bits).
- **6-bit weights already reach 0.939**, so the readout can shrink further if needed.
- This is the affine quantisation of Jacob et al.: the zero-point corresponds to $\mu$, and the scale is a power of two, so the multiplication becomes a shift.

```bash
git checkout step-05
make step5
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-05>

**Read alongside:**
- B. Jacob et al., CVPR 2018. [doi:10.1109/CVPR.2018.00286](https://doi.org/10.1109/CVPR.2018.00286). The section on affine quantisation and zero-points.
- M. Lukoševičius, 2012. [doi:10.1007/978-3-642-35289-8_36](https://doi.org/10.1007/978-3-642-35289-8_36). The section on ridge regression for the readout.

## Step 6: Pulse-density modulation and a spiking neuron

With many sensing elements, a Wheatstone bridge, an amplifier and a multi-bit ADC per channel is the expensive part. One way around it is to turn each force into a **1-bit pulse stream** whose density is proportional to the force, and process the pulses directly with spiking neurons on the FPGA. The digital version of this idea is a **first-order sigma-delta modulator**: every tick it adds the signal level to a 12-bit accumulator, and the carry out is the pulse. A **leaky integrate-and-fire (LIF)** neuron then receives the pulse stream.

Error of the pulse density over each 1 ms sample:

| OSR (pulses per 1 kHz sample) | Pulse rate | RMS error | Max error | Effective bits |
|---|---|---|---|---|
| 8 | 8 kHz | 0.0463 | 0.1248 | 3.0 |
| 16 | 16 kHz | 0.0239 | 0.0623 | 4.0 |
| 32 | 32 kHz | 0.0123 | 0.0310 | 5.0 |
| **64** | **64 kHz** | **0.0063** | **0.0154** | **6.0** |
| 128 | 128 kHz | 0.0032 | 0.0076 | 7.0 |
| 256 | 256 kHz | 0.0016 | 0.0037 | 8.1 |

![LIF transfer curves for three thresholds](tactile-fpga-s6_lif_transfer.png)
_Output spike rate of the LIF neuron (input weight 512, leak $v \gg 4$) versus a constant input level at OSR 64._

| Threshold TH | Silent below level | Rate at level 1.0 |
|---|---|---|
| 1024 | 0.10 | 21.3 spikes/ms |
| 2048 | 0.25 | 12.8 spikes/ms |
| 4096 | 0.50 | 5.8 spikes/ms |

> PDM saves area and wires per channel, not bandwidth: each doubling of the pulse rate buys only one bit.
{: .prompt-tip }

**Analysis.**
- With a first-order sigma-delta, **each doubling of the OSR adds only 1 bit** within a 1 ms window. At OSR 64 there are about 6 bits, far from a 12-bit ADC. In exchange, the encoder is **one 12-bit adder** and **one wire** per channel.
- The bit rate goes up: 64 kbit/s on one wire versus 12 kbit/s on a 12-bit ADC bus. PDM **saves area and wires, not bandwidth**. That trade-off should be stated plainly.
- The reservoir integrates over time anyway, so the effective resolution of the whole system is better than "6 bits per ms": sigma-delta pushes quantisation noise to high frequencies, where the leak filters remove part of it. A second-order modulator would improve faster with OSR.
- The LIF neuron gives a **threshold** (silent below it) and **rate coding** (above it, the rate grows with the level). The threshold is a design parameter: low TH is sensitive to light touch, high TH rejects noise better.

**RTL check.** `rtl/pdm_lif.v` (encoder + LIF), 256 samples × OSR 64 = 16,384 ticks, compared tick by tick with the Python model:

```text
ticks checked: spike 16384, fire 16384 | input spikes 5399, output spikes 943
PASS: RTL == golden for every tick
```

```bash
git checkout step-06
make step6      # -> figs/s6_lif_transfer.png + tick-by-tick RTL check
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-06>

**Read alongside:**
- W. Maass, T. Natschläger, H. Markram, "Real-Time Computing Without Stable States: A New Framework for Neural Computation Based on Perturbations", *Neural Computation* 14(11):2531–2560, 2002. [doi:10.1162/089976602760407955](https://doi.org/10.1162/089976602760407955). The Liquid State Machine, a reservoir made of spiking neurons: the bridge between step 4 and this step.
- K. E. Friedl et al., 2016. [doi:10.1109/LRA.2016.2517213](https://doi.org/10.1109/LRA.2016.2517213). Encoding vibration into spikes in the style of mechanoreceptors.
- M. L. Alomar et al., "FPGA-Based Stochastic Echo State Networks for Time-Series Forecasting", *Computational Intelligence and Neuroscience*, 2016. [doi:10.1155/2016/3917892](https://doi.org/10.1155/2016/3917892). Stochastic (bitstream) computing to remove multipliers from an ESN, close in spirit to PDM.
- R. Schreier, G. C. Temes, *Understanding Delta-Sigma Data Converters*, Wiley–IEEE Press, 2005 (book). The chapter on first-order modulators: OSR versus resolution.

## Step 7: Prediction error as the signal (simplified predictive coding)

In predictive coding, a system **predicts** the next input, and the **mismatch between prediction and reality** is what carries the information. This step is a simplified software experiment on top of the step-4 reservoir: a linear readout of $[x[t], u[t]]$ predicts $u[t+1]$, and the prediction error is used in two ways.
- **P1 (generative):** train 8 predictors, one per material. A test window is assigned to the material whose predictor makes the smallest error ("which model explains this signal best?").
- **P2 (discriminative):** train one predictor for all materials, and use statistics of its error (per channel: mean, mean $\lvert e \rvert$, std) as features.

| One-step prediction RMS error | |
|---|---|
| Hold the last sample (no model) | 0.0135 |
| Linear from $u[t]$ (no reservoir) | 0.0134 |
| Reservoir + $u[t]$ | 0.0127 |

| Classification | Accuracy |
|---|---|
| Reservoir features (step-4 reference) | 0.944 |
| **P1:** 8 predictors, pick the one with the smallest error | **0.942** |
| P2: only the 9 error statistics | 0.592 |
| P2: reservoir features + error statistics | **0.956** |

> The reference run of this tutorial printed 0.594 for the P2-only row; on my machine, with numpy 2.5 and scikit-learn 1.10, it prints 0.592. All other numbers are identical.
{: .prompt-info }

> Classifying by "which of 8 predictors fits best" (0.942) matches the direct classifier (0.944), and a new material only needs one more predictor.
{: .prompt-tip }

**Analysis.**
- One-step prediction is only about 6 % better than "hold the last sample", because white sensor noise cannot be predicted. **Most of the prediction error is noise**, so the error statistics alone are weak (0.592).
- P1 reaches 0.942, on par with the direct classifier, just by asking "which predictor fits best". This is generative classification, in the spirit of predictive coding. Its practical advantage: **adding a new material only means adding one predictor**, without retraining everything.
- Combining error statistics with reservoir features helps slightly (0.944 → 0.956). A firm conclusion would need several seeds, as in step 4.
- **Limitation:** a full predictive-coding reservoir feeds the prediction error *back into* the reservoir (closed loop). Here the error is only computed at the readout (open loop). In hardware, P1 costs 8 linear readouts running in parallel on one reservoir: the same MACs as step 5, so it fits on an FPGA.

```bash
git checkout step-07
make step7
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-07>

**Read alongside:**
- R. P. N. Rao, D. H. Ballard, "Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects", *Nature Neuroscience* 2(1):79–87, 1999. The original idea: higher levels predict, lower levels send back the error.
- Y. Yonemura, Y. Katori, "Network model of predictive coding based on reservoir computing for multi-modal processing of visual and auditory signals", *Nonlinear Theory and Its Applications, IEICE* 12(2):143–156, 2021 (open access on J-STAGE). A reservoir as a generative model that reconstructs sensory signals.
- Y. Yonemura, Y. Katori, "Dynamical predictive coding with reservoir computing performs noise-robust multi-sensory speech recognition", *Frontiers in Computational Neuroscience* 18:1464603, 2024. [doi:10.3389/fncom.2024.1464603](https://doi.org/10.3389/fncom.2024.1464603). The full closed-loop version with recognition; read it to see where this step is simplified.

## Step 8: Hardware architecture, parallel or time-multiplexed

The same reservoir ($N=32$, 3 inputs, 256-sample windows) can be built in two ways:
- **Parallel** (`rtl/reservoir_par.v`): $N$ neuron circuits, all updated in **one clock** per sample.
- **Time-multiplexed, TDM** (`rtl/reservoir_tdm.v`): **one neuron circuit** reused $N$ times, with the states in a small memory; **$N+1$ clocks** per sample.

Both are checked bit-exact against the same Python model on 6 windows, then synthesised with Yosys:

```text
[par] cycles for one 256-sample window: 256  (1.0 cycles/sample)
[par] features == golden: True
[tdm] cycles for one 256-sample window: 8480  (33.1 cycles/sample)
[tdm] features == golden: True
```

| Resources (Yosys 0.9, `synth_xilinx`, before place & route) | Parallel | TDM |
|---|---|---|
| LUT (logic) | 12,773 | **766** |
| LUTRAM (RAM32X1D) | 0 | 128 |
| Flip-flops | 2,058 | **78** |
| Carry cells (MUXCY + XORCY) | 9,200 | 440 |
| Clocks / sample | 1 | 33 |

> Ubuntu 22.04 ships Yosys 0.9, which maps adders to per-bit `MUXCY`/`XORCY` cells instead of `CARRY4` and produces more LUTs than recent Yosys versions. The reference run of this tutorial (newer Yosys) reported 8,466 vs. 520 LUTs and 2,058 vs. 93 flip-flops. The absolute counts depend on the tool version; the conclusion (≈16× fewer LUTs, >20× fewer flip-flops) does not.
{: .prompt-info }

> One time-multiplexed neuron circuit at 100 MHz can serve about 3,000 channels at 1 kHz. The limit becomes state memory, not logic.
{: .prompt-tip }

**Analysis.**
- TDM saves about **16.7× in LUTs** and **26× in flip-flops**. The price is 33 clocks per sample. At 100 MHz, one 1 kHz sample period is 100,000 clocks, so the parallel circuit **sits idle more than 99.99 % of the time**. Under a 1 kHz constraint, parallel is a waste.
- **The many-channel problem is solved here.** One TDM neuron circuit at 100 MHz:

| $N$ | Clocks / sample | 1 kHz channels served (by time) | State memory per channel | Channels per 36 Kb BRAM |
|---|---|---|---|---|
| 32 | 33 | 3,030 | 2,048 bit | 18 |
| 64 | 65 | 1,538 | 4,096 bit | 9 |

  The real limit becomes **state memory**, not logic. Step 4 showed $N=32$ is almost as accurate as $N=64$, so $N=32$ **doubles the channels per BRAM** at almost no accuracy cost.
- **The ring trick in TDM:** neuron $i$ needs the *old* value of neuron $i-1$, which has just been overwritten in the same sweep. A register `prev_old` keeps it: before the sweep it holds the old $x_{N-1}$, and after each neuron it takes the old $x_i$. This is the easiest detail to get wrong, and the bit-exact check catches it immediately.
- Between the two extremes there is a continuum: **update $k$ neurons per clock** ($k$ = 2, 4, ...) to trade speed for area.

```bash
git checkout step-08
make step8      # simulate both architectures + Yosys (1-2 min)
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-08>

**Read alongside:**
- K. Honda, H. Tamukoh, "A Hardware-Oriented Echo State Network and its FPGA Implementation", *J. Robotics, Networking and Artificial Life* 7(1):58–62, 2020. [doi:10.2991/jrnal.k.200512.012](https://doi.org/10.2991/jrnal.k.200512.012). An ESN on FPGA with fixed-point arithmetic and quantised weights.
- K. Yoshioka, Y. Tanaka, H. Tamukoh, "LUTNet-RC: Look-Up Tables Networks for Reservoir Computing on an FPGA" (open access, Kyutech repository). Reservoir neurons written directly as LUTs, with a time-multiplexed output layer.
- P. Antonik, A. Smerieri, F. Duport, M. Haelterman, S. Massar, "FPGA implementation of reservoir computing with online learning", Benelearn 2015. A reservoir on FPGA whose readout is trained online.
- A. Rodan, P. Tiňo, 2011. [doi:10.1109/TNN.2010.2089641](https://doi.org/10.1109/TNN.2010.2089641). Why the ring topology makes TDM simple: each neuron needs only one neighbour.

## Step 9: The whole chain in RTL

`rtl/rc_classifier.v` puts everything together: raw + difference inputs → a 64-neuron ring reservoir updated in parallel → window sums → a centred int8 readout (8 parallel MACs, 128 cycles) → argmax → label. Reservoir constants are generated by the Python model into `rtl/rc_params.vh`, and readout weights into `$readmemh` ROM files, so the RTL runs exactly the reservoir and readout that Python trained.

| Result | |
|---|---|
| Python model (integer readout) | 0.944 |
| RTL features == Python | bit-exact, 360 / 360 windows |
| RTL labels == Python | bit-exact, 360 / 360 windows |
| RTL accuracy on 360 test windows | **0.944** |
| Latency from the last sample to the label | ~136 clock cycles (~1.4 µs at 100 MHz) |
| Resources (Yosys 0.9 estimate, before place & route) | 29,905 LUT, 4,484 FF, 0 DSP48 |

```text
RTL features == golden: True
RTL labels   == golden: True
RTL accuracy on 360 test windows: 0.944
confusion (rows = true):
             glass  35   0   0   0   0   0   0   0
             paper   0  46   0   0   0   0   0   1
            cotton   0   0  41   1   0   0   0   0
             denim   0   0   7  43   0   0   0   1
    fine_sandpaper   0   0   0   0  47   0   0   0
  coarse_sandpaper   0   0   0   0   6  39   0   0
            rubber   1   0   0   0   0   0  39   0
              wood   0   3   0   0   0   0   0  50
```

> The default `make step9` uses Verilator when version 5 or newer is installed. Ubuntu 22.04 ships Verilator 4.038, which has no `--binary` option, so the script falls back to Icarus and simulates the first 40 test windows (bit-exact, 0.975 on those 40). The full 360-window run above took 1,438 s on Icarus. Yosys 0.9 did not map the 8 readout multipliers to DSP48 blocks and built them from LUTs instead; the reference run with a newer Yosys reported ~16.9k LUT, ~4.6k FF and 8 DSP48.
{: .prompt-info }

**Analysis.**
- Most errors are **denim → cotton** (7 windows) and **coarse → fine sandpaper** (6 windows): exactly the pairs whose vibration bands overlap in step 1.
- This core uses the **parallel** reservoir. Step 8 says the TDM version removes most of the logic, and step 4 says $N=32$ is enough, so the core can shrink a lot more.
- The readout is only 8 MACs of 8 × 8 bits; step 5 says 6-bit weights would still hold the accuracy.
- What simulation cannot tell: the maximum clock after place & route, real power, and end-to-end latency including the sensor read-out. The same RTL, testbenches and golden model can go straight into a vendor flow and onto a board to measure those.

```bash
git checkout step-09
make step9                  # Verilator >= 5: 360 windows; Icarus: 40 windows (~2.5 min)
make step9 S9="--n 360"     # Icarus, all 360 windows (~24 min on my machine)
make step9-synth            # + Yosys on the whole core
```

Code for this step: <https://github.com/lacie-life/tactile-fpga-example/tree/step-09>

**Read alongside:**
- P. Antonik et al., "FPGA implementation of reservoir computing with online learning", Benelearn 2015. The natural next step: train the readout on the FPGA itself, so it can adapt when conditions change.
- K. Honda, H. Tamukoh, 2020. [doi:10.2991/jrnal.k.200512.012](https://doi.org/10.2991/jrnal.k.200512.012). A complete ESN on FPGA to compare against this core.

## Conclusions

1. **Signal:** the discriminative information is in the 10–200 Hz vibration and the 6–13 Hz stick-slip, not only in friction. (step 1)
2. **Number format:** Q4.12 gives 43 dB SNR on the weakest vibration with about 8× headroom. (step 2)
3. **Neuron:** a shift-based leak is a 10–115 Hz low-pass that matches theory; a **difference channel is mandatory** to keep high-frequency vibration. (steps 3–4)
4. **Reservoir:** $N = 32$ is enough; the energy feature $\sum \lvert x \rvert$ carries most of the information. (step 4)
5. **Readout:** subtract a constant, shift, then 8 × 8-bit MACs, with no loss of accuracy. (step 5)
6. **PDM:** saves circuitry and wires per channel, but each doubling of the pulse rate adds only one bit. (step 6)
7. **Predictive coding:** "which predictor fits best" matches direct classification and extends to new materials. (step 7)
8. **Architecture:** time multiplexing uses ~16× fewer LUTs, and one neuron circuit can serve thousands of 1 kHz channels; the limit is state memory. (step 8)
9. **Whole chain** runs in RTL, bit-exact with Python, 0.944 accuracy on **simulated** data. (step 9)

The obvious next step is to replace `make_dataset()` with recorded sensor data and re-run every step: the scripts, RTL and testbenches stay the same, only the numbers change.

## References

Sensor and tactile sensing
- R. Araki et al., "Miniaturization and High-Density Arrangement of Microcantilevers in Proximity and Tactile Sensor for Dexterous Gripping Control", *Micromachines* 9(6):301, 2018. [doi:10.3390/mi9060301](https://doi.org/10.3390/mi9060301)
- R. Araki et al., "Electromotive Manipulator Control by Detection of Proximity, Contact, and Slipping Using MEMS Multiaxial Tactile Sensor", *Electrical Engineering in Japan* 204(2):44–49, 2018. [doi:10.1002/eej.23098](https://doi.org/10.1002/eej.23098)
- H. Yokoyama et al., "Active Touch Sensing by Multi-axial Force Measurement Using High-Resolution Tactile Sensor with Microcantilevers", *IEEJ Trans. Sensors and Micromachines* 134(3):58–63, 2014.
- K. Takahashi et al., "Surface Texture Characterization Using Optical and Tactile Combined Sensor", *Sensors and Materials* 30(5):1091–1101, 2018. [doi:10.18494/SAM.2018.1786](https://doi.org/10.18494/SAM.2018.1786)
- J. A. Fishel, G. E. Loeb, "Bayesian Exploration for Intelligent Identification of Textures", *Frontiers in Neurorobotics* 6:4, 2012. [doi:10.3389/fnbot.2012.00004](https://doi.org/10.3389/fnbot.2012.00004)
- K. E. Friedl, A. R. Voelker, A. Peer, C. Eliasmith, "Human-Inspired Neurorobotic System for Classifying Surface Textures by Touch", *IEEE RA-L* 1(1):516–523, 2016. [doi:10.1109/LRA.2016.2517213](https://doi.org/10.1109/LRA.2016.2517213)

Reservoir computing
- H. Jaeger, "The 'echo state' approach to analysing and training recurrent neural networks", GMD Report 148, 2001.
- H. Jaeger, M. Lukoševičius, D. Popovici, U. Siewert, "Optimization and applications of echo state networks with leaky-integrator neurons", *Neural Networks* 20(3):335–352, 2007. [doi:10.1016/j.neunet.2007.04.016](https://doi.org/10.1016/j.neunet.2007.04.016)
- A. Rodan, P. Tiňo, "Minimum Complexity Echo State Network", *IEEE Trans. Neural Networks* 22(1):131–144, 2011. [doi:10.1109/TNN.2010.2089641](https://doi.org/10.1109/TNN.2010.2089641)
- M. Lukoševičius, "A Practical Guide to Applying Echo State Networks", *Neural Networks: Tricks of the Trade*, LNCS 7700, pp. 659–686, 2012. [doi:10.1007/978-3-642-35289-8_36](https://doi.org/10.1007/978-3-642-35289-8_36)
- G. Tanaka et al., "Recent advances in physical reservoir computing: A review", *Neural Networks* 115:100–123, 2019. [doi:10.1016/j.neunet.2019.03.005](https://doi.org/10.1016/j.neunet.2019.03.005)

Spiking and pulse coding
- W. Maass, T. Natschläger, H. Markram, "Real-Time Computing Without Stable States", *Neural Computation* 14(11):2531–2560, 2002. [doi:10.1162/089976602760407955](https://doi.org/10.1162/089976602760407955)
- R. Schreier, G. C. Temes, *Understanding Delta-Sigma Data Converters*, Wiley–IEEE Press, 2005.

Predictive coding
- R. P. N. Rao, D. H. Ballard, "Predictive coding in the visual cortex", *Nature Neuroscience* 2(1):79–87, 1999.
- Y. Yonemura, Y. Katori, "Network model of predictive coding based on reservoir computing for multi-modal processing of visual and auditory signals", *NOLTA, IEICE* 12(2):143–156, 2021.
- Y. Yonemura, Y. Katori, "Dynamical predictive coding with reservoir computing performs noise-robust multi-sensory speech recognition", *Frontiers in Computational Neuroscience* 18:1464603, 2024. [doi:10.3389/fncom.2024.1464603](https://doi.org/10.3389/fncom.2024.1464603)

Quantisation and hardware
- B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018. [doi:10.1109/CVPR.2018.00286](https://doi.org/10.1109/CVPR.2018.00286)
- K. Honda, H. Tamukoh, "A Hardware-Oriented Echo State Network and its FPGA Implementation", *J. Robotics, Networking and Artificial Life* 7(1):58–62, 2020. [doi:10.2991/jrnal.k.200512.012](https://doi.org/10.2991/jrnal.k.200512.012)
- M. L. Alomar et al., "FPGA-Based Stochastic Echo State Networks for Time-Series Forecasting", *Computational Intelligence and Neuroscience*, 2016. [doi:10.1155/2016/3917892](https://doi.org/10.1155/2016/3917892)
- P. Antonik, A. Smerieri, F. Duport, M. Haelterman, S. Massar, "FPGA implementation of reservoir computing with online learning", Benelearn 2015.
- K. Yoshioka, Y. Tanaka, H. Tamukoh, "LUTNet-RC: Look-Up Tables Networks for Reservoir Computing on an FPGA".

Tools: [Icarus Verilog](https://steveicarus.github.io/iverilog) · [Verilator](https://verilator.org) · [GTKWave](https://gtkwave.sourceforge.net) · [cocotb](https://www.cocotb.org) · [Yosys](https://yosyshq.net/yosys)
