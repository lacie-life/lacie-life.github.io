---
title: "Neural Networks on FPGAs 01 — What Arithmetic Costs, and How Few Bits a Classifier Needs"
date: 2025-12-13 09:00:00 +0700
categories: [Tutorial]
tags: [FPGA, Neural Networks, Quantization, Fixed Point, Verilog]
description: "How operand width and constant recoding affect multiplier cost on the ECP5, and how rounding, scale selection and clipping affect a tactile classifier."
img_path: /assets/img/post_assest/fpga-neural-networks/
image:
  path: /assets/img/post_assest/fpga-neural-networks/01-multiplier-width.webp
  alt: "Logic cells and fmax of a W-by-W multiplier built from lookup tables vs a hard multiplier on ECP5"
math: true
mermaid: true
render_with_liquid: false
---

On the ECP5, multiplying a signed 8-bit input by 127 took 98 logic cells. The same product took 14 cells when we wrote the constant as $2^7-1$ and subtracted the input from a shifted copy. Both circuits had registered inputs and outputs, and both returned a full 16-bit product. The ordinary product used $98/14=7$ times as many cells.

A trained linear classifier gives us a reason to care about this difference. Each input feature multiplies a weight in every output row. If the weights are fixed at synthesis time, the circuit can exploit the digits of each weight. If the weights arrive at run time, the multiplier must handle every possible value. The [arithmetic lab](https://github.com/lacie-life/fpga-neural-networks/tree/main/labs/01-arithmetic) measures both cases and uses a tactile classification task to examine which operand widths preserve accuracy.

- [Background and related work](#background)
- [Definitions](#definitions)
- [Worked example](#example)
- [Research questions](#questions)
- [Method and setup](#method)
- [Results and clipping ablation](#results)
- [Discussion](#discussion)
- [Takeaways and exercises](#takeaways)
- [Run it](#run-it)

## Background and related work {#background}

A dot product gives an FPGA designer several ways to spend the same arithmetic budget. A circuit can evaluate many products in parallel, reuse a smaller set of multipliers over successive cycles, or specialise each multiplier for a known coefficient. The choice depends on how often the coefficients change and how quickly the circuit must accept new inputs. Duarte et al. describe how reuse of arithmetic units trades resources against latency in low-latency FPGA inference. FINN takes advantage of binary weights and activations to express dot products using bit comparisons and population counts. Here we retain signed integer operands and measure the cost of a single product before choosing a schedule for the layer. [Duarte et al.](https://arxiv.org/abs/1804.06913) [Umuroglu et al.](https://arxiv.org/abs/1612.07119)

In programmable logic, a multiplier must form and combine partial products. Each bit of one operand interacts with each bit of the other, giving $W^2$ bit pairs for two $W$-bit operands. Signed arithmetic also requires the correct treatment of sign bits. The number of bit pairs suggests a quadratic dependence on width, although the mapping to lookup tables and carry chains determines the actual cell count. The ECP5 also provides dedicated digital signal processing (DSP) blocks with hard multipliers. A single `MULT18X18D` can accommodate the signed operands throughout the width sweep in this lab. [Lattice ECP5 family](https://www.latticesemi.com/Products/FPGAandCPLD/ECP5)

With a constant operand, a shift can select where a copy of the input contributes to the product. A run of ones in the constant can often be replaced by a subtraction at the ends of the run. For example, $2^k-1$ has $k$ ones in ordinary binary and can be evaluated with one subtraction for $k>1$. Voronenko and Püschel study the more general problem of multiple constant multiplication, where several products of the same input can share intermediate sums. A column of a fixed weight matrix has exactly this structure. Measuring each coefficient in isolation lets us examine the effect of recoding before introducing sharing.

The choice of integer representation also determines what the classifier can distinguish. Jacob et al. describe how to combine quantised operands, wider accumulators and rescaling in integer-only inference. Nagel et al. explain the trade-off between rounding error inside a quantisation range and clipping error outside it. For a linear classifier, a further issue arises when each output row has its own scale. A comparison between scores must account for their units, even when the dot products themselves are exact. [Jacob et al.](https://arxiv.org/abs/1712.05877) [Nagel et al.](https://arxiv.org/abs/2106.08295)

## Definitions {#definitions}

**1. Signed fixed point.** In the convention used here, $\mathrm{Q}m.f$ stores a signed two’s-complement integer $q$ in $1+m+f$ bits. The represented value is $x=q\,2^{-f}$. The range is $-2^m\le x\le 2^m-2^{-f}$ and the spacing between adjacent values is $2^{-f}$.

**2. Uniform quantisation.** For a bit width $b$ and a positive scale $s$, the lab uses a zero point of zero and computes

$$
Q_b(x;s)=\operatorname{clip}\left(R(x/s),-2^{b-1},2^{b-1}-1\right).
$$

The reconstructed value is $sQ_b(x;s)$. The rounding function $R$ either selects the nearest integer, with ties to even, or takes the floor. The code range extends one step farther in the negative direction. With $M_b=2^{b-1}-1$ and a nominal activation range of $\pm A$, the scale is $s_a=A/M_b$. The representable endpoints are therefore $-A-s_a$ and $A$.

**3. Canonical signed digit (CSD) representation.** Write an integer $C$ as $\sum_k d_k2^k$ with $d_k\in\{-1,0,1\}$ and $d_kd_{k+1}=0$. The digit count $\nu(C)=\sum_k\lvert d_k\rvert$ counts the shifted terms in a direct implementation of $Cx$. Combining the terms takes $\nu(C)-1$ additions or subtractions for a nonzero constant, with a possible initial negation depending on the signs and evaluation order.

**4. Logic cells and clock frequency.** We count $L=N_{\mathrm{LUT4}}+2N_{\mathrm{CCU2C}}$, where a four-input lookup table occupies one position and a two-bit carry cell occupies two. This area measure excludes flip-flops and hard multipliers. We report the maximum clock frequency $f_{\max}$ estimated from the routed register-to-register paths in each circuit.

**5. Arithmetic intensity.** For a specified memory interface, $I$ counts operations per byte transferred across that interface. The roofline model bounds the operation rate by $\min(\pi,\beta I)$, where $\pi$ is peak compute rate and $\beta$ is available bandwidth. The operation and the location of the memory boundary must be specified together.

## Worked example {#example}

### Keeping the product at full precision

Suppose a feature is $x=1.40625$ and its weight is $w=-0.71875$. In $\mathrm{Q}2.5$, the stored integers are $1.40625\times32=45$ and $-0.71875\times32=-23$. The product has $5+5=10$ fractional bits, so the integer multiplication gives

$$
45\times(-23)=-1035,\qquad -1035\times2^{-10}=-1.0107421875.
$$

To store the result back in $\mathrm{Q}2.5$, we divide the integer by $2^5=32$. An arithmetic right shift gives $\lfloor-1035/32\rfloor=-33$, which represents $-33/32=-1.03125$. The nearest integer is $-32$, representing $-1$. The respective errors are $-21/1024$ and $11/1024$. The sign matters because a right shift of a negative integer rounds towards negative infinity.

If every term in a dot product has the same scale, we can sum the full products and round once at the end. The classifier below uses this property within each output row. Its scales are set by the data and the chosen bit widths, so the conversion to a common unit can also involve a multiplication.

### Recoding a weight

Consider the integer coefficient $C=119$. Starting at the least significant digit, take $d_k=0$ for an even remainder $r$. For an odd remainder, choose $+1$ when $r\bmod4=1$ and $-1$ when $r\bmod4=3$. In either odd case, $r-d_k$ is divisible by four, which forces the next digit to be zero. Continue with $(r-d_k)/2$.

| Position $k$ | Remainder $r$ | Digit $d_k$ | Next remainder |
| ---: | ---: | ---: | ---: |
| 0 | 119 | −1 | 60 |
| 1 | 60 | 0 | 30 |
| 2 | 30 | 0 | 15 |
| 3 | 15 | −1 | 8 |
| 4 | 8 | 0 | 4 |
| 5 | 4 | 0 | 2 |
| 6 | 2 | 0 | 1 |
| 7 | 1 | +1 | 0 |

Reading the nonzero digits gives $119=128-8-1$. For the input integer $45$, the shifted terms give $5760-360-45=5355$, equal to $45\times119$. Ordinary binary gives $119=64+32+16+4+2+1$. The direct sum of those six terms takes five additions. The CSD expression takes two subtractions, provided the input is widened before shifting.

### Estimating the bandwidth required by a dense layer

Take one signed 8-bit product as the operation and count only weight traffic. The LFE5U-85F has 156 hard multipliers. If each accepts one pair per cycle and all run at the isolated 8-bit multiplier’s routed frequency of 151.8 MHz, the hypothetical peak is

$$
\pi=156\times151.8\times10^6=23.6808\times10^9\ \text{products/s}.
$$

At batch size one, a dense layer that reads each 8-bit weight once across the interface has $I=1$ product per byte of weight traffic. Feeding that peak would require $\pi/I=23.6808$ GB/s for weights alone. A layer that reuses each fetched weight across several inputs increases $I$ in proportion to the reuse. This calculation applies the roofline model of Williams et al. to the multiplier measurements. Zhang et al. used the same principle to analyse loop tiling for FPGA convolution accelerators. The estimate assumes that routing, accumulation and input delivery sustain the multiplier rate.

## Research questions {#questions}

- **RQ1.** How does operand width affect area and routed clock frequency, and at which tested widths does the faster implementation change?
- **RQ2.** How well does the CSD digit count predict logic cost, and how often does explicit recoding save cells relative to a constant product synthesised by Yosys?
- **RQ3.** Which combinations of weight and activation widths keep mean test accuracy within one percentage point of floating point? How does the answer depend on rounding, scale granularity and clipping?
- **RQ4.** How much space separates the observed dot products from the worst-case accumulator bound?

## Method and setup {#method}

### FPGA measurements

For the variable product, `mul_reg` registers two signed $W$-bit operands and the $2W$-bit result. We synthesised each width with Yosys `synth_ecp5`, once with DSP inference enabled and once with `-nodsp`. For the constant product, `cmul_reg` multiplies a signed 8-bit input by each nonzero signed 8-bit coefficient. For the second implementation, the lab generates a CSD expression with a sign-extended 16-bit input register. Both versions register a 16-bit result and disable DSP inference. The sweep covers $128+127=255$ constants and gives each one equal weight in the averages.

The implementation flow places and routes each design out of context on the LFE5U-85F with nextpnr-ecp5, seed 1 and a 200 MHz target. The flow retains timing reports even when a design misses the target. It reads LUT and carry counts from the Yosys statistics for each implementation, and DSP use and achieved $f_{\max}$ from the nextpnr report. The frequency estimate covers the core without board I/O or a global clock buffer. [nextpnr](https://github.com/YosysHQ/nextpnr)

In the series, the integer model specifies the arithmetic. A classifier RTL implementation must match it bit for bit on the entire test set, and cycle counts come from simulation. Lab 01 implements the multiplier circuits and evaluates the classifier in software. Its results contain no classifier RTL comparison, simulated inference cycle count or power measurement.

### Tactile classification

The simulator generates a press followed by sliding contact. Material parameters govern texture, friction and the rise of normal force. Sliding speed, force, direction, gain and noise vary between trials. Each of the five data seeds generates 150 windows for each of eight materials. The random split assigns $0.7\times1200=840$ windows to training and $0.3\times1200=360$ to testing.

Each window contains 512 samples at 1 kHz on one normal and two shear axes. For each axis, we subtract the mean before computing the spectrum and sum the squared magnitudes in 15 logarithmically spaced bands from 2 to 250 Hz. The log energies, window mean and standard deviation give $3(15+2)=51$ features. We standardise each feature using the training split and apply those statistics to the test split.

The floating-point baseline fits a ridge regression with penalty coefficient 1, including the intercept in the penalty. Each target vector assigns $+1$ to the correct class and $-1$ to the others. The highest score determines the prediction. For each seed we quantise the same fitted model throughout the sweep, varying the weight width $b_w$ and activation width $b_a$ independently over $\{2,3,4,5,6,8\}$.

For class $j$, the weight scale $s_{w,j}$ is the maximum absolute weight divided by $M_{b_w}$. The maximum is taken over the whole matrix for per-tensor scaling and over row $j$ for per-class scaling. With nominal activation range $A=4$ in standardised units, we apply the selected rounding rule to both operands. The bias $h_j$ always uses nearest rounding. For feature vector $x$ and weight matrix $W$, the model computes

$$
D_j=\sum_{i=1}^{51}Q_{b_a}(x_i;s_a)Q_{b_w}(W_{ji};s_{w,j}),
\qquad
H_j=\operatorname{round}\left(\frac{h_j}{s_a s_{w,j}}\right).
$$

The integer dot product and bias addition use 64-bit integers. The score for comparison is $s_{w,j}(D_j+H_j)$ because the common positive factor $s_a$ cancels in the argmax. With one weight scale, the model compares the integer sums directly. With per-class scales, it multiplies by floating-point scales before comparison. The reported accuracy therefore includes the effect of quantising the operands and bias with exact integer accumulation, followed by this software rescaling.

We average the fraction of correct test predictions over the five seeds. The clipping ablation varies $A$ with 8-bit weights, nearest rounding and per-class scales. For the accumulator analysis we record the largest absolute $D_j$ over test inputs and classes at equal operand widths, using nearest rounding and per-class scales.

## Results and clipping ablation {#results}

### E1. Variable multipliers

Fabric was faster through 4 bits, and the hard multiplier was faster at every tested width from 6 bits upward. At 4 bits the fabric multiplier reached 158.6 MHz against 146.9 MHz for the hard multiplier. At 6 bits the fabric result fell to 129.4 MHz while the hard multiplier reached 152.5 MHz.

![Logic cell counts and routed clock frequencies for signed multipliers of increasing width](01-multiplier-width.webp){: w="720"}
_The left panel shows fabric area and a least-squares fit in $W^2$. The right panel compares routed clock frequencies with the inputs and output registered._

The fit $L\approx5.6W^2-38$ describes the growth in area across the sweep. At the smallest width it predicts $5.6\times2^2-38=-15.6$ cells, an indication of how poorly the quadratic approximation describes the smallest circuits. The 2-bit product maps directly into four lookup tables.

| $W$ (bits) | Fabric LUT4 | Fabric CCU2C | Fabric cells | Fabric $f_{\max}$ (MHz) | DSP $f_{\max}$ (MHz) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 0 | 4 | 569.5 | 150.9 |
| 3 | 19 | 3 | 25 | 240.3 | 151.2 |
| 4 | 54 | 4 | 62 | 158.6 | 146.9 |
| 6 | 119 | 6 | 131 | 129.4 | 152.5 |
| 8 | 285 | 8 | 301 | 126.0 | 151.8 |
| 10 | 488 | 10 | 508 | 101.2 | 148.1 |
| 12 | 773 | 12 | 797 | 102.0 | 146.9 |
| 14 | 1,038 | 14 | 1,066 | 89.0 | 144.4 |
| 16 | 1,370 | 16 | 1,402 | 85.4 | 145.3 |
| 18 | 1,742 | 18 | 1,778 | 83.3 | 141.8 |

Each DSP implementation used one hard multiplier and zero LUT4 or CCU2C cells. Both implementations used $4W$ flip-flops for the two operands and the result. Reducing the width from 8 to 4 bits saves $301-62=239$ logic cells per fabric multiplier and leaves the DSP count at one. The timing advantage of the smaller fabric multiplier also makes it a candidate for preserving DSP capacity for wider products.

The classifier has $8\times51=408$ weights. Replicating the measured 8-bit variable multiplier for every weight would give $408\times301=122{,}808$ logic cells, exceeding the device’s 83,640 LUT positions before summation. At 4 bits the corresponding estimate is $408\times62=25{,}296$ cells. These products of isolated counts illustrate the effect of width on a fully parallel design. A fixed weight matrix permits a different estimate.

### E2. Constant multipliers

Explicit CSD recoding reduced the mean cost from 61.7 to 33.9 cells across the signed 8-bit constants. The reduction was approximately $(61.7-33.9)/61.7=45\%$. The median routed frequency rose from 197.9 to 248.1 MHz. Each comparison used the same input and output widths and the same constant.

![Logic cells for each signed 8-bit constant grouped by the number of nonzero CSD digits](01-constant-multipliers.webp){: w="720"}
_Each point represents one implementation of a constant. The connected markers give the means within digit-count groups. The dashed line marks the 301-cell variable multiplier._

Even the most expensive ordinary constant product used only 123 cells. Fixing one operand lets synthesis remove partial products that would always be zero. The spread within each group shows why counting digits alone gives an imprecise estimate for an individual weight. For two nonzero digits, the explicit circuits ranged from 8 to 37 cells. The distance between shifts and the signs of the terms affect which bits require arithmetic.

| Nonzero CSD digits | Constants | Mean cells, ordinary product | Mean cells, explicit CSD | CSD cell range |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15 | 9.6 | 11.2 | 0–24 |
| 2 | 72 | 39.1 | 14.1 | 8–37 |
| 3 | 120 | 70.6 | 35.5 | 28–59 |
| 4 | 48 | 89.8 | 66.9 | 59–95 |
| All | 255 | 61.7 | 33.9 | 0–95 |

For ordinary products, the Pearson correlation between cell count and $\nu(C)$ was 0.73, compared with 0.56 for the number of ones in the binary magnitude $\lvert C\rvert$. For explicit CSD the respective correlations were 0.89 and 0.40. The stronger association with $\nu(C)$ is consistent with the number of additions and subtractions in the generated expression.

The paired comparison favoured CSD for 231 constants and gave equal counts for 9. The ordinary product used fewer cells for the remaining $255-231-9=15$. Positive powers of two needed zero logic cells in both versions. For $-128$, the ordinary product needed 18 cells and the explicit negation of a shifted input needed 24. The implementation of a single signed term can therefore matter even when the digit count is minimal.

For the worked example $C=119$, the ordinary product used 98 cells and the CSD circuit used 32. The opening example $C=127$ also used 98 cells as an ordinary product, dropping to 14 with explicit CSD. The two coefficients differ by one shifted term after recoding. Their measured costs illustrate why a network estimate should use the actual coefficient distribution.

### E3. Weight and activation precision

The floating-point readout achieved mean test accuracy of 0.888 with a standard deviation of 0.007 across seeds. At equal operand widths, 6 bits was the smallest tested width that kept all four combinations of scale granularity and rounding within one percentage point of that mean.

![Mean tactile classification accuracy by weight and activation width for nearest rounding and floor](01-quantisation-grid.webp){: w="720"}
_The horizontal axis gives activation bits and the vertical axis gives weight bits. Both panels use per-class scales and average test accuracy over five seeds. The left panel uses nearest rounding and the right panel uses floor._

The grid exposes an asymmetry that the equal-width comparison hides. With nearest rounding and per-class scales, 5-bit weights and 6-bit activations gave 0.892 accuracy. Exchanging the two widths gave 0.863. Both choices use $5+6=11$ operand bits per product. The difference of $0.892-0.863=0.029$ corresponds to about 2.9 percentage points. At the nominal range of $\pm4$, reducing activation width from 6 to 5 bits increases the spacing from $4/31$ to $4/15$.

| Equal bits $b_w=b_a$ | Nearest, per-tensor | Nearest, per-class | Floor, per-tensor | Floor, per-class |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.152 | 0.215 | 0.231 | 0.136 |
| 3 | 0.436 | 0.621 | 0.438 | 0.312 |
| 4 | 0.783 | 0.822 | 0.719 | 0.625 |
| 5 | 0.864 | 0.872 | 0.866 | 0.832 |
| 6 | 0.886 | 0.886 | 0.886 | 0.883 |
| 8 | 0.886 | 0.888 | 0.891 | 0.889 |

At 4 bits, a separate scale for each class improved nearest-rounding accuracy by $0.822-0.783=0.039$. With floor, the same change reduced accuracy by $0.719-0.625=0.094$. Per-class scaling gives rows with small maximum weights finer steps. The benefit depends on the direction of the quantisation errors and how they affect the differences between class scores.

For an unclipped value, the error from floor lies between $-s$ (exclusive) and zero (inclusive). If the fractional parts of the scaled values are uniformly distributed, the expected error is $-s/2$. A common weight scale would then give a common expected weight error across rows. With different row scales, the corresponding contribution to the score depends on the class. This offers a possible explanation for the interaction in the table. The experiment changes the rounding of both weights and activations together, so identifying their individual contributions would require separate sweeps.

The one-point criterion concerns the mean. For example, at 6 bits with nearest rounding and per-class scales, the first seed gave 0.900 in floating point and approximately 0.889 after quantisation. The difference of about 1.1 percentage points exceeds the tolerance for that seed.

### Ablation. How much range do the activations need?

We held the weights at 8 bits and varied the nominal activation range. At 3 bits, narrowing it from $\pm4$ to $\pm1.5$ raised accuracy from 0.678 to 0.827. The quantiser has $M_3=2^2-1=3$ positive steps, so the spacing fell from $4/3$ to $1.5/3=0.5$ standardised units.

| Activation bits | $A=1$ | $A=1.5$ | $A=2$ | $A=3$ | $A=4$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | **0.668** | 0.618 | 0.547 | 0.392 | 0.275 |
| 3 | 0.818 | **0.827** | 0.800 | 0.752 | 0.678 |
| 4 | 0.837 | **0.873** | 0.869 | 0.857 | 0.841 |

At 2 bits, the only positive code is $+1$. With $A=4$, nearest rounding maps every feature strictly between $-2$ and $2$ to zero. With $A=1$, that interval narrows to $(-0.5,0.5)$. More distinctions survive near zero, at the expense of saturating larger values. At 4 bits the best tested range gave 0.873, still $0.888-0.873=0.015$ below the floating-point mean. The table uses the test sets to diagnose sensitivity. Selecting a range for deployment would require a separate calibration split.

### E4. Accumulator width

The largest observed dot product magnitude with 8-bit operands required 17 signed bits under the lab’s criterion. A bound covering all possible operand codes requires 21 bits. To derive it, note that the largest positive product of two signed $b$-bit integers is $(-2^{b-1})^2=2^{2b-2}$. A signed accumulator of width $p$ must therefore satisfy

$$
2^{p-1}-1\ge 51\cdot 2^{2b-2}.
$$

Since $2^5<51<2^6$, the smallest sufficient width here is $p=2b-1+\lceil\log_2 51\rceil=2b+5$. For $b=8$, the extreme sum is $51\times16384=835{,}584$, which fits below $2^{20}-1=1{,}048{,}575$.

| Operand bits | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Worst-case width (bits) | 9 | 11 | 13 | 15 | 17 | 21 |
| Largest observed width (bits) | 3 | 6 | 8 | 10 | 13 | 17 |

The observed width is the maximum over seeds of $1+\lceil\log_2(\max\lvert D_j\rvert+1)\rceil$. It reserves space for both signs of the largest observed magnitude. The gap of 4 to 6 bits reflects how far the tested dot products fell below the bound for arbitrary operands. For a fixed row, a tighter bound follows from $\lvert D_j\rvert\le 2^{b_a-1}\sum_i\lvert Q_{b_w}(W_{ji};s_{w,j})\rvert$. The quantised bias needs its own allowance, and the final sum alone gives limited information about intermediate sums in a particular accumulation order.

## Discussion {#discussion}

A designer choosing a width for this classifier faces two different constraints. The 4-bit fabric multiplier has an attractive area and timing profile, yet the 4-bit classifier with nearest rounding and per-class scales loses about $0.888-0.822=0.066$ in accuracy. The 5-bit weight and 6-bit activation combination meets the mean accuracy criterion. Its hardware cost remains an open question because the multiplier sweep used equal widths and the constant sweep used 8-bit operands.

The distinction matters for fixed weights. A quantiser that places many coefficients at zero or at powers of two could reduce the logic required for multiplication. The uniform sweep over nonzero constants gives no estimate of how frequently this happens in the trained matrix. Voronenko and Püschel’s multiple constant multiplication formulation suggests a further opportunity to share terms across output rows. The effect on timing would depend on the fan-out and routing of the shared signals.

The clipping ablation illustrates the trade-off described by Nagel et al. The available steps cover a smaller interval as the range narrows, and the accuracy at 4 bits falls again when the interval becomes too narrow. The per-class experiment also exposes a cost of scale granularity that matters for integer-only inference of the kind studied by Jacob et al. A hardware implementation needs a specified precision and rounding rule for the class multipliers. Near a tie, changing that rule can change the predicted class.

The classifier is a linear readout fitted to simulated contact windows and quantised after training. A deeper network introduces intermediate activation distributions and additional rounding stages. The five seeds vary the generated data and split, while each implementation uses a single placement and routing seed. The timing crossover therefore applies to these isolated circuits under one implementation setting. Evaluating a complete layer would also require the reduction trees, bias addition, score comparison and delivery of inputs to the multipliers.

## Takeaways and exercises {#takeaways}

- At 8 bits, the variable product used 301 fabric cells or one hard multiplier. Fixing the coefficient brought the mean fabric cost down to 33.9 cells with explicit CSD.
- At the default activation range, 6 bits per operand met the one-point mean accuracy criterion for every tested rounding and scale combination. With nearest rounding and per-class scales, 5-bit weights also met it alongside 6-bit activations.
- The observed accumulator widths cover the tested dot products before bias addition. A fixed weight row permits an analytical bound that also covers unseen inputs.

### Exercises

1. Express $7x$ and $119x$ using the same intermediate value. Compare the operation count with two independent CSD expressions, then check the widths needed at both signed input endpoints.
2. Apply floor to the weights alone and then to the activations alone at 4 bits. Compare the paired accuracy changes across seeds for per-tensor and per-class scales.
3. Compute the signed accumulator bound for each quantised weight row, including its bias. Compare it with the largest partial sum under the order in which the features enter the accumulator.

## Run it {#run-it}

From the companion repository root, run the experiments and regenerate the figures. The implementation sweep uses Yosys and nextpnr-ecp5. The Python scripts use NumPy and Matplotlib.

```bash
python labs/01-arithmetic/run.py
python labs/01-arithmetic/plots.py
```

## References

- J. Duarte et al., [Fast inference of deep neural networks in FPGAs for particle physics](https://arxiv.org/abs/1804.06913), JINST 13 P07027, 2018.
- Y. Umuroglu et al., [FINN: A Framework for Fast, Scalable Binarized Neural Network Inference](https://arxiv.org/abs/1612.07119), FPGA 2017.
- Y. Voronenko and M. Püschel, *Multiplierless Multiple Constant Multiplication*, ACM Transactions on Algorithms, 2007.
- B. Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877), CVPR 2018.
- M. Nagel et al., [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295), 2021.
- S. Williams, A. Waterman and D. Patterson, *Roofline: an insightful visual performance model for multicore architectures*, Communications of the ACM, 2009.
- C. Zhang et al., *Optimizing FPGA-based Accelerator Design for Deep Convolutional Neural Networks*, FPGA 2015.
- [Lattice ECP5 family](https://www.latticesemi.com/Products/FPGAandCPLD/ECP5).
- [nextpnr](https://github.com/YosysHQ/nextpnr).
