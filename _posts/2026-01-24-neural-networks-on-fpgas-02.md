---
title: "Neural Networks on FPGAs 02 — One MLP, Two Architectures: Fully Unrolled vs Folded"
date: 2026-01-24 09:00:00 +0700
categories: [Tutorial]
tags: [FPGA, Neural Networks, MLP, Hardware Architecture, Verilog]
description: "How folding, pipeline spacing and constant recoding change the latency, throughput and logic cost of a 51–16–8 tactile classifier on the ECP5."
img_path: /assets/img/post_assest/fpga-neural-networks/
image:
  path: /assets/img/post_assest/fpga-neural-networks/02-mlp-pareto.webp
  alt: "Throughput vs logic cells of folded and fully unrolled MLPs on ECP5"
math: true
mermaid: true
render_with_liquid: false
---

Of the folded multilayer perceptron (MLP) designs, the one with a single multiplier reached the highest clock frequency. At 107.8 MHz it completed 0.112 million inferences per second. The design with 16 multipliers ran at 88.6 MHz and completed 0.995 million inferences per second. Both returned exactly the same scores for every test window.

How much hardware does it take to accept a new window on every clock? In [Lab 02](https://github.com/lacie-life/fpga-neural-networks/tree/main/labs/02-mlp), we implement the same tactile classifier on the ECP5 in two ways. We first reuse a bank of multipliers across both layers, then generate a separate circuit for every neuron. The comparison lets us trace the time spent on one inference and the interval between successive inferences back to the arithmetic in each layer.

- [Background and related work](#background)
- [Definitions](#definitions)
- [Worked example](#example)
- [Research questions](#questions)
- [Method and setup](#method)
- [Results and ablations](#results)
- [Discussion](#discussion)
- [Takeaways and exercises](#takeaways)
- [Run it](#run-it)

## Background and related work {#background}

In post 01 we measured the cost of multiplying a feature by a weight. A dense layer gives us a choice about how to use that circuit. Suppose we have just read the first feature of a window. We can multiply it by the first weight in every row of the matrix and start all the dot products together. If we have fewer multipliers than rows, we can start a group of dot products, finish them and read the feature again for the next group.

The order of these operations determines what the memory has to supply. With one running sum per row, a single feature can feed several multipliers, each of which needs a different weight. The partial sums stay in local registers. Sze et al. describe how such choices affect the movement of weights, activations and partial sums in neural network accelerators. For this MLP, the same choice also determines how long we have to retain the input vector. [Sze et al.](https://arxiv.org/abs/1703.09039)

A second choice arises at the boundary between layers. A shared engine can finish the hidden layer, save its outputs and use them as inputs to the next layer. With a separate circuit for each layer, the output layer can work on one window while the hidden layer processes the next. Venieris et al. discuss these alternatives in their survey of FPGA toolflows for convolutional networks. The small dense network here lets us count the cycles at the boundary explicitly. [Venieris et al.](https://arxiv.org/abs/1803.05900)

Duarte et al. use a reuse factor to control how often a multiplier participates in the evaluation of a layer in hls4ml. Their particle physics application motivates a short interval between inputs as well as a bound on the time to a decision. FINN exposes parallelism along both dimensions of a weight matrix through processing elements and lanes within each element. Its original binary networks use bit comparisons and population counts for the dot products. Here we use signed integer products and vary the number of output neurons that share an input in each cycle. [Duarte et al.](https://arxiv.org/abs/1804.06913) [Umuroglu et al.](https://arxiv.org/abs/1612.07119)

When the weights are known at synthesis time, the compiler can also specialise the arithmetic. A column of the matrix then gives several constant multiples of the same input. Voronenko and Püschel study how to share intermediate sums among these products. We generate each expression independently and let synthesis optimise the resulting network. This gives us a way to ask whether the savings from recoding an isolated weight in post 01 carry over to a complete classifier.

## Definitions {#definitions}

**1. Integer MLP.** Let $x$ be the vector of 51 signed 8-bit feature codes in $\mathrm{Q}2.5$ format. The represented feature is $x_i2^{-5}$. The integer matrices $W_1$ and $W_2$ have shapes $16\times51$ and $8\times16$. With bias vectors $b_1$ and $b_2$, the model computes

$$
\begin{aligned}
a&=W_1x+b_1,\\
h_j&=\min\left(127,\left\lfloor\frac{\max(0,a_j)}{2^{S_1}}\right\rfloor\right),\\
z&=W_2h+b_2.
\end{aligned}
$$

The accumulators and logits $z$ are signed 24-bit integers. The hidden activation $h_j$ fits in a signed byte. The predicted class is the smallest index attaining the maximum logit. We number features, neurons and classes from zero.

**2. Folding.** A multiply-accumulate (MAC) lane updates one running sum per issued input. With $M$ lanes, group $g$ assigns lane $j$ to output $gM+j$. The hidden and output layers require $G_1=\lceil16/M\rceil$ and $G_2=\lceil8/M\rceil$ groups. Each group visits every input to its layer once.

**3. Full unrolling.** Each neuron has a balanced tree that adds its constant products and bias. Let $P$ denote the number of tree levels between pipeline registers. A setting of $P=0$ omits registers inside the trees. The circuit still registers the input, hidden activations, logits and class.

**4. Latency and initiation interval.** The latency $D$ counts clock cycles from accepting a vector through producing its result, including the input and output register stages. The initiation interval $\mathrm{II}$ counts cycles between successive input acceptances under continuous demand. With $f_{\max}$ in MHz, the estimated latency in microseconds and throughput in million inferences per second are

$$
t=\frac{D}{f_{\max}},\qquad R=\frac{f_{\max}}{\mathrm{II}}.
$$

**5. Logic cells.** We use the same count as in post 01 and in the throughput plot. A four-input lookup table occupies one position and a two-bit carry cell occupies two, giving $L=N_{\mathrm{LUT4}}+2N_{\mathrm{CCU2C}}$. We report flip-flops (FF), dedicated multipliers (DSP) and embedded block RAMs (EBR) separately.

## Worked example {#example}

### Scheduling four lanes

Take $M=4$. On the first issue cycle the circuit reads $x_0$ and four weights from column zero of $W_1$. Each lane adds its product to the corresponding bias. On the next cycle the circuit issues $x_1$ and the next four weights. After 51 issues, the lanes have received all the operands for hidden neurons 0 through 3.

The next group starts with $x_0$ again. By the time its first products reach the accumulators, the previous group has finished accumulating. The first product selects the new bias in place of the old sum. This lets the circuit issue the groups consecutively, with a wait only at the end of each layer.

The hidden layer takes $\lceil16/4\rceil\times51=204$ issue cycles. The output layer takes $\lceil8/4\rceil\times16=32$. In each case the controller spends seven cycles in `WAIT` after the last issue. The first wait allows the last hidden values to reach their registers. The second ends with logit zero loaded as the current maximum. The circuit then compares the remaining seven logits, one per cycle.

| Operation | Cycles | Last cycle |
| --- | ---: | ---: |
| Accept the feature vector | 1 | 1 |
| Issue hidden-layer operands | 204 | 205 |
| Drain the pipeline | 7 | 212 |
| Issue output-layer operands | 32 | 244 |
| Drain the pipeline and initialise the maximum | 7 | 251 |
| Compare logits 1 through 7 | 7 | 258 |

The last comparison returns the class and makes the circuit ready for the next vector. Counting the acceptance cycle gives $1+204+7+32+7+7=258$ cycles per inference. The same count gives the interval between acceptances because the circuit holds just one window at a time.

### Following one score through the circuit

Take the first test window at seed 0 and the 8-bit model, which uses $S_1=8$. Hidden neuron 2 has an accumulator value of 12,114. Since $12{,}114=47\times256+82$, shifting gives 47. Neuron 0 has a sum of $-3{,}537$ and contributes zero after the rectified linear unit (ReLU). Applying the same rule to all 16 sums gives

$$
h=(0,0,47,42,\ 13,43,0,0,\ 0,39,44,9,\ 17,0,40,53).
$$

In the output layer, lane 1 of group 0 computes $z_1$. Its bias is $-251$. We can omit the zero contributions by hand and collect the remaining products in the order in which the lane receives them.

$$
\begin{aligned}
z_1={}&-251-24(47)+73(42)-36(13)-7(43)\\
      &+63(39)+32(44)-41(9)-69(17)\\
      &+54(40)+70(53)\\
   ={}&-251+1169+2323+5870=9111.
\end{aligned}
$$

The folded circuit still issues all 16 inputs for this group. The first comparison replaces $z_0=1396$ with $z_1=9111$ as the running maximum. The largest of the remaining scores is 4672, so class 1 wins by $9111-4672=4439$ integer units. A testbench that checked only the class could miss an error in any of these scores.

## Research questions {#questions}

- **RQ1.** How does the MLP compare with the linear readout on the tactile task, and how does reducing weight precision affect accuracy?
- **RQ2.** How closely does the folded schedule predict the simulated cycle count? How much throughput do additional lanes buy once we account for routed clock frequency?
- **RQ3.** What does full unrolling cost at fixed precision, and how do pipeline spacing and constant recoding change the area and timing of the resulting circuit?

## Method and setup {#method}

### Data and training

We use the simulated press and sliding contacts from post 01. Each of eight materials contributes 150 windows. A random split gives $8\times150=1200$ windows, of which $0.7\times1200=840$ train the model and $0.3\times1200=360$ test it. We repeat the procedure with five seeds, using each seed for both data generation and weight initialisation.

Each window contains 512 samples at 1 kHz on one normal and two shear axes. For each axis we subtract the mean, compute the spectrum and sum the squared magnitudes in 15 logarithmically spaced bands from 2 to 250 Hz. The log energies, original mean and standard deviation give $3(15+2)=51$ features. We standardise each feature using the training split and apply those statistics to the test split.

The floating-point network has a hidden layer of 16 ReLUs and eight output scores. We train it in NumPy with full-batch Adam for 400 epochs, using softmax cross-entropy, a learning rate of 0.01 and a weight penalty coefficient of $10^{-4}$. For each seed we quantise the same fitted network at each weight width. All hardware variants use the model and test windows from seed 0.

### Integer arithmetic

We round the standardised inputs to the nearest multiple of $s_x=2^{-5}$ and clip the integer codes to the range $-128\le x_i\le127$. For $B$ weight bits, each layer $\ell$ has its own symmetric scale $s_\ell$. Writing $V_\ell$ for the floating-point weights, we compute

$$
s_\ell=\frac{\max_{j,i}|V_{\ell,ji}|}{2^{B-1}-1},\qquad
W_{\ell,ji}=\operatorname{round}\left(\frac{V_{\ell,ji}}{s_\ell}\right).
$$

The first bias uses the product scale $s_xs_1$. To set the hidden range, we compute the 99.9th percentile $p$ of the rectified first-layer sums over the training set. The shift is $S_1=\max(0,\lceil\log_2(p/127)\rceil)$. The right shift discards the low bits, and saturation limits larger results to 127.

The hidden scale is therefore $s_h=2^{S_1}s_xs_1$. We round the second bias in units of $s_hs_2$. Every logit now has the same positive scale, so we can compare the integer values directly. This use of a wider accumulator and a separate rescaling step follows the integer inference formulation of Jacob et al. [Jacob et al.](https://arxiv.org/abs/1712.05877)

### Folded and unrolled datapaths

The folded design `mlp_fold` captures the entire feature vector when `in_valid` and `ready` are high. It then broadcasts one stored feature or hidden activation per clock. The weight ROM holds one word of $M$ signed bytes per layer, group and input index. A second ROM supplies the $M$ biases for the group. Each lane uses a hard multiplier. With $M=16$, the output layer uses only eight lanes and the remaining weight slots contain zeros.

The five pipeline stages issue an address, read the operands, register them, multiply and accumulate. Write-back stores the requantised hidden value or the final logit. The group index and the flags marking the first and last products travel with the operands. In the operand register ablation we set `OPREG=0` and shorten each wait by one cycle.

For full unrolling, `gen_par` writes Verilog from the quantised coefficients. A zero weight contributes no term. Each neuron adds its bias as one more term in the tree. When omitting zeros leaves a shorter tree, delay registers align its output with the other neurons in the layer. The final comparison tree carries the winning index alongside each score. A delay line keeps the logits aligned with the class.

We synthesise the unrolled circuits with `-nodsp`. At $P=2$ we compare ordinary constant products with explicit canonical signed digit (CSD) expressions. CSD uses digits from $\{-1,0,1\}$ with no adjacent nonzero digits. For example, $127x=2^7x-x$ uses a shift and a subtraction. Both expressions represent the same integer coefficient.

### Verification and measurement

The Python integer model specifies the arithmetic. We simulate the folded designs with Icarus Verilog and the unrolled designs with Verilator. The testbench supplies vectors as fast as the circuit accepts them. For each variant we compare all eight logits and the class index on every test window, in order. We count cycles in simulation and check the unrolled pipeline depth against the length of the output stream.

Yosys `synth_ecp5` supplies the LUT4 and CCU2C counts. We place and route each design out of context on the LFE5U-85F with nextpnr-ecp5, seed 1 and a 150 MHz target. The routed report supplies the FF, DSP and EBR counts and the achieved $f_{\max}$. The throughput and latency estimates use that frequency for each design. The measurements cover the classifier core. We measured no power. [nextpnr](https://github.com/YosysHQ/nextpnr)

## Results and ablations {#results}

At 8 bits the fully unrolled circuit with $P=2$ and CSD sustained an estimated 56.9 million inferences per second. The fastest folded circuit reached 0.995 million. Both produced the same integer outputs. In fact, every simulated variant matched its reference on all 360 windows, including the two variants whose implementation stopped before a routed result was available.

### E1. Accuracy and weight precision

The floating-point MLP achieved mean accuracy of 0.952, compared with 0.888 for the linear readout in post 01. The difference is $0.952-0.888=0.064$, or 6.4 percentage points. The table reports the mean and standard deviation across the five seeds, together with the seed 0 results.

| Model | Mean accuracy | Standard deviation | Seed 0 accuracy | Nonzero weights, seed 0 |
| --- | ---: | ---: | ---: | ---: |
| Floating point | 0.952 | 0.006 | 0.961 | — |
| 8-bit weights | 0.953 | 0.006 | 0.958 | 843 |
| 6-bit weights | 0.953 | 0.006 | 0.961 | 816 |
| 4-bit weights | 0.939 | 0.005 | 0.944 | 657 |

The network has $51\times16+16\times8=944$ weights. Reducing the width from 8 to 6 bits removed $843-816=27$ nonzero terms at seed 0. At 4 bits the reduction reached $843-657=186$ terms. The mean accuracy fell by $0.953-0.939=0.014$ relative to 8 bits. The unrolled generator can exploit the extra zeros directly, while the folded controller still visits every matrix position.

### E2. Throughput and logic cost

![Throughput against logic cells on logarithmic axes for folded MAC lanes and unrolled constant products](02-mlp-pareto.webp){: w="720"}
_The folded series uses 8-bit weights and the operand register. The unrolled series use two adder levels between registers. Each point represents a completed implementation. Both axes use logarithmic scales._

The gap between the two groups of points comes from the interval between inputs. The folded engine runs at a higher clock frequency throughout this comparison. At $P=2$, the unrolled circuits accept a new vector every clock and reach 49.7 to 73.3 million inferences per second. The horizontal axis counts logic cells alone. The folded points also consume one DSP per lane.

For the folded design, the schedule in the worked example generalises to

$$
D=\mathrm{II}=1+51\left\lceil\frac{16}{M}\right\rceil+
16\left\lceil\frac{8}{M}\right\rceil+2(7)+7.
$$

| Lanes $M$ | Cycles | LUT4 | CCU2C | FF | DSP | EBR | $f_{\max}$ (MHz) | Million inf/s | Latency (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 966 | 1,108 | 45 | 945 | 1 | 1 | 107.8 | 0.112 | 8.9611 |
| 2 | 494 | 1,135 | 65 | 1,029 | 2 | 1 | 106.9 | 0.216 | 4.6212 |
| 4 | 258 | 1,310 | 104 | 1,147 | 4 | 1 | 88.7 | 0.344 | 2.9087 |
| 8 | 140 | 1,314 | 184 | 1,261 | 8 | 2 | 102.6 | 0.733 | 1.3646 |
| 16 | 89 | 1,671 | 216 | 1,633 | 16 | 4 | 88.6 | 0.995 | 1.0046 |

The predicted counts agree with simulation for every lane count. The table gives whole cycles per inference. The testbench counts two additional clocks over the entire stream, so the recorded mean for four lanes is $258+2/360=258.0056$. The script uses the stream mean for the time and rate estimates.

Doubling the lanes from 8 to 16 saves $140-89=51$ cycles, all in the hidden layer. Both designs finish the output layer in a single group. At 16 lanes, acceptance, waits and comparisons account for $(1+14+7)/89\approx25\%$ of the schedule. Even with enough lanes for every neuron, the engine still has to issue the 51 features and then the 16 hidden activations.

### Ablation. Registering the operands

Removing the register before the multiplier saves two cycles per inference. At every tested lane count it also lengthens the clock period enough to increase the time to a result.

| Lanes | Operand register | FF | Cycles | $f_{\max}$ (MHz) | Million inf/s | Latency (µs) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Off | 905 | 964 | 79.5 | 0.082 | 12.1259 |
| 1 | On | 945 | 966 | 107.8 | 0.112 | 8.9611 |
| 4 | Off | 1,063 | 256 | 76.5 | 0.299 | 3.3465 |
| 4 | On | 1,147 | 258 | 88.7 | 0.344 | 2.9087 |
| 16 | Off | 1,483 | 87 | 75.1 | 0.863 | 1.1585 |
| 16 | On | 1,633 | 89 | 88.6 | 0.995 | 1.0046 |

The four-lane timing reports show where the extra time goes. Without the register, the critical path starts at an EBR output pin, crosses the combinational $18\times18$ multiplier and ends at the product register. With the operand register, the critical path runs through the sequential maximum update. The extra $1147-1063=84$ flip-flops split the memory read and multiplication across cycles. The argmax now sets the clock period for the entire inference.

### Ablation. Spacing the pipeline registers

![Routed frequency, flip-flop count and latency at three pipeline spacings for the unrolled 8-bit MLP](02-mlp-pipelining.webp){: w="720"}
_The bars show the achieved frequency for ordinary 8-bit constant products. The labels give the rounded frequency, flip-flop count and latency in clocks._

Among the three routed designs, the most densely registered circuit had the highest throughput and the longest latency. With a register after every adder level, the first result takes 17 clocks. Once the pipeline fills, it returns a result every clock. In simulation the 360-window stream took $360+17+1=378$ clocks including the testbench overhead.

| $P$ | LUT4 | CCU2C | FF | $f_{\max}$ (MHz) | Latency (clocks) | Latency (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27,306 | 9,097 | 17,833 | 61.5 | 17 | 0.2764 |
| 2 | 40,528 | 4,983 | 6,776 | 49.7 | 10 | 0.2012 |
| 4 | 47,889 | 3,020 | 2,131 | 32.8 | 6 | 0.1829 |

The denser pipeline used more flip-flops and fewer LUT4s. The increase in carry cells offsets part of the LUT saving. At $P=1$ the count is $27{,}306+2(9097)=45{,}500$ logic cells, compared with $47{,}889+2(3020)=53{,}929$ at $P=4$. The registers divide the trees into smaller combinational cones that ABC maps differently. The counts establish the direction of the change for this network and synthesis flow.

With no registers inside the trees, simulation gave a latency of four clocks. Yosys `synth_ecp5` had yet to finish when the run stopped after 53 minutes. We have no routed frequency for converting those four clocks to elapsed time.

### E3. Constant products and explicit CSD

We fixed $P=2$ and changed the expression for each constant product. All routed designs in this comparison used zero DSPs and zero EBRs. Each took ten clocks to return a result and accepted a new vector every clock.

| Weight bits | Product | LUT4 | CCU2C | FF | $f_{\max}$ (MHz) | Latency (µs) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Ordinary | 40,528 | 4,983 | 6,776 | 49.7 | 0.2012 |
| 8 | CSD | 32,679 | 3,736 | 7,888 | 56.9 | 0.1757 |
| 6 | Ordinary | — | — | — | — | — |
| 6 | CSD | 21,557 | 3,117 | 7,591 | 61.8 | 0.1618 |
| 4 | Ordinary | 12,148 | 2,402 | 6,414 | 70.8 | 0.1412 |
| 4 | CSD | 11,796 | 2,327 | 6,580 | 73.3 | 0.1364 |

At 8 bits, CSD reduced the logic count from $40{,}528+2(4983)=50{,}494$ to $32{,}679+2(3736)=40{,}151$. The saving was $(50{,}494-40{,}151)/50{,}494\approx20.5\%$. At 4 bits the corresponding counts were $12{,}148+2(2402)=16{,}952$ and $11{,}796+2(2327)=16{,}450$. Here the saving was $(16{,}952-16{,}450)/16{,}952\approx3.0\%$.

The ordinary 6-bit design reached the router. After 165,000 iterations, nextpnr still reported 45,044 overused wires, and the run stopped after 52 minutes. The CSD version routed at 61.8 MHz. The result illustrates why an estimate based on weight width alone gives an incomplete picture of the implementation.

## Discussion {#discussion}

At fixed 8-bit precision, the 16-lane engine used $1671+2(216)=2103$ logic cells and 16 DSPs. The unrolled CSD design with $P=2$ used $40{,}151/2103\approx19.1$ times as many logic cells and delivered $56.9/0.995\approx57.2$ times the throughput. Its logic count corresponds to $40{,}151/83{,}640\approx48\%$ of the LUT positions on the LFE5U-85F. In the terminology of hls4ml, increasing reuse lets the designer spend more cycles per inference to conserve arithmetic resources. Here the change also moves the products from logic into dedicated multipliers.

If the application tolerates the measured loss in accuracy, the 4-bit CSD design offers another trade-off. Relative to the same folded engine, it delivered $73.3/0.995\approx73.7$ times the throughput for $16{,}450/2103\approx7.82$ times the logic cells and used zero DSPs. This comparison changes both the schedule and the model precision. The 8-bit comparison holds the weights fixed while changing the schedule, storage and arithmetic units.

For a tactile system, the rate of feature vectors depends on the window stride. At 1 kHz, a new window every 512 samples gives $1000/512\approx1.95$ vectors per second per stream. Even with a stride of one sample, a stream supplies 1000 vectors per second. The single-lane engine could accept $0.112\times10^6/1000=112$ such streams on average if the features were ready on time. At that rate the area saved by folding leaves room for the feature extractor and other circuits.

Near one million vectors per second, the 16-lane result leaves little margin. At rates of tens of millions per second, the unrolled designs provide a way to meet the demand if the input interface can keep up. For example, the 8-bit CSD circuit at 56.9 MHz would require $51\times8\times56.9=23{,}215.2$ million input bits per second at its core boundary. A source that supplies one feature per clock would need a different schedule or a buffer that can deliver whole vectors at the required rate.

### Limits of the measurements

The accuracy comparison covers simulated contacts. Both the generated data and the initial weights vary across seeds, so the standard deviations combine these effects. The linear readout in post 01 used ridge regression, whereas the MLP used cross-entropy and Adam. The observed gain belongs to the two fitted classifiers. A controlled comparison of the hidden layer alone would require matching the training objectives and procedures.

The hardware results use a single trained model per precision and one placement and routing seed. A different set of weights can change the number and location of zero terms and the structure of the constant products. The out-of-context timing estimates also exclude the board interface and the time to extract features. The stopped synthesis and routing runs establish what happened within their time budgets. Other implementation settings could give different outcomes.

## Takeaways and exercises {#takeaways}

- At 16 lanes the output layer already fits in one group. The folded schedule spends $51+16=67$ clocks issuing operands and $1+14+7=22$ clocks on acceptance, waits and comparisons.
- Registering the multiplier operands added two clocks per window and reduced elapsed latency at all three tested lane counts.
- In the unrolled MLP, a register at every adder level gave the highest 8-bit throughput. Four levels between registers gave the shortest elapsed latency among the routed 8-bit ordinary products.
- At fixed 8-bit precision, the $P=2$ CSD circuit traded about 19 times the logic cells for about 57 times the throughput of the 16-lane engine.

### Exercises

1. Evaluate the folded cycle formula at $M=3$. How many lanes are idle in the last group of each layer? Count the unused weight slots over one inference.
2. For the four-lane engine, calculate the minimum frequency at which the design with the operand register would match the throughput of the design without it. Compare the result with 88.7 MHz.
3. Suppose the source delivers one 8-bit feature per clock. For the unrolled $P=2$ design, derive the interval between complete vectors and the resulting throughput at 56.9 MHz. How many independent feature inputs would sustain one inference per clock?

## Run it {#run-it}

From the companion repository root, run the full sweep and regenerate the figures. The scripts use NumPy, Matplotlib, Icarus Verilog, Verilator, Yosys and nextpnr-ecp5. The plotting script reads `results/02/mlp.json`.

```bash
python labs/02-mlp/run.py
python labs/02-mlp/plots.py
```

## References

- V. Sze et al., [Efficient Processing of Deep Neural Networks: A Tutorial and Survey](https://arxiv.org/abs/1703.09039), 2017.
- S. I. Venieris, A. Kouris and C.-S. Bouganis, [Toolflows for Mapping Convolutional Neural Networks on FPGAs: A Survey and Future Directions](https://arxiv.org/abs/1803.05900), ACM Computing Surveys, 2018.
- J. Duarte et al., [Fast inference of deep neural networks in FPGAs for particle physics](https://arxiv.org/abs/1804.06913), JINST 13 P07027, 2018.
- Y. Umuroglu et al., [FINN: A Framework for Fast, Scalable Binarized Neural Network Inference](https://arxiv.org/abs/1612.07119), FPGA 2017.
- Y. Voronenko and M. Püschel, *Multiplierless Multiple Constant Multiplication*, ACM Transactions on Algorithms, 2007.
- B. Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877), CVPR 2018.
- [Lattice ECP5 family](https://www.latticesemi.com/Products/FPGAandCPLD/ECP5).
- [nextpnr](https://github.com/YosysHQ/nextpnr).
