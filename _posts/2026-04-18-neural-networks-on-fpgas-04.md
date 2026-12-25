---
title: "Neural Networks on FPGAs 04 — Networks Without Multipliers: Binarized MLPs and LUT Networks"
date: 2026-04-18 09:00:00 +0700
categories: [Tutorial]
tags: [FPGA, Neural Networks, BNN, LogicNets, Quantization, N-MNIST]
description: "How a binarized MLP uses block RAM on N-MNIST, how truth tables trade accuracy for throughput on tactile features, and why the argmax limits both circuits."
img_path: /assets/img/post_assest/fpga-neural-networks/
image:
  path: /assets/img/post_assest/fpga-neural-networks/04-lutnet-pareto.webp
  alt: "Accuracy vs logic cells for LUT networks and arithmetic MLPs, and fmax with two argmax designs"
math: true
mermaid: true
render_with_liquid: false
---

The smallest tactile classifier in this experiment accepted a new window every clock. It used 285 four-input lookup tables and reached 267.2 MHz after place and route. With exactly the same neuron functions, an earlier version reached only 47.5 MHz. How did finding the largest of eight 4-bit scores cost us a factor of $267.2/47.5\approx5.6$ in throughput?

In [Lab 04](https://github.com/lacie-life/fpga-neural-networks/tree/main/labs/04-binary-lut), we remove multipliers in two ways. We first count matching bits in a binarized multilayer perceptron (MLP) for N-MNIST. Then we tabulate the entire function of each neuron in a network for the tactile features of post 02. Both circuits have to choose a class. Changing how they make that choice lets us see which part of each network sets the clock.

- [Background and related work](#background)
- [Definitions](#definitions)
- [Worked examples](#examples)
- [Research questions](#questions)
- [Method and setup](#method)
- [Part A. Binarized MLP on N-MNIST](#bnn)
- [Part B. LUT network on tactile features](#lutnet)
- [Discussion](#discussion)
- [Takeaways and exercises](#takeaways)
- [Run it](#run-it)

## Background and related work {#background}

In post 02 we knew the weights of the tactile MLP when we generated the circuit. We could express each constant product as a sum or difference of shifted inputs. The resulting circuit used no dedicated multipliers, but it still had to form the products and add them. How much of that arithmetic can we remove if we train the network with the circuit in mind?

Courbariaux et al. constrain weights and activations to $-1$ and $+1$ in the forward pass while keeping real-valued weights for training. A product then asks whether two signs agree. In a hidden layer, the next operation asks whether the sum of those products is large enough to turn the output on. FINN combines these observations to implement a neuron with bit comparisons, a population count and a threshold. [Courbariaux et al.](https://arxiv.org/abs/1602.02830) [Umuroglu et al.](https://arxiv.org/abs/1612.07119)

FINN lets us process several neurons and several inputs per neuron at once. FINN-R extends this approach to mixed precision and explores resource allocation across layers. We keep the trained network fixed and vary both dimensions of parallelism. As Sze et al. describe, the dataflow determines which operands stay local and how many we must deliver each clock. [Blott et al.](https://arxiv.org/abs/1809.04570) [Sze et al.](https://arxiv.org/abs/1703.09039)

If a neuron reads only a few quantised inputs, we can evaluate every possible combination ahead of time. LogicNets designs networks whose neurons fit into small truth tables. The hardware can then evaluate every neuron in a layer at once. Input precision determines both the information available to the network and the cost of adding an input. [Umuroglu et al.](https://arxiv.org/abs/2004.03021) [Nagel et al.](https://arxiv.org/abs/2106.08295)

PolyLUT uses the same table capacity to learn piecewise polynomial functions. We use quantised linear neurons with fixed random connections. The worked example shows how the linear function shapes the entries of a table. [Andronic and Constantinides](https://arxiv.org/abs/2309.02334)

## Definitions {#definitions}

**1. Binary dot product.** We encode $+1$ as bit 1 and $-1$ as bit 0. Let $x$ and $w$ be the input and weight bits of a neuron with fan-in $n$. The population count, or popcount, gives the number $p$ of positions where the two vectors agree. The signed dot product $d$ is

$$
p=\operatorname{popcount}(\operatorname{XNOR}(x,w)),\qquad
d=p-(n-p)=2p-n.
$$

Each match contributes $+1$ and each mismatch contributes $-1$. For a fixed $n$, the largest popcount also gives the largest dot product.

**2. Integer threshold.** At inference, batch normalisation gives $y=g(d-\mu)/s+b$, where $\mu$ is the running mean, $s>0$ is the standard deviation including the numerical stabiliser, and $g$ and $b$ are the learned gain and offset. The sign activation returns bit 1 when $y\geq0$. For $g\ne0$, substituting $d=2p-n$ gives the boundary

$$
t=\frac{n+\mu-bs/g}{2}.
$$

For $g>0$ we need $p\geq t$. For $g<0$ we need $p\leq t$. Since $p$ is an integer, we can implement both cases with one comparison and a flip bit $f$.

$$
(\tau,f)=
\begin{cases}
(\lceil t\rceil,0) & g>0,\\
(\lfloor t\rfloor+1,1) & g<0,
\end{cases}
\qquad
h=\mathbf{1}[p\geq\tau]\oplus f.
$$

For negative gain and integer $t$, the neuron still fires at $p=t$. The comparison must switch at $t+1$ before inversion.

**3. Folding.** A matrix-vector-activation unit (MVAU) processes $P$ output neurons in parallel, one per processing element (PE). Each PE compares $S$ input bits per clock, the SIMD width. For a layer with $m$ outputs and $n$ inputs, our configurations divide $m$ evenly by $P$. The number of neuron groups $N_F$, slices per group $S_F$ and issue cycles per vector $J$ are

$$
N_F=\frac{m}{P},\qquad S_F=\left\lceil\frac{n}{S}\right\rceil,\qquad
J=N_F S_F.
$$

An issue cycle starts one set of $PS$ bit comparisons. The stage also needs time to accept the vector, finish the last group and transfer the result.

**4. Lookup table.** A neuron with fan-in $F$ reads codes $q_1,\ldots,q_F$ of $B$ bits each. We concatenate them with $q_1$ in the most significant position. The address $a$ and number of entries $E$ are

$$
a=\sum_{i=1}^{F}q_i\,2^{B(F-i)},\qquad E=2^{FB}.
$$

With $D$ output bits the truth table contains $DE$ bits. A fabric LUT4 implements one Boolean function of four inputs. A neuron with more than four address bits can require several LUT4s and multiplexers for each output bit.

**5. Class and timing.** We number features, neurons and classes from zero. The argmax returns the smallest index $j$ attaining the maximum score $z_j$. We use *latency* for the time to the first result and *interval* for the number of clocks between successive results once the pipeline is running. At clock frequency $f_{\max}$ and interval $I$, the estimated throughput is $f_{\max}/I$.

## Worked examples {#examples}

### Counting matches in the first test image

For each pixel and polarity we ask whether the event count reached 1, 3 and 6. In test image 0, the numbers of pixel–polarity pairs satisfying these conditions are 887, 738 and 524. The groups overlap. A count of 6 contributes a set bit to all three groups, so the input contains $887+738+524=2{,}149$ ones out of $2\times34\times34\times3=6{,}936$ bits.

The first neuron in layer 1 has $p=3{,}659$ matches. This includes positions where both bits are zero. Its signed dot product is $2(3{,}659)-6{,}936=382$. The exported threshold is $\tau=3{,}685$ and the flip bit is zero. The neuron falls short by $3{,}685-3{,}659=26$ matches and returns bit 0. A positive dot product alone would have given the wrong activation.

Across the first hidden layer, 118 of 256 neurons fire. The next layer gives 123 ones out of 256. The output layer counts matches against its ten weight vectors and returns

$$
(204,\ 121,\ 140,\ 117,\ 101,\ 88,\ 114,\ 131,\ 125,\ 150).
$$

Class 0 wins by $204-150=54$ matches over class 9. The true label is 0. Each output neuron has the same fan-in, so we can compare these counts directly.

### Looking up a tactile neuron

Take neuron 0 of layer 1 in the seed-0 model `F2-in3`. It reads feature 42, the log energy in band 9 of 15 on the $F_y$ channel, and feature 32, the mean of the $F_x$ channel over the window. The band spans roughly 26–36 Hz. Both features have 3-bit codes, giving $2^{2\times3}=64$ addresses.

For a standardised feature $u$ we divide $[-1.5,1.5]$ into bins of width $\Delta=3/8=0.375$ and clip the resulting code to the range 0 through 7. For test window 0, whose true class is 1, the two codes are

$$
\begin{aligned}
q_{42}&=\left\lfloor\frac{-1.039+1.5}{0.375}\right\rfloor=1,\\
q_{32}&=\left\lfloor\frac{-0.257+1.5}{0.375}\right\rfloor=3.
\end{aligned}
$$

The first code occupies the upper bits, so the address is $8(1)+3=11$. Row 1, column 3 gives output code **2**.

| $q_{42}$ / $q_{32}$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 3 | 3 | 3 | 2 | 2 | 2 | 1 |
| 1 | 3 | 3 | 3 | **2** | 2 | 2 | 1 | 1 |
| 2 | 3 | 3 | 2 | 2 | 2 | 1 | 1 | 1 |
| 3 | 3 | 2 | 2 | 2 | 1 | 1 | 1 | 1 |
| 4 | 2 | 2 | 2 | 1 | 1 | 1 | 1 | 0 |
| 5 | 2 | 2 | 1 | 1 | 1 | 1 | 0 | 0 |
| 6 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| 7 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |

Moving one step down and one step left usually preserves the output. The staircase along the anti-diagonals is consistent with two negative effective weights of similar magnitude. The table has room for $64\times2=128$ bits, but the weighted sum and the quantiser constrain where the code can change. Synthesis can exploit these regularities when it builds the circuit.

## Research questions {#questions}

1. How much accuracy do we recover by retaining several levels of event count, and how does the resulting first layer affect the cost of folding the MLP?
2. On the tactile task, how do fan-in and input precision affect the cost of a fully unrolled network? How much of its accuracy gap could a better tie rule recover?
3. With the neuron functions fixed, how much does registering the argmax change the clock frequency and latency of each circuit?

## Method and setup {#method}

We use the exported integer model as the specification. For the binarized neural network (BNN) this means weights, thresholds and flip bits. For the LUT network it means connections and tables. Before quoting implementation results we check every score and class bit for bit in Verilator.

We synthesise with Yosys and place and route each core out of context with nextpnr-ecp5 on the LFE5U-85F. The device has 83,640 LUT4 positions, 156 dedicated $\mathrm{MULT18X18D}$ multipliers and 208 embedded block RAMs (EBRs) of 18 Kbit each. We take LUT4 and carry cell counts from synthesis, and flip-flops (FF), multipliers (DSP), EBRs and $f_{\max}$ from the implementation report. For the figures we count logic cells as $\mathrm{LUT4}+2\,\mathrm{CCU2C}$, as in post 02.

We combine simulated cycle counts with the routed frequency to estimate throughput and latency. We use seed 1 for a single run per design and `--timing-allow-fail` to report the achieved frequency. The cores receive complete vectors. We exclude acquisition and preprocessing and measure neither board performance nor power.

## Part A. Binarized MLP on N-MNIST {#bnn}

### What to keep of the event count

Orchard et al. recorded MNIST digits with an event camera. We use the same 60,000 training and 10,000 test recordings as in post 03. Counting ON and OFF events separately over each recording gives a $2\times34\times34$ frame. A single bit per count tells us whether an event occurred. The three-level thermometer code also records whether the count reached 3 and 6.

We train a $6{,}936\rightarrow256\rightarrow256\rightarrow10$ MLP and repeat the experiment with only the first threshold, giving 2,312 inputs. Both models use binary weights throughout and batch normalisation followed by sign in each hidden layer. The output has no batch normalisation. During training a learned scale sets the magnitude of the logits for the softmax. At inference the popcounts suffice for the class decision.

In PyTorch we use a straight-through estimator for the sign, passing the gradient where $|x|\leq1$. We clamp the latent weights to $[-1,1]$ after each update. Both runs use Adam with initial learning rate $3\times10^{-3}$, a cosine schedule, batches of 256 and 25 epochs.

| Count thresholds | Input bits | Integer test accuracy |
|:---|---:|---:|
| 1 | 2,312 | 0.9039 |
| 1, 3, 6 | 6,936 | 0.9488 |

The additional thresholds give $100(0.9488-0.9039)=4.49$ percentage points on the full test set. They also triple the first weight matrix, from $256\times2{,}312$ to $256\times6{,}936$ bits. We use the three-level model for all three hardware configurations. Its first-layer thresholds range from 3,044 to 4,103. Every batch normalisation gain in both hidden layers was positive, so all flip bits were zero in this run.

### Feeding the population counters

The three MVAUs exchange complete vectors through valid/ready handshakes. Each stage holds the input vector in a register while it works through the neuron groups. A synchronous read from the weight ROM in block RAM supplies $PS$ weights. The same $S$-bit input slice goes to every PE. If the final slice is short, we pad the input with zeros and the weights with ones so the extra positions never match.

The first pipeline stage reads the weights and selects the input slice. The second counts matches in each lane and adds them to the running total. After the last slice of a group, the third stage compares the totals with the thresholds or saves the output scores. The unit finishes the current vector before accepting another.

For the small design, layer 1 has $256/4=64$ groups and $\lceil6{,}936/32\rceil=217$ slices per group. It issues $64\times217=13{,}888$ reads. The input register supplies the same 217 slices to every group.

### Which layer sets the interval?

All three designs matched the integer model bit for bit on the first 1,000 test images, including all ten scores. The interval in the table is the median difference between successive result clocks. The first result includes the passage through all three MVAUs and the registered argmax.

| Design | $P\times S$ in L1 / L2 / L3 | L1 issue | L2 issue | L3 issue | Clocks/image | First result (clocks) |
|:---|:---|---:|---:|---:|---:|---:|
| Small | $4\times32$ / $4\times16$ / $10\times16$ | 13,888 | 1,024 | 16 | 13,895 | 14,950 |
| Mid | $16\times64$ / $8\times32$ / $10\times32$ | 1,744 | 256 | 8 | 1,751 | 2,030 |
| Large | $32\times128$ / $16\times64$ / $10\times64$ | 440 | 64 | 4 | 447 | 530 |

The interval exceeds the first layer’s issue count by seven clocks in every case. The MVAU spends four clocks draining the pipeline, one emitting the vector, one clearing the valid flag on transfer and one accepting the next input. That gives $4+1+1+1=7$ clocks. Layers 2 and 3 finish well before the next vector arrives.

![Layer issue cycles and simulated clocks per image for three BNN foldings, followed by estimated images per second against logic cells](04-bnn-folding.webp){: w="720"}

_The first layer's issue count nearly coincides with the simulated interval on the left. The right panel shows the throughput and block RAM cost of widening the datapath._

The first layer holds $6{,}936\times256=1{,}775{,}616$ of the $1{,}775{,}616+256^2+10\times256=1{,}843{,}712$ weight bits. Each weight participates in one comparison per image, so the first layer accounts for $1{,}775{,}616/1{,}843{,}712\approx96.3\%$ of the useful XNOR work.

| Design | LUT4 | CCU2C | FF | DSP | EBR | $f_{\max}$ (MHz) | Images/s | First result (µs) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | 9,258 | 1,772 | 9,601 | 0 | 104 | 39.3 | 2,828.4 | 380.41 |
| Mid | 14,400 | 2,248 | 9,894 | 0 | 122 | 41.2 | 23,529.4 | 49.27 |
| Large | 34,147 | 2,756 | 10,154 | 0 | 143 | 41.2 | 92,170.0 | 12.86 |

From small to large, the first layer goes from $4\times32=128$ to $32\times128=4{,}096$ comparisons per clock, a factor of $4{,}096/128=32$. The interval falls by a factor of $13{,}895/447\approx31.1$. The modest increase in clock frequency brings the throughput gain to $92{,}170/2{,}828.4\approx32.6$.

The LUT4 count grows by a factor of only $34{,}147/9{,}258\approx3.7$. Even the small circuit has to hold the 6,936 input bits, select one of 217 slices and buffer the results. The 217-to-1 multiplexer for the 32-bit slice accounts for much of the logic in that circuit. The input register explains much of the nearly constant FF count. The later stages each hold another 256 input bits.

The weights alone require at least $\lceil1{,}843{,}712/18{,}432\rceil=101$ EBRs with perfect packing. The wider ROMs need more blocks in parallel to supply a word, and some locations go unused. The large design occupies $143/208=68.75\%$ of the block RAM. Increasing the hidden width would put pressure on that budget even if we kept the number of PEs fixed.

### Ablation. Finding the largest popcount

The output popcounts range from 0 to 256. The first version passed ten 13-bit scores through a combinational chain of nine comparisons to the class register. Each comparison waited for the previous winner. With the MVAUs and ROMs fixed, we replaced the chain with a registered tree that compares adjacent pairs, then their winners. The lower index wins each tie.

| Design | Chain LUT4 | Tree LUT4 | Chain MHz | Tree MHz |
|:---|---:|---:|---:|---:|
| Small | 9,503 | 9,258 | 24.1 | 39.3 |
| Mid | 11,612 | 14,400 | 24.4 | 41.2 |

The four-level tree added two clocks to the reported latency and produced identical outputs. We ran the chain for small and mid only. In post 02 the sequential maximum update became the critical path once we registered the multiplier operands. Here the same operation limited the clock even though the dot products used binary arithmetic.

With the tree in place, the critical path in both small and large starts at a layer-1 weight ROM. The synchronous block RAM takes 5.61 ns from the clock edge to its output. The signal then crosses the XNOR, the popcount adder tree and the accumulator adder before reaching the register in `u1.acc`.

In the small circuit, nextpnr reports 25.45 ns along this path, with 10.11 ns in logic and 15.34 ns in routing. In the large circuit it reports 24.28 ns, with 10.18 ns in logic and 14.11 ns in routing. Routing accounts for about $15.34/25.45\approx60\%$ of the small circuit's path. Adding lanes increases the number of sums we can work on at once, while each lane still has to finish its own sum within the clock period.

### Comparison with the CNN of post 03

The CNN reads the same recordings as 5-bit counts. Our MLP reads thermometer bits and connects every input to every first-layer neuron. Both the input representation and the network change in this comparison.

| N-MNIST classifier | Integer accuracy | Images/s | First result (µs) | DSP | LUT4 | EBR |
|:---|---:|---:|---:|---:|---:|---:|
| CNN `bal-154` | 0.9692 | 4,367.5 | 230.04 | 156 | 12,214 | 5 |
| CNN `bal-154-fifo256` | 0.9692 | 4,541.1 | 221.3 | 156 | 12,475 | 11 |
| BNN large | 0.9488 | 92,170.0 | 12.86 | 0 | 34,147 | 143 |

The large BNN gives $92{,}170/4{,}541.1\approx20.3$ times the throughput of the CNN with the deeper FIFO, at a cost of $100(0.9692-0.9488)=2.04$ percentage points of accuracy. It frees all 156 DSPs and uses 143 EBRs. The CNN's weights and biases together occupy 9,272 bytes before packing. The BNN spends about 1.84 Mbit on weights alone.

The roofline argument from post 01 helps explain the difference. In the CNN a filter coefficient serves 1,024 spatial positions in the first convolution or 196 in the second. The MLP uses each weight once per image. Even one bit per weight leaves us with a large memory to read. Can we arrange for the weights to disappear into the logic itself?

## Part B. LUT network on tactile features {#lutnet}

### From a weighted sum to a truth table

We return to the simulated tactile task of posts 01 and 02. Each window gives 51 features from the normal and shear force channels. We have 1,200 windows across eight classes, with 840 for training and 360 for testing per seed. We standardise each feature using the training split and quantise it uniformly over $[-c,c]$. Following post 01, we use $c=1.0$ standard deviations for 2-bit inputs and $c=1.5$ for 3-bit inputs.

The network has widths $51\rightarrow128\rightarrow64\rightarrow8$. Each neuron reads $F$ distinct inputs selected at random from the preceding layer. We fix these connections during training. A neuron computes a weighted sum with bias, applies batch normalisation and quantises the result to an unsigned code. The hidden layers use 2 bits and the output layer uses 4 bits.

We train with straight-through rounding for 400 epochs, using Adam with initial learning rate $3\times10^{-3}$, batches of 128 and a cosine schedule. For the first 30% of the epochs we clip the activations without rounding. At export we evaluate every possible combination of input codes for each neuron. The first layer uses bin centres. Later layers use hidden codes scaled to $[0,1]$.

The resulting tables define the integer model. We generate Verilog with one constant truth table per output bit and use the concatenated input codes to select the entry. A register holds the input vector and another follows each layer. With the three-level argmax tree, the testbench supplies a vector every clock and receives the first result after seven clocks.

### How much does an extra input cost?

The name `F4-in3` means four inputs per neuron and 3-bit feature codes. Each of the 128 first-layer neurons has $2^{4\times3}=4{,}096$ entries. The remaining layers read 2-bit codes, so their neurons have $2^{4\times2}=256$ entries each. The complete network contains

$$
128(4{,}096)(2)+64(256)(2)+8(256)(4)=1{,}089{,}536
$$

table bits. Almost all of them belong to the first layer. Reducing the feature precision by one bit divides that layer's table size by $2^4=16$ and leaves the other layers unchanged.

We report the mean and standard deviation of test accuracy over three seeds. Each seed changes the simulated data, split, connectivity and initial weights. We implement the seed-0 model for each configuration. All five circuits matched every output code and class on all 360 test windows in Verilator.

| Network | Entries/neuron L1 / L2 / L3 | Table bits | Accuracy | LUT4 | FF | $f_{\max}$ (MHz) |
|:---|:---|---:|---:|---:|---:|---:|
| `F2-in3` | 64 / 16 / 16 | 18,944 | $0.344\pm0.057$ | 285 | 329 | 267.2 |
| `F3-in2` | 64 / 64 / 64 | 26,624 | $0.604\pm0.011$ | 682 | 398 | 243.6 |
| `F3-in3` | 512 / 64 / 64 | 141,312 | $0.681\pm0.029$ | 2,919 | 448 | 160.3 |
| `F4-in2` | 256 / 256 / 256 | 106,496 | $0.706\pm0.003$ | 3,359 | 460 | 169.2 |
| `F4-in3` | 4,096 / 256 / 256 | 1,089,536 | $0.739\pm0.026$ | 23,410 | 511 | 86.6 |

All five use zero CCU2C, DSP and EBR cells. Since the interval is one clock, each frequency in MHz also gives the throughput in millions of inferences per second. At fixed fan-in, increasing the feature precision improves mean accuracy in both pairs we tested. At fixed 3-bit precision, increasing fan-in from two to four raises accuracy from 0.344 to 0.739.

A LUT4 holds 16 truth bits. Dividing the table sizes by 16 gives 1,184, 1,664, 8,832, 6,656 and 68,096 LUT4s in table order. The actual counts range from $285/1{,}184\approx24\%$ to $3{,}359/6{,}656\approx51\%$ of those estimates. The staircase in the worked example illustrates why synthesis can simplify a table.

Notice that `F4-in2` uses fewer table bits than `F3-in3` but more LUT4s. The extra input affects every layer, whereas the extra feature bit affects only the first. Which Boolean functions the training produces also matters. A count of addresses alone cannot tell us how much logic synthesis can share or remove.

### Ablation. The same networks with a different argmax

![Tactile test accuracy against logic cells for LUT networks and arithmetic MLPs, and routed frequency with a compare chain or registered tree](04-lutnet-pareto.webp){: w="720"}

_The left panel shows mean accuracy with one standard deviation for the LUT networks and five-seed means for the arithmetic MLPs of post 02. The right panel compares the two argmax circuits for each network configuration._

The first argmax carried a running maximum through seven combinational comparisons between the last layer register and `cls`. Those chain results come from an earlier training run of the same five configurations. Training on the GPU is not bit-reproducible, so the truth tables of that run differ from the reported ones, and the comparison isolates the argmax only approximately. The LUT4 counts of the two runs differ by 3–6%: 276 against 285, 645 against 682, 2,835 against 2,919 and 3,527 against 3,359. The tree compares four pairs in parallel, registers the winners and repeats the procedure until one class remains. We delay the output codes alongside the class so the testbench receives both for the same window.

| Network | Chain MHz | Tree MHz | Chain FF | Tree FF |
|:---|---:|---:|---:|---:|
| `F2-in3` | 47.5 | 267.2 | 237 | 329 |
| `F3-in2` | 49.6 | 243.6 | 300 | 398 |
| `F3-in3` | 44.6 | 160.3 | 350 | 448 |
| `F4-in2` | 43.6 | 169.2 | 362 | 460 |

The chain limits all four designs to 43.6–49.6 MHz. The registered tree increased latency from five to seven clocks and added $329-237=92$ FFs in `F2-in3`, a difference that also includes the change of tables. The interval stayed at one clock. We have no chain result for `F4-in3`.

In `F2-in3` the longest path still lies inside the argmax, between two registered levels. In `F4-in3` it runs through the first layer's lookup logic. Going from $2\times3=6$ to $4\times3=12$ address bits gives the circuit more selection logic to traverse before the next register. The clock falls from 267.2 to 86.6 MHz even with the tree.

### How many errors could a tie rule fix?

Eight classes share a range of 4-bit output codes. When several classes attain the maximum, the circuit returns the lowest index. To bound the benefit of changing this rule, we ask how often the true class is among the maxima. An oracle that knows the label could choose it on every such window.

| Network | Tied maximum | Seed-0 accuracy | True class among maxima |
|:---|---:|---:|---:|
| `F2-in3` | 0.394 | 0.269 | 0.386 |
| `F3-in2` | 0.236 | 0.594 | 0.694 |
| `F3-in3` | 0.239 | 0.650 | 0.736 |
| `F4-in2` | 0.161 | 0.703 | 0.772 |
| `F4-in3` | 0.172 | 0.742 | 0.831 |

In `F4-in3` the oracle could recover at most $0.831-0.742=0.089$ of the test set. The true class scored below the maximum on $1-0.831=0.169$ of the windows. Any rule restricted to the tied winners would still miss them. This calculation uses seed 0 throughout, since the other seeds give different test windows and different tables.

### Comparison with the arithmetic MLP of post 02

The arithmetic MLP reads all 51 features in each first-layer neuron. Its floating-point accuracy averaged 0.952 over five seeds. With 8-bit and 4-bit weights the integer models averaged 0.953 and 0.939. The unrolled circuits below use canonical signed digit (CSD) expressions for the constant products and pipeline spacing $P=2$ in the notation of post 02.

| Tactile classifier | Mean accuracy | Logic cells | DSP | Million inferences/s |
|:---|---:|---:|---:|---:|
| Folded MLP, 16 lanes, int8 | 0.953 | 2,103 | 16 | 0.995 |
| Unrolled CSD, 4-bit weights | 0.939 | 16,450 | 0 | 73.3 |
| Unrolled CSD, 8-bit weights | 0.953 | 40,151 | 0 | 56.9 |
| `F4-in2` | 0.706 | 3,359 | 0 | 169.2 |
| `F4-in3` | 0.739 | 23,410 | 0 | 86.6 |

Against the folded engine, `F4-in2` gives $169.2/0.995\approx170$ times the throughput with $3{,}359/2{,}103\approx1.6$ times the logic cells and no DSPs. Much of the gain comes from accepting a new window every clock. The unrolled CSD circuits also do that, so they provide a closer comparison for the cost of replacing arithmetic with tables.

Against the 4-bit CSD circuit, `F4-in3` uses more logic and gives only $86.6/73.3\approx1.18$ times the throughput. The mean accuracy gap is $0.939-0.739=0.200$. At the other end of the sweep, `F2-in3` gives the highest throughput with the fewest cells, but its accuracy of 0.344 is much closer to uniform guessing at $1/8=0.125$ than to the arithmetic MLP.

## Discussion {#discussion}

In the BNN, every neuron sees the whole image. Adding a count threshold adds one weight per pixel and polarity to every neuron. We can afford the extra bits by folding the computation, provided the memory can deliver the words at the required rate. The clock then depends on how quickly we can read a word and accumulate its matches.

For a LUT network, adding a bit to every input multiplies the number of entries per neuron by $2^F$. The small fan-in that keeps the table tractable also limits which features a neuron can combine. With random connections and 2-bit hidden activations, the tactile network has to build a useful representation of 51 features through a succession of these small functions. The oracle calculation shows that many errors occur before the tie rule has any choice to make.

The accuracy gap is consistent with a capacity limit in this setup. We changed connectivity, precision and layer widths together relative to post 02, so the comparison cannot assign the gap to any one of them. LogicNets and PolyLUT report stronger accuracy on their own tasks. Our experiment uses fixed random connections and linear neurons, leaving open how much learned connectivity or polynomial functions would help on these 840 training windows.

In the BNN, class selection finishes well within the interval set by the first layer. The LUT network can afford those clocks because it registers the intermediate winners and keeps accepting new vectors. In both cases the additional latency buys a shorter clock period without changing the rate at which the datapath accepts inputs in cycles.

### Limits of the measurements

We trained the BNN once for each input coding. The observed difference of 4.49 percentage points includes any variation between those runs. For the LUT networks the standard deviation reaches 0.057 across three seeds, with the data, connections and initialisation varying together. GPU training can also vary between runs. The exported thresholds and tables specify what the RTL had to reproduce.

The RTL checks cover 1,000 of the 10,000 digit images and the full seed-0 tactile test splits. Sustaining one inference per clock outside the core would require a source that supplies an entire feature vector on every clock.

## Takeaways and exercises {#takeaways}

- The thermometer code gained 4.49 percentage points on N-MNIST and tripled the first weight matrix. That layer accounts for 96.3% of the binary comparisons and sets the interval in every folding we tested.
- The tactile tables support one inference per clock. The most accurate LUT network still trails the 4-bit arithmetic MLP by 20 percentage points, and an oracle tie rule leaves a substantial gap.
- Registering the argmax improved the clock in both experiments. The smallest LUT network gained the most.

### Exercises

1. Register the weight ROM output in the MVAU and split the popcount tree across clocks. Where do you expect the critical path to move? Track the first and last slice flags through the added registers and check the scores against the integer model.
2. Increase the first hidden layer to 512 neurons with the same three-level input coding. How many of the 208 EBRs would the first weight matrix need with perfect packing? How much room would remain for the other layers?
3. Use the hidden codes to resolve ties in `F4-in3`. Fit the rule on training windows and evaluate it on the seed-0 test split. What fraction of the gap between 0.742 and 0.831 does it recover?

## Run it {#run-it}

From the root of the companion repository, run the following commands. The plots use the saved argmax ablations and the MLP results from post 02.

```bash
python labs/04-binary-lut/run.py
python labs/04-binary-lut/analyze_ties.py
python labs/04-binary-lut/plots.py
```

## References

- G. Orchard et al., *Converting Static Image Datasets to Spiking Neuromorphic Datasets Using Saccades*, Frontiers in Neuroscience, 2015.
- M. Courbariaux et al., [Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1](https://arxiv.org/abs/1602.02830), 2016.
- Y. Umuroglu et al., [FINN: A Framework for Fast, Scalable Binarized Neural Network Inference](https://arxiv.org/abs/1612.07119), FPGA 2017.
- M. Blott et al., [FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of Quantized Neural Networks](https://arxiv.org/abs/1809.04570), ACM TRETS, 2018.
- V. Sze et al., [Efficient Processing of Deep Neural Networks: A Tutorial and Survey](https://arxiv.org/abs/1703.09039), 2017.
- M. Nagel et al., [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295), 2021.
- Y. Umuroglu et al., [LogicNets: Co-Designed Neural Networks and Circuits for Extreme-Throughput Applications](https://arxiv.org/abs/2004.03021), 2020.
- M. Andronic and G. A. Constantinides, [PolyLUT: Learning Piecewise Polynomials for Ultra-Low Latency FPGA LUT-based Inference](https://arxiv.org/abs/2309.02334), ICFPT 2023.
