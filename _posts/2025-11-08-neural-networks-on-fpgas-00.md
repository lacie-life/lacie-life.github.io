---
title: "Neural Networks on FPGAs 00 — Why Fabric, Which Networks, and a Bit-Exact Open-Source Flow"
date: 2025-11-08 09:00:00 +0700
categories: [Tutorial]
tags: [FPGA, Neural Networks, Spiking Neural Networks, Verilog, Hardware Acceleration]
description: "Why a signed 24-bit accumulator changes sign at product 512, how to check every partial sum against an integer model, and what a hard multiplier saves on the ECP5."
img_path: /assets/img/post_assest/fpga-neural-networks/
image:
  path: /assets/img/post_assest/fpga-neural-networks/00-overflow.webp
  alt: "A 24-bit accumulator wraps around at product 512 while an unbounded reference keeps growing"
math: true
mermaid: true
render_with_liquid: false
---

The first 511 products all increased the sum. The 512th was identical to the others, yet the accumulator jumped from a large positive value to $-8{,}388{,}608$. A floating-point reference gave $+8{,}388{,}608$. Both calculations had started at zero and added $(-128)\cdot(-128)$ at every step.

Which result should a testbench accept? In [Lab 00](https://github.com/lacie-life/fpga-neural-networks/tree/main/labs/00-toolchain), we answer that question for a signed multiply-accumulate unit (MAC), then map the same Verilog to an FPGA with and without a dedicated multiplier. The experiment establishes how we will check arithmetic and report hardware costs throughout this series, from dense layers to spiking networks.

- [Background and related work](#background)
- [Definitions](#definitions)
- [Worked example](#example)
- [Research questions and series roadmap](#questions)
- [Method and setup](#method)
- [Results](#results)
- [Discussion](#discussion)
- [Takeaways and exercises](#takeaways)
- [Run it](#run)

## Background and related work {#background}

A dense layer computes a dot product for each output. Suppose the inputs arrive one at a time. A circuit can keep a running sum for each output and use each arriving input immediately. Alternatively, it can store the input vector and reuse a smaller set of accumulators across outputs. Both schedules evaluate the same layer. They differ in how many weights must be available at once, how much state the circuit keeps and when the next input vector can begin.

This choice is particularly visible on a field-programmable gate array (FPGA). The designer can connect arithmetic units directly to local memories, distribute one input across several units or encode a fixed weight in the logic itself. Each choice creates a different demand on the routing fabric. A design with enough multipliers to evaluate a layer in parallel still needs a way to deliver their operands and collect their results.

Sze et al. describe how dataflows keep weights, activations or partial sums close to the arithmetic that uses them. The distinction matters even for a single dot product. Keeping the partial sum in a register lets the MAC update it locally, while the weights and activations must arrive at the rate at which the circuit accepts pairs. [Sze et al.](https://arxiv.org/abs/1703.09039)

At the network level, Venieris et al. distinguish streaming architectures from designs that reuse a single compute engine across layers. A streaming pipeline can overlap the processing of successive examples, provided each stage can keep up with its neighbours. A shared engine can devote its resources to one layer at a time, at the cost of scheduling the work and retaining intermediate activations. [Venieris et al.](https://arxiv.org/abs/1803.05900)

The roofline model of Williams, Waterman and Patterson gives a way to reason about the supply of operands. For a given memory interface, multiply its bandwidth by the number of operations performed per byte transferred. The smaller of this rate and the peak compute rate bounds performance. Zhang et al. applied this reasoning to FPGA convolutional accelerators. Reusing a weight from an on-chip buffer can raise the number of operations per byte fetched from external memory without changing the arithmetic in the layer.

### How precision changes the circuit

For particle physics triggers, the time available to make a decision constrains the network implementation. Duarte et al. describe how hls4ml uses high-level synthesis to implement trained networks and how the reuse factor trades parallel arithmetic for a longer schedule. A multiplier that serves several products needs a way to select the operands for each use. The cost of that selection can matter when the operands themselves are narrow. [Duarte et al.](https://arxiv.org/abs/1804.06913)

Integer inference also requires a decision about the range of each intermediate result. Jacob et al. describe a scheme in which integer weights and activations represent real values through scales and zero points. The dot product accumulates at wider precision, then a fixed-point operation converts the sum to the output scale. Nagel et al. discuss how the choice of quantization range affects clipping and rounding errors. The MAC in Lab 00 isolates the accumulation step, where an error in the range calculation can change the sign of a result before requantization begins. [Jacob et al.](https://arxiv.org/abs/1712.05877) [Nagel et al.](https://arxiv.org/abs/2106.08295)

With binary weights and activations in $\{-1,+1\}$, a product is positive when the signs agree. If $m$ of $n$ pairs agree, the dot product is $m-(n-m)=2m-n$. This identity lets a circuit count matching bits with XNOR and population count. FINN exploits binary arithmetic in a streaming architecture, and FINN-R extends the design space to quantized networks with a range of precisions. The count still has to represent every value from zero through $n$. [Courbariaux et al.](https://arxiv.org/abs/1602.02830) [FINN](https://arxiv.org/abs/1612.07119) [FINN-R](https://arxiv.org/abs/1809.04570)

LogicNets takes a different approach to the same problem of representing a neuron's output. With few inputs and low precision, the entire mapping from inputs to quantized output can fit in a truth table. Each additional input bit doubles the number of possible addresses, so the network topology matters directly to the cost of the circuit. PolyLUT extends this approach by learning piecewise polynomial functions. In either case, the integer model determines which output belongs at each address. [LogicNets](https://arxiv.org/abs/2004.03021) [PolyLUT](https://arxiv.org/abs/2309.02334)

## Definitions {#definitions}

**1. Signed representation and wrap-around.** A signed $A$-bit two's-complement register represents integers from $-2^{A-1}$ through $2^{A-1}-1$. For an integer $x$, let $r=x\bmod 2^A$ be the nonnegative remainder. The signed value obtained by retaining the low $A$ bits is

$$
\operatorname{wrap}_A(x)=
\begin{cases}
r & r<2^{A-1},\\
r-2^A & r\ge 2^{A-1}.
\end{cases}
$$

**2. Integer model and bit-exact agreement.** The integer model specifies the widths, signedness, rounding and overflow rules at each operation. For the MAC, let $a_k,b_k$ be the operands of the $k$th accepted pair and let $c_k$ indicate the start of a new sum. With $s_0=0$, the specified output is

$$
s_k=\operatorname{wrap}_A\!\left((1-c_k)s_{k-1}+a_k b_k\right),
\qquad c_k\in\{0,1\}.
$$

The register-transfer level (RTL) implementation is bit-exact on a test set if it produces the same number of valid outputs as the model and every output agrees in order at the specified width. Here the comparison includes every partial sum. A clear on the first pair of a dot product discards the previous sum and retains the new product.

**3. Resource counts.** On the ECP5, a LUT4 is a four-input lookup table, a CCU2C is a two-bit carry cell and an FF is a flip-flop. We use DSP for a dedicated `MULT18X18D` multiplier and EBR for a `DP16KD` block RAM. The synthesis report counts LUT4 and CCU2C cells separately. The place-and-route report counts occupied combinational sites (`TRELLIS_COMB`, abbreviated COMB), FFs, DSPs and EBRs.

**4. Latency and throughput.** Let $L$ be the latency in clock cycles from accepting an input to producing its result. Let $II$ be the initiation interval, the number of cycles between successive inputs in steady operation. At clock frequency $f$, latency is $L/f$ and steady throughput is $f/II$. We use $f_{\max}$ for the frequency estimated from the limiting clocked path after routing. The unit of work must accompany the rate. A pair of operands and a complete input vector represent different amounts of work.

**5. Unrolling and folding.** A fully unrolled dot product assigns each product to its own arithmetic path. A folded implementation reuses paths over time. With $n$ products and $M$ lanes that each accept one pair per cycle, issuing all products takes at least $\lceil n/M\rceil$ cycles. Memory access, accumulation and control can extend the schedule. The same choice can arise within a streaming stage or a shared engine.

## Worked example {#example}

For signed $W$-bit operands, the most negative value has magnitude $2^{W-1}$, one greater than the largest positive operand. Multiplying the two most negative values gives the largest possible product, $2^{2W-2}$. For the lab's $W=8$, the operand range is $-128$ through $127$ and the largest product is $(-128)^2=16{,}384=2^{14}$. A signed register with $15$ bits stops at $2^{14}-1$, so the product needs $16$ bits.

Now consider the accumulator. Starting from zero, the magnitude of any partial sum of at most $n$ products is bounded by $n\,2^{2W-2}$. The positive endpoint is attainable by repeating the same pair, so the exact condition for avoiding overflow for every such input sequence is

$$
n\,2^{2W-2}\le 2^{A-1}-1.
$$

For $A=24$, the largest positive sum is $2^{23}-1=8{,}388{,}607$. Dividing by the largest product gives the number of consecutive worst-case additions that fit.

$$
\left\lfloor\frac{8{,}388{,}607}{16{,}384}\right\rfloor=511.
$$

At product $511$, the sum is $511\cdot16{,}384=8{,}372{,}224$. Adding one more product gives $8{,}388{,}608=2^{23}$. The low $24$ bits now have only the sign bit set. Applying Definition 1 gives

$$
s_{512}=2^{23}-2^{24}=-2^{23}=-8{,}388{,}608.
$$

The next addition gives $s_{513}=-8{,}388{,}608+16{,}384=-8{,}372{,}224$. The circuit continues to add positive products from the negative endpoint. At product $1{,}024$, the mathematical sum is $1{,}024\cdot16{,}384=2^{24}$, whose remainder modulo $2^{24}$ is zero.

We can also solve the range condition for the minimum width. For $n\ge 1$, the smallest integer exponent $A-2W+1$ for which $2^{A-2W+1}>n$ is $\lceil\log_2(n+1)\rceil$. Hence

$$
A_{\min}=2W-1+\lceil\log_2(n+1)\rceil.
$$

For $512$ products this gives $15+\lceil\log_2 513\rceil=25$ bits. For the shorter dot products in the lab, $64\cdot16{,}384=1{,}048{,}576$, well within the $24$-bit range. This bound holds even if every random pair happens to take the worst-case value.

## Research questions and series roadmap {#questions}

The range calculation predicts a particular failure of the floating-point comparison. It also gives us a way to distinguish an arithmetic discrepancy from a misplaced clear or a missing output. The lab asks three questions.

- Do Icarus Verilog and Verilator each reproduce the integer model at every accepted pair, including the boundaries between dot products?
- Does the first disagreement with the floating-point reference occur at the predicted product, with the predicted signed value?
- How do resource use and the estimated maximum clock frequency change when synthesis must implement the multiplier in fabric logic?

The last question matters because a network can use the same arithmetic in several ways. A dense layer may share a MAC across many weights. A convolution can reuse a filter as a window moves across the input. A spiking network with binary events can add a weight when a spike arrives and skip the addition otherwise. The cost of those choices depends on how the circuit stores state and schedules work.

The early experiments use synthetic tactile signals. A simulated fingertip presses on a surface and then slides across it. Each window contains 512 samples at 1 kHz of normal force and two shear components. The generator varies sliding speed, force, direction and noise within each of eight material classes. This gives a common classification task for comparing arithmetic and architectures. The planned event-based experiments use N-MNIST and SHD.

| Planned post | Question |
| --- | --- |
| 01 | How do operand width, constant weights and quantization affect arithmetic cost and classification accuracy? |
| 02 | How much parallelism does a multilayer perceptron gain from unrolling, and what does folding save? |
| 03 | How do line buffers and weight reuse affect a convolutional pipeline? |
| 04 | When does a lookup table for a complete neuron cost less than binary arithmetic? |
| 05 | How can a recurrent network or reservoir share arithmetic while retaining state between steps? |
| 06 | How do fixed-point neuron updates and spike encodings influence the resulting spike trains? |
| 07 | How do surrogate-gradient training and conversion from a conventional network affect integer spiking inference? |
| 08 | How much work can an event queue and shared neuron hardware avoid on sparse inputs? |
| 09 | What hardware does spike-timing-dependent plasticity require, and how does local learning affect accuracy? |
| 10 | At comparable accuracy, when do spiking networks use fewer cycles or resources than binary or int8 networks on N-MNIST and SHD? |
| 11 | Which operations constrain an attention layer on a small FPGA? |

The spiking experiments make the distinction between work and elapsed time especially important. A quiet interval can reduce the number of synaptic additions while leaving neuron state updates or queue handling in the schedule. To evaluate that trade-off, we need the input sequence, the rules for updating state and the cycle count for the complete computation.

## Method and setup {#method}

### Stimulus and reference models

The Python driver uses a seeded NumPy generator to draw the two operand streams independently over the signed 8-bit range. It forms 200 dot products of length 64, with `clr` asserted on the first pair of each. This gives $200\cdot64=12{,}800$ random pairs. A final clear starts the stress block of 1,024 copies of $(-128,-128)$, bringing the total to $12{,}800+1{,}024=13{,}824$ pairs.

The integer model evaluates the recurrence in Definition 2 with Python integers and applies wrap-around after every update. The floating-point reference uses the same clear sequence and accumulates without the 24-bit restriction. Every product and partial sum in this experiment is small enough to be represented exactly by the floating-point reference. The stress block therefore tests the effect of the accumulator width without introducing a rounding error.

### Pipeline and simulation

The MAC registers the operands, registers their signed product and then adds the sign-extended product to the accumulator. The enable and clear signals travel with the data. When a valid product reaches the last stage, the delayed clear selects zero as the starting sum. When the product is invalid, the accumulator holds its value. The first valid pair carries a clear, so the initial contents of the accumulator have no effect on its first valid output.

The testbench changes inputs on falling clock edges and samples the accumulator on rising edges when `valid` is high. For the first pair, the operand registers load on the first rising edge, the product register loads on the second and the accumulator updates on the third. The result becomes available just after the third edge, so the testbench can sample it on the fourth. This gives $L=3$ clock periods from acceptance to sampling.

While the first pair moves through the pipeline, the operand registers can already accept the next pair. With uninterrupted input, $II=1$. The testbench keeps the clock running after the last pair to capture the remaining outputs. For a stream of $N$ pairs, the last pair enters $N-1$ periods after the first, so the interval from first acceptance to final sampling spans $(N-1)+L$ periods.

Icarus Verilog and Verilator each run the same testbench. The driver checks the length of each output sequence and compares it element by element with the integer model. It then searches the stress block for the first difference between the Verilator output and the floating-point reference. The driver records compilation and simulation times separately.

### Implementation and measurement rules

Yosys synthesizes the MAC for the Lattice ECP5 LFE5U-85F. We run synthesis with the default multiplier mapping and repeat it with `-nodsp` to disable dedicated multipliers. Both netlists go through `nextpnr-ecp5` with a 100 MHz target and the same placement seed. The runs are out of context, which excludes I/O buffers and the global clock buffer. The ECP5 flow uses the device documentation from Project Trellis. [Lattice ECP5](https://www.latticesemi.com/Products/FPGAandCPLD/ECP5) [nextpnr](https://github.com/YosysHQ/nextpnr) [Project Trellis](https://github.com/YosysHQ/prjtrellis)

For the series, the integer model is the specification. When a lab evaluates a classifier, we measure accuracy on that model and require the RTL to agree bit for bit on the entire test set before reporting hardware results. We take resource utilization and $f_{\max}$ from place and route, with synthesis counts available to explain the logic mapping. We obtain cycle counts from simulation, including pipeline fill and any stalls within the measured interval. Lab 00 establishes the timing of a single MAC from its testbench and reports no classification accuracy.

We measure neither power nor energy. In experiments that count simulated switching activity, the count describes transitions under a particular input sequence. Converting it to energy would require information about the physical implementation and operating conditions.

## Results {#results}

Both simulators reproduced every partial sum, including the sign change at product 512. The floating-point reference first diverged at exactly the point where the next positive integer sum exceeded the signed range. The agreement with the integer model continued through the rest of the stress block.

| Simulator | Outputs matching the integer model | Compilation (s) | Simulation (s) |
| --- | ---: | ---: | ---: |
| Icarus Verilog | 13,824 / 13,824 | 0.03 | 0.095 |
| Verilator | 13,824 / 13,824 | 13.48 | 0.024 |

For this run, Verilator took less time to execute the testbench, but compilation dominated the elapsed time. Adding the two stages gives $13.48+0.024=13.504$ s for Verilator and $0.03+0.095=0.125$ s for Icarus. The balance can change when a compiled model serves many simulations. These timings describe the development tools and are independent of the clock period of the mapped circuit.

![The 24-bit accumulator changes sign at product 512 and returns to zero at product 1,024 while the floating-point sum keeps rising](00-overflow.webp){: w="720"}
_The solid line traces the RTL accumulator and coincides with the integer model. The dashed line shows the floating-point sum. The horizontal marker denotes the largest positive signed 24-bit value._

After the wrap, the two traces rise at the same rate. Their separation is $8{,}388{,}608-(-8{,}388{,}608)=2^{24}$ at product 512 and stays constant through the last product. A checker that sampled only the end of the block would see zero. It would miss the point at which the sign changed, and a circuit stuck at zero would pass that check as well.

### Ablation of the dedicated multiplier

Disabling the dedicated multiplier increased the routed combinational site count from 52 to 357 and reduced $f_{\max}$ from 146.4 to 114.7 MHz. Both implementations met the 100 MHz target. The synthesis counts show how the logic changed when the multiplier moved into the fabric.

| ECP5 mapping | LUT4 | CCU2C | COMB | FF | DSP | EBR | $f_{\max}$ (MHz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dedicated multiplier | 24 | 12 | 52 | 61 | 1 | 0 | 146.4 |
| Fabric multiplier | 309 | 20 | 357 | 61 | 0 | 0 | 114.7 |

The fabric implementation uses $357-52=305$ additional combinational sites. Its estimated maximum frequency falls by $(146.4-114.7)/146.4\approx21.7\%$ relative to the dedicated multiplier implementation. A fabric multiplier needs logic to form and combine partial products. The additional LUT4 and carry cells are consistent with that work. The resource counts alone cannot tell us which path limited the clock frequency.

The register count follows directly from the pipeline. The operands take $8+8$ bits, the product takes $16$ and the accumulator takes $24$. Two delayed enables, two delayed clears and the output valid flag account for the remaining five bits. The total is $8+8+16+24+5=61$ in both mappings.

At the common 100 MHz target, the first 64-product dot product takes $(64-1)+3=66$ clock periods from first acceptance to final sampling, or $66/(100\times10^6)=660$ ns. The next dot product can enter the pipeline while the last product of the previous one is still in flight. Its clear travels with the new pair, so successive results arrive 64 periods apart. The steady rate is therefore $100\times10^6/64=1{,}562{,}500$ completed dot products per second for either mapping.

## Discussion {#discussion}

The stress block exposes a choice that a network designer has to make before writing the testbench. If the intended operation is modular addition, the negative result at product 512 is correct. If the intended operation is an ordinary dot product followed by a rectified linear unit, the same result would turn a large positive activation into zero. A bit-exact comparison can establish that the RTL implements the chosen arithmetic on the test set. Whether that arithmetic preserves the intended network behaviour is a separate question for the integer model.

For a trained layer, the worst-case calculation can often be tightened. Suppose the weights $w_i$ are fixed and the magnitude of every activation is at most $B$. For any prefix of the dot product,

$$
\left|\sum_{i=1}^{k} w_i x_i\right|
\le B\sum_{i=1}^{k}|w_i|
\le B\sum_{i=1}^{n}|w_i|.
$$

This bound applies to every partial sum, even when the final result is small because positive and negative terms cancel. A bias added to the accumulator also needs room. The maximum observed on a test set answers a different question about the inputs encountered so far. Post 01 will examine both kinds of evidence when choosing widths for a classifier.

The order of addition also matters when comparing architectures. With wrap-around addition at a common width, regrouping the terms preserves the final residue. With saturation after each addition, the order can affect the result. For example, start at the largest positive value $S$ and add $+1$ followed by $-1$. Saturation gives $S$ after the first step and $S-1$ after the second. Reversing the order gives $(S-1)+1=S$. Post 02 will compare a folded and a fully unrolled implementation of the same network, where the treatment of intermediate sums determines whether the two schedules are equivalent.

The ECP5 result illustrates the resource trade-off behind the reuse factor in hls4ml. A dedicated multiplier saves fabric logic in this MAC, but each parallel lane would also need operands, control and a destination for its sum. The roofline argument explains why the rate of a single lane cannot determine the throughput of a complete layer. A shared memory interface may limit the number of lanes that can receive fresh operands on every clock.

The target family also affects what synthesis can pack into a dedicated block. For the same Verilog, Yosys reports one DSP48, five flip-flops and zero LUTs in its Xilinx 7-series synthesis estimate. The five flip-flops match the number of control bits in the pipeline. The estimate stops before placement and routing, so it supports a comparison of cell mappings only.

### Limits of the measurements

The stimulus exercises signed products, successive clears and a deliberate overflow. It presents a continuous stream of valid pairs. A design that must tolerate gaps or backpressure needs tests that exercise those conditions. The saved results establish agreement on the supplied sequence, and the analytical range bound covers all operand values under its stated assumptions.

The clock estimates apply to one placement of an isolated core. A full design would introduce clock distribution, interfaces and competing demands on routing. The experiment also uses a single placement seed, so the frequency difference includes any variation due to placement. The simulator timings come from one run of each tool. The driver records tool versions in `results/00/mac.json` because changes in synthesis and placement can affect both utilization and timing.

## Takeaways and exercises {#takeaways}

- A signed 24-bit accumulator holds 511 worst-case products of signed 8-bit operands. The 512th requires a wider register if the sum must stay positive.
- Comparing every valid output checks both the arithmetic and the alignment of each clear with its product.
- On the ECP5, the dedicated multiplier saved 305 routed combinational sites. To translate clock frequency into a rate of completed dot products, the schedule must also account for the number of pairs per result.

**Exercises**

1. Replace each stress pair with $(-128,127)$. Find the first product at which the sum falls below the negative endpoint of the 24-bit range. What value would the integer model return then?
2. Keep the original stress sequence and increase the accumulator to 25 bits. Calculate the values at products 512 and 1,024. What minimum width would preserve the mathematical sum throughout the block?
3. Insert an invalid cycle immediately before the first pair of a new dot product. Trace the delayed enable and clear signals through the pipeline. Which accumulator values should the testbench record, and how does the gap affect the time between completed sums?

## Run it {#run}

The setup script creates a Python environment and uses an existing OSS CAD Suite installation if available. Otherwise it downloads the latest release. The lab writes the measurements to `results/00/mac.json` and the plotting script reads the saved simulator output. [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build)

```bash
git clone https://github.com/lacie-life/fpga-neural-networks.git
cd fpga-neural-networks
./setup.sh
source .venv/bin/activate
python labs/00-toolchain/run.py
python labs/00-toolchain/plots.py
```

## References

- J. Duarte et al., [Fast inference of deep neural networks in FPGAs for particle physics](https://arxiv.org/abs/1804.06913), JINST 13 P07027, 2018.
- Y. Umuroglu et al., [FINN: A Framework for Fast, Scalable Binarized Neural Network Inference](https://arxiv.org/abs/1612.07119), FPGA 2017.
- M. Blott et al., [FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of Quantized Neural Networks](https://arxiv.org/abs/1809.04570), ACM TRETS, 2018.
- Y. Umuroglu et al., [LogicNets: Co-Designed Neural Networks and Circuits for Extreme-Throughput Applications](https://arxiv.org/abs/2004.03021), 2020.
- M. Andronic, G. A. Constantinides, [PolyLUT: Learning Piecewise Polynomials for Ultra-Low Latency FPGA LUT-based Inference](https://arxiv.org/abs/2309.02334), ICFPT 2023.
- M. Courbariaux et al., [Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1](https://arxiv.org/abs/1602.02830), 2016.
- B. Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877), CVPR 2018.
- M. Nagel et al., [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295), 2021.
- V. Sze et al., [Efficient Processing of Deep Neural Networks: A Tutorial and Survey](https://arxiv.org/abs/1703.09039), 2017.
- S. I. Venieris et al., [Toolflows for Mapping Convolutional Neural Networks on FPGAs: A Survey and Future Directions](https://arxiv.org/abs/1803.05900), ACM Computing Surveys, 2018.
- S. Williams, A. Waterman, D. Patterson, *Roofline: an insightful visual performance model for multicore architectures*, Communications of the ACM, 2009.
- C. Zhang et al., *Optimizing FPGA-based Accelerator Design for Deep Convolutional Neural Networks*, FPGA 2015.
- [Lattice ECP5](https://www.latticesemi.com/Products/FPGAandCPLD/ECP5), [nextpnr](https://github.com/YosysHQ/nextpnr), [Project Trellis](https://github.com/YosysHQ/prjtrellis), [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build).
