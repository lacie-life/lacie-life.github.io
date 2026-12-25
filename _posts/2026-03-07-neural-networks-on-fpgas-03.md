---
title: "Neural Networks on FPGAs 03 — A Dataflow CNN: Line Buffers, Stage Balance and Stalls"
date: 2026-03-07 09:00:00 +0700
categories: [Tutorial]
tags: [FPGA, Neural Networks, CNN, Dataflow, N-MNIST]
description: "How line buffers feed a streaming CNN on N-MNIST, why 62 multipliers can run slower than 22, and how FIFOs reduce stalls on the ECP5."
img_path: /assets/img/post_assest/fpga-neural-networks/
image:
  path: /assets/img/post_assest/fpga-neural-networks/03-cnn-throughput.webp
  alt: "Images per second vs multipliers for balanced and unbalanced dataflow CNNs"
math: true
mermaid: true
render_with_liquid: false
---

The first convolution in a 22-multiplier digit classifier needed 43,140 cycles per image in our model. The second needed 29,460. Both could run at the same time, yet the simulated circuit produced a result only every 55,329 cycles. Where did the extra $55{,}329-43{,}140=12{,}189$ cycles go?

In [Lab 03](https://github.com/lacie-life/fpga-neural-networks/tree/main/labs/03-cnn), we build a streaming convolutional neural network (CNN) for N-MNIST and follow a pixel from the line buffer to the classifier. We vary the number of multipliers in each convolution and the depth of the queues between stages. A detail of the handshake accounts for exactly 1,024 cycles of the discrepancy. The rest depends on when the next stage can accept a pixel.

- [Background and related work](#background)
- [Definitions](#definitions)
- [Worked example](#example)
- [Research questions](#questions)
- [Method and setup](#method)
- [Results and FIFO ablation](#results)
- [Discussion](#discussion)
- [Takeaways and exercises](#takeaways)
- [Run it](#run-it)

## Background and related work {#background}

Consider two adjacent outputs of a $3\times3$ convolution. Their input windows share two columns. If we keep those columns, moving one pixel to the right requires only one new column. A raster stream supplies just the bottom pixel of that column. The other two arrived on earlier rows, so we need a way to retrieve them at the same column address. This is the purpose of a line buffer.

The same window serves every output channel at that position. Each filter coefficient, in turn, serves every spatial position in the output map. Sze et al. describe how a dataflow determines which operands stay close to the arithmetic units and which move between them. Here we keep the weights in local memories, hold the window still while evaluating the filters and accumulate each dot product in a register. [Sze et al.](https://arxiv.org/abs/1703.09039)

In post 01 we estimated the bandwidth required to supply a dense layer with fresh weights. The roofline model of Williams, Waterman and Patterson relates that bandwidth to the number of operations performed per byte transferred. Zhang et al. applied this reasoning to FPGA convolution, choosing loop tiles to exploit reuse within the available storage. For our first convolution, a single byte of weights can serve $32\times32=1{,}024$ products per image if we fetch it once and retain it. For the second, the corresponding count is $14\times14=196$. These counts apply at the boundary where we load the weights. The local memories still have to supply the operands on every issue cycle.

Venieris et al. distinguish a single compute engine shared across layers from a streaming architecture with dedicated stages. A shared engine can devote its multipliers to whichever layer is active and retain intermediate activations for the next pass. With dedicated stages, the first convolution can start another image while the classifier finishes the previous one. The allocation of multipliers to each layer then determines how often this overlap is possible. [Venieris et al.](https://arxiv.org/abs/1803.05900)

FINN uses a streaming architecture for binarised networks and adjusts parallelism within each layer to meet a throughput target. We use the same idea of assigning arithmetic to individual stages, with signed integer weights and wider accumulators. The question for this circuit is whether matching the work per image also matches the rate at which neighbouring stages exchange pixels. [Umuroglu et al.](https://arxiv.org/abs/1612.07119)

## Definitions {#definitions}

**1. Pixel and window.** A pixel contains all $C_I$ input channels at one spatial position. Pixels arrive in row-major order, with row $r$ and column $c$ starting at zero. For an input of height $H$ and width $W$, a valid $3\times3$ convolution produces $N=(H-2)(W-2)$ output pixels. The window ending at $(r,c)$ gives the output at $(r-2,c-2)$ when $r,c\geq2$.

**2. Tap and multiply-accumulate (MAC).** A tap pairs one input value with one weight. For output channel $o$, the accumulator starts at the bias $b_o$ and adds $K=9C_I$ products. With $C_O$ output channels, the layer performs $N C_O K$ MACs per image. We count one product and its addition as one MAC.

**3. Parallelism.** A convolution has $P$ lanes for output channels and processes $T$ taps per lane per clock. It uses $P T$ multipliers. Each lane works through the taps of one output channel before taking another channel. The number of issue cycles per window is

$$
J=\left\lceil\frac{C_O}{P}\right\rceil
  \left\lceil\frac{K}{T}\right\rceil .
$$

The ceilings account for a partially occupied group of lanes or taps. Subscripts 1 and 2 refer to the two convolutions. In the classifier, $T_3$ gives the number of input channels processed per clock by each of the 10 output lanes.

**4. Transfer and backpressure.** A pixel changes hands on a rising clock edge when both `valid` and `ready` are high. A producer with a pending pixel holds it until the receiver accepts it. When a receiver lowers `ready`, the resulting wait can propagate upstream. We call this backpressure. A first-in, first-out queue (FIFO) of depth $D$ can hold $D$ pixels in arrival order.

**5. Stage cycles and image interval.** The lab's model counts $M=HW+N(J+5)$ cycles for a convolution working in isolation. The five cycles per window cover four cycles to drain the arithmetic pipeline and one to emit the result. We use $B=M+N$ for the minimum count including the output handshake in this circuit. The simulated image interval $I$ is the median number of clocks between consecutive classifications. The first-result latency $L$ counts clocks from the start of the run to the first classification.

## Worked example {#example}

### Moving the window one column

Take the first convolution, with $H=W=34$ and $C_I=2$. At column $c$ of row $r$, the line buffers `lb0` and `lb1` supply the pixels from rows $r-2$ and $r-1$. The incoming pixel supplies row $r$. On acceptance, the circuit shifts the window left, inserts this column on the right and updates the two buffer entries at address $c$. During a stall, the window and the coordinates stay fixed.

The first complete window ends at $(2,2)$. By then the stage has accepted $2\times34+3=71$ pixels. The window contains rows 0 through 2 and columns 0 through 2. After the convolution finishes, accepting $(2,3)$ drops column 0 and adds column 3. The two windows share $3\times2\times2=12$ of their 18 input values. At the start of the next row, the first two accepted pixels replace columns left over from the preceding row before the circuit can issue another window.

The input counts fit in five bits, but the datapath stores each channel in eight. The first line buffer pair therefore needs $2\times34\times2\times8=1{,}088$ bits. Storing the whole input would take $34\times34\times2\times8=18{,}496$ bits. The window register adds $3\times3\times2\times8=144$ bits to the streaming design.

After the first pooling layer, the second convolution receives a $16\times16$ map with eight channels. Its line buffers need $2\times16\times8\times8=2{,}048$ bits, compared with $16\times16\times8\times8=16{,}384$ bits for the map. The narrower image needs more line storage because each pixel now carries four times as many channels.

### Counting the clocks in `bal-22`

The first convolution has four lanes and takes one tap per lane per clock. It covers eight output channels in two groups, each requiring 18 issue cycles. The model counts one acceptance for every input pixel and adds the work for each complete window.

$$
\begin{aligned}
J_1 &= \lceil 8/4\rceil  \lceil 18/1\rceil = 36,\\
M_1 &= 34^2+32^2(36+4+1)=43{,}140.
\end{aligned}
$$

Now follow the last clock of the window. The emit state registers the output, raises `out_valid` and returns to the idle state. On the following clock, even a receiver that is always ready needs an edge to accept that output. The convolution allows a new input only when it is idle and `out_valid` is low. The edge that clears `out_valid` therefore cannot also accept the next input.

That restriction costs one clock per output pixel, even with an empty FIFO downstream. Counting the transfer gives the minimum interval for this stage under continuous input and immediate acceptance of every output.

$$
B_1=M_1+32^2=43{,}140+1{,}024=44{,}164.
$$

The second convolution has eight lanes, so its 16 channels also take two groups. Each group now has $9\times8=72$ taps. Its smaller output map gives

$$
\begin{aligned}
J_2 &= \lceil 16/8\rceil  \lceil 72/1\rceil = 144,\\
M_2 &= 16^2+14^2(144+5)=29{,}460,\\
B_2 &= 29{,}460+14^2=29{,}656.
\end{aligned}
$$

Over a whole image, the second convolution has time to spare. At a particular pixel, it can spend 144 clocks issuing products while the first convolution finishes several windows. Whether the first stage can use those clocks depends on where it can put its results.

## Research questions {#questions}

- **RQ1.** How closely does the slowest stage's cycle count predict the interval between classifications when the stages exchange pixels directly?
- **RQ2.** How does the allocation of multipliers affect throughput, and what limits the fastest configurations?
- **RQ3.** How much of the excess interval can a FIFO after each pooling stage remove? Does increasing the depth further reduce the interval?

## Method and setup {#method}

### From events to integer logits

Orchard et al. recorded MNIST digits with an event camera moving through three saccades. N-MNIST contains 60,000 training recordings and 10,000 test recordings. Each event gives a location on a $34\times34$ sensor, a timestamp and a polarity. We count ON and OFF events separately at each pixel over the whole recording. This preserves the polarity counts and discards the order in which the events arrived.

The input to the CNN is a $2\times34\times34$ frame. We clip each count to $0,\ldots,31$ and divide by 8 for floating-point training. The integer model takes the clipped counts directly, with input scale $1/8$. We train in PyTorch for 15 epochs using Adam, cross-entropy loss and a cosine learning-rate schedule.

Each convolution uses a $3\times3$ kernel without padding, followed by a rectified linear unit (ReLU) and $2\times2$ max pooling at stride two. The first convolution expands the two input channels to eight and the second expands eight to 16. The last pooling layer leaves $7\times7\times16=784$ features for the fully connected layer.

| Layer | Output shape | Weights | MACs per image |
| --- | --- | ---: | ---: |
| Conv1 | $8\times32\times32$ | $8\times18=144$ | $32^2\times8\times18=147{,}456$ |
| Pool1 | $8\times16\times16$ | 0 | 0 |
| Conv2 | $16\times14\times14$ | $16\times72=1{,}152$ | $14^2\times16\times72=225{,}792$ |
| Pool2 | $16\times7\times7$ | 0 | 0 |
| Fully connected | $10$ | $10\times784=7{,}840$ | $10\times784=7{,}840$ |

The fully connected layer holds most of the weights, while Conv2 performs the most MACs. Including the biases, the parameters occupy $(144+1{,}152+7{,}840)+4(8+16+10)=9{,}272$ bytes before packing into memory words. All fit on chip. The two convolution stages can therefore read separate weight memories while the classifier reads its own.

We quantise each layer's weights with a single symmetric scale $s_w=\max |w|/127$ and round $w/s_w$ to the nearest integer. The bias uses the product of the input and weight scales so that it can initialise the signed 32-bit accumulator. For an accumulator value $a$, the convolution returns

$$
q(a;S)=\min\left(127,\left\lfloor\frac{\max(0,a)}{2^S}\right\rfloor\right).
$$

We use the first 2,000 training images to choose the smallest nonnegative shift that brings the 99.9th percentile of the rectified accumulators within 127 before rounding down. This gives $S_1=6$ and $S_2=8$. Each shift multiplies the scale passed to the next layer by $2^S$. The classifier uses a common scale for all ten logits, so the integer comparison preserves their order.

### Connecting the stages

The top-level circuit `cnn_top` connects Conv1, Pool1, Conv2, Pool2 and the classifier in that order. Each convolution accepts a pixel, updates its window and, when the window is complete, lowers `in_ready` while it computes. A weight memory word supplies all $P T$ coefficients for the current group of lanes and taps. The stage collects the requantised channels and emits them together as one pixel.

Pooling needs only a half-width row buffer. On an even row, the circuit takes the maximum of each horizontal pair and stores it. On the following row it compares each new pairwise maximum with its stored counterpart. This produces one pooled pixel for each pair on the odd row, with a separate maximum for each channel. A pending result occupies the pool's output register and prevents it from accepting another input.

The classifier receives the 49 pooled pixels in raster order, with 16 channels per pixel. We reorder the trained weights to match this stream. Ten lanes update all logits together, with $T_3=1$ in every configuration. Each pixel takes one acceptance cycle and 16 issue cycles. The stage model allows another 15 cycles for completion and class selection, giving $49(1+16)+15=848$ cycles per image. A sequential maximum search selects the lowest class index in a tie.

### Simulation and implementation

We use the integer model as the specification. The series normally checks bit-exact agreement over the whole test set. Here we evaluate both software models on all 10,000 test images and use the first 500 for Verilator simulation, reduced to 50 for the slowest configuration, `min`. For every simulated image we compare all ten signed logits and the class index with the integer model.

The testbench keeps the next input pixel available until the circuit accepts it and records the clock of each result. We synthesise with Yosys and use nextpnr-ecp5 to place and route the core out of context on the LFE5U-85F. We take the lookup table and carry cell counts from synthesis and the flip-flop, multiplier and block RAM counts from the implementation report. The routed clock estimate $f_{\max}$ comes from the core's register-to-register paths. [nextpnr](https://github.com/YosysHQ/nextpnr) [Lattice ECP5 family](https://www.latticesemi.com/Products/FPGAandCPLD/ECP5)

For $f_{\max}$ in MHz, the estimated throughput is $10^6 f_{\max}/I$ images per second and the first-result latency is $L/f_{\max}$ microseconds. The cycle counts come from simulation. We use one placement and routing seed per configuration and measure no power.

## Results and FIFO ablation {#results}

The floating-point model classified 96.89% of the test images correctly and the integer model classified 96.92% correctly. The difference amounts to $(0.9692-0.9689)\times10{,}000=3$ additional correct predictions in this run. Every configuration matched the integer logits and class indices on its simulated subset. We can therefore examine the effect of scheduling the same arithmetic in different ways.

### E1. How far apart are the stage and pipeline counts?

With direct connections, the largest stage count identified which convolution would limit the rate. It underestimated the interval most visibly for `min` and `bal-22`. The table gives the original model counts $M_1$ and $M_2$ and the measured interval $I$. The multiplier count includes the ten classifier lanes.

| Configuration | $P_1\times T_1$ | $P_2\times T_2$ | Multipliers | $M_1$ | $M_2$ | $I$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `min` | $1\times1$ | $1\times1$ | 12 | 153,732 | 227,028 | 308,548 |
| `bal-22` | $4\times1$ | $8\times1$ | 22 | 43,140 | 29,460 | 55,329 |
| `bal-58` | $8\times2$ | $16\times2$ | 58 | 15,492 | 8,292 | 18,285 |
| `bal-154` | $8\times6$ | $16\times6$ | 154 | 9,348 | 3,588 | 10,372 |
| `c1-heavy` | $8\times6$ | $4\times1$ | 62 | 9,348 | 57,684 | 60,214 |
| `c2-heavy` | $1\times1$ | $16\times6$ | 107 | 153,732 | 3,588 | 154,756 |

For `min`, the interval exceeds the Conv2 estimate by $308{,}548-227{,}028=81{,}520$ clocks. The output transfers account for only $14^2=196$ of those clocks. For `c2-heavy`, the entire gap above the Conv1 estimate is $154{,}756-153{,}732=1{,}024$ clocks, exactly the cost of the output transfers.

![Modelled cycles for each convolution and simulated cycles per image for the six configurations without FIFOs](03-cnn-stage-cycles.webp){: w="720"}

_The two convolution counts assume continuous service. The pipeline count measures the interval between classifications. The vertical axis is logarithmic._

The two designs with a single multiplier in Conv1 illustrate how the same producer can experience different waits. In `min`, Conv2 needs $16\times72=1{,}152$ issue cycles for one complete window. In `c2-heavy` it needs only $72/6=12$. The faster Conv2 can accept the next pooled pixel well before Conv1 has produced it. In `min`, a busy Conv2 can hold up Pool1 and eventually Conv1.

### E2. Where should the multipliers go?

![Estimated images per second against arithmetic multipliers for balanced and unbalanced allocations and two FIFO variants](03-cnn-throughput.webp){: w="720"}

_Throughput combines the simulated interval with the routed clock estimate. The diamonds show selected configurations with FIFOs after both pooling stages. Both axes use logarithmic scales._

The 62 multipliers in `c1-heavy` delivered 815.4 images/s, below the 1,055.5 images/s of `bal-22`. Only four of the 62 serve Conv2. That stage alone needs 57,684 model cycles, already longer than the entire `bal-22` interval. In `c2-heavy`, the 96 multipliers in Conv2 have to wait for a single multiplier in Conv1. Only `min` ran more slowly.

| Configuration | LUT4 | CCU2C | FF | DSP | EBR | $f_{\max}$ (MHz) | Images/s | First result (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min` | 2,774 | 521 | 2,309 | 12 | 6 | 63.6 | 206.1 | 4,873.5 |
| `bal-22` | 3,301 | 801 | 2,629 | 22 | 7 | 58.4 | 1,055.5 | 952.3 |
| `bal-58` | 5,528 | 846 | 3,319 | 58 | 5 | 55.9 | 3,057.2 | 328.9 |
| `bal-154` | 12,214 | 889 | 3,684 | 156 | 5 | 45.3 | 4,367.5 | 230.0 |
| `c1-heavy` | 5,513 | 726 | 2,648 | 63 | 6 | 49.1 | 815.4 | 1,234.6 |
| `c2-heavy` | 9,610 | 769 | 3,438 | 108 | 5 | 43.9 | 283.7 | 3,526.3 |

The DSP column counts hard multipliers. For $T=1$ or $2$, the count matches $P_1 T_1+P_2 T_2+10$. Each convolution with $T=6$ adds one block beyond that total. The likely cause is the index calculation $tT$ for selecting the next group of taps from the window. A power of two permits a shift, whereas multiplying by six can lead to a multiplier in synthesis. The extra blocks bring `bal-154` to all 156 available on the device.

Increasing $T$ also changes the work between registers. Each lane adds $T$ products to its accumulator in one cycle. The configurations with $T=6$ in both stages routed at 42.2–47.1 MHz across the FIFO sweep. The longer reduction and the routing between the multipliers and adders help explain the lower clock frequencies. For `bal-154`, the reported critical path runs from an input operand register through a multiplier and the addition logic to a Conv1 accumulator.

### Ablation. How much buffering does the pipeline need?

Set the FIFO depth to zero and consider the first pooled pixel that completes a Conv2 window. Conv2 accepts it and starts computing. Pool1 can still form its next result, but it must hold that result until Conv2 raises `in_ready`. Once the pool's output register is occupied, Conv1 can finish a window and then has to hold its own output. A local wait has reached the input of the network.

The timing of pooling matters here. Pool1 produces no pixels on an even row and one per pair on an odd row. In `bal-22`, two consecutive interior Conv1 windows take $2(1+36+5+1)=86$ clocks in isolation. During an odd row, these windows can supply another pooled pixel in less than the 144 issue clocks of a complete Conv2 window. A FIFO can absorb the burst while Conv2 works through its earlier inputs.

| Configuration | $D$ after each pool | $I$ (cycles) | EBR | $f_{\max}$ (MHz) | Images/s | First result (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bal-22` | 0 | 55,329 | 7 | 58.4 | 1,055.5 | 952.3 |
| `bal-22-fifo16` | 16 | 44,164 | 7 | 61.8 | 1,399.3 | 731.3 |
| `bal-22-fifo256` | 256 | 44,164 | 13 | 64.1 | 1,451.4 | 705.0 |
| `bal-154` | 0 | 10,372 | 5 | 45.3 | 4,367.5 | 230.0 |
| `bal-154-fifo16` | 16 | 10,372 | 5 | 42.2 | 4,068.6 | 247.0 |
| `bal-154-fifo256` | 256 | 10,372 | 11 | 47.1 | 4,541.1 | 221.3 |

At depth 16, `bal-22` recovered $55{,}329-44{,}164=11{,}165$ clocks per image. The remaining gap above the original model is $1{,}024/43{,}140\approx2.4\%$. Including the mandatory transfer clock gives exactly the measured interval. The deeper FIFOs use $13-7=6$ more embedded block RAMs (EBRs) and give the same interval. The difference in images per second comes entirely from the routed clock estimates.

For `bal-154`, all three depths gave the same interval. The depth-256 implementation produced the shortest estimated first-result latency, $10{,}423/47.1\approx221.3$ µs. The unbuffered version took two fewer clocks to produce its first result, at a lower estimated frequency. This distinction matters when comparing designs whose cycle counts differ by very little.

## Discussion {#discussion}

The fastest allocation gives Conv2 twice as many multipliers as Conv1. The MAC counts alone suggest a ratio of $225{,}792/147{,}456\approx1.53$. How much time does each stage spend issuing products? In `bal-154`, Conv1 covers all eight output channels together and needs $18/6=3$ issue clocks per window. Across the image, the arithmetic occupies $1{,}024\times3=3{,}072$ clocks. Drain and emit take $1{,}024\times5=5{,}120$ clocks. Adding the input and output transfers gives

$$
B_1=1{,}156+3{,}072+5{,}120+1{,}024=10{,}372.
$$

Even if the issue time could be reduced to zero, this schedule would still spend $1{,}156+5{,}120+1{,}024=7{,}300$ clocks on the rest of the work. Conv2, meanwhile, has an isolated count of $3{,}588+196=3{,}784$ clocks including transfers. Its 96 multipliers issue products for just $196\times12=2{,}352$ clocks per image. The stage spends most of the interval waiting for input.

A way to shorten the interval would be to overlap the drain of one window with the issue of the next. The circuit would need to preserve the operands of the current window until their last use and keep each completed result available during backpressure. A second window register and a separate output queue would allow the input and arithmetic schedules to advance independently. The timing and storage costs of that change remain open.

The roofline argument from post 01 helps explain why local weight storage is attractive. The stage counts show what happens once the operands are available. A design that keeps partial sums local, as in the dataflows discussed by Sze et al., can still leave multipliers idle while it waits to transfer results. For a streaming architecture of the kind used in FINN, the schedule of those transfers matters alongside the balance of arithmetic across layers.

The FIFO experiment changes both queue depths together. It establishes that 16 entries at each location suffice for `bal-22` under continuous input. Finding the smallest depth would require a finer sweep or an occupancy trace. The single placement and routing seed also limits what we can infer about the effect of FIFO depth on clock frequency. The identical cycle counts give a direct comparison of the schedules.

An N-MNIST recording lasts about 300 ms. At one frame per recording, the camera supplies about $1/0.3\approx3.3$ frames/s. Even `min`, at an estimated 206.1 images/s, can keep pace with that input rate. The faster designs leave room for other streams or a larger network. The latency figures start with a frame available to the testbench. Collecting events, forming the frame and delivering it to the core would also contribute to the time from the first event to a decision.

## Takeaways and exercises {#takeaways}

- Two rows and a window register suffice for raster-order $3\times3$ convolution. The line storage depends on image width and channel count.
- In `bal-22`, a FIFO after each pool reduced the image interval from 55,329 to 44,164 clocks. Counting one output transfer per window predicts the latter interval exactly.
- In `bal-154`, Conv1 issues products for three clocks per window and spends five clocks draining and emitting. Overlapping successive windows would address the largest term in its schedule.

### Exercises

1. Calculate $B_1$ and $B_2$ for `bal-58`. How many clocks separate the larger count from the simulated interval? Express the difference as a fraction of that stage's count.
2. Keep the 12 convolution multipliers of `bal-22` and set $T_1=T_2=1$. Try $P_1=3$ and $P_2=9$, then $P_1=6$ and $P_2=6$. Which allocation minimises the larger of $B_1$ and $B_2$? Account for partially occupied groups.
3. Trace FIFO occupancy in `bal-22-fifo16` across an even and an odd row of Pool1. Repeat with a FIFO after Pool1 alone. Compare the image intervals and check every logit against the integer model.

## Run it {#run-it}

From the companion repository root, activate the environment prepared by `setup.sh`. The first command trains the network, simulates the configurations and runs synthesis and place and route. The second reads `results/03/cnn.json` to regenerate both figures.

```bash
python labs/03-cnn/run.py
python labs/03-cnn/plots.py
```

## References

- G. Orchard et al., *Converting Static Image Datasets to Spiking Neuromorphic Datasets Using Saccades*, Frontiers in Neuroscience, 2015.
- V. Sze et al., [Efficient Processing of Deep Neural Networks: A Tutorial and Survey](https://arxiv.org/abs/1703.09039), 2017.
- S. Williams, A. Waterman and D. Patterson, *Roofline: an insightful visual performance model for multicore architectures*, Communications of the ACM, 2009.
- C. Zhang et al., *Optimizing FPGA-based Accelerator Design for Deep Convolutional Neural Networks*, FPGA 2015.
- S. I. Venieris, A. Kouris and C.-S. Bouganis, [Toolflows for Mapping Convolutional Neural Networks on FPGAs: A Survey and Future Directions](https://arxiv.org/abs/1803.05900), ACM Computing Surveys, 2018.
- Y. Umuroglu et al., [FINN: A Framework for Fast, Scalable Binarized Neural Network Inference](https://arxiv.org/abs/1612.07119), FPGA 2017.
- [Lattice ECP5 family](https://www.latticesemi.com/Products/FPGAandCPLD/ECP5).
- [nextpnr](https://github.com/YosysHQ/nextpnr).
