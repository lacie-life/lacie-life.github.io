---
title: "Neural Networks on FPGAs 05 — Recurrent Networks on a Sensor Stream: A Fixed-Point GRU, Activations and Folding"
date: 2026-05-30 09:00:00 +0700
categories: [Tutorial]
tags: [FPGA, Neural Networks, RNN, GRU, Reservoir Computing, Fixed Point]
description: "How training with hard activations affects a fixed-point GRU, what it costs to replace FFT features with recurrent state, and how many MAC lanes a 250 Hz tactile stream needs."
img_path: /assets/img/post_assest/fpga-neural-networks/
image:
  path: /assets/img/post_assest/fpga-neural-networks/05-gru-accuracy.webp
  alt: "GRU accuracy with exact and hard activations, and accuracy vs size for GRUs and echo state networks"
math: true
mermaid: true
render_with_liquid: false
---

A gated recurrent unit (GRU) trained with sigmoid and tanh reached a mean test accuracy of 0.865 over five seeds. We replaced both functions with piecewise-linear approximations and accuracy fell to 0.587. Both runs used floating point. We had lost $0.865-0.587=0.278$ before rounding a single weight.

In [Lab 05](https://github.com/lacie-life/fpga-neural-networks/tree/main/labs/05-rnn), we train with the piecewise-linear functions from the start. Mean accuracy reaches 0.882 in floating point and 0.879 with the integer arithmetic we implement on the FPGA. We follow one input vector through the GRU, then count the clocks and multipliers needed to keep up with a sensor. How much accuracy can we recover if we give the network more state and dispense with the fast Fourier transform (FFT) of post 02?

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

The multilayer perceptron (MLP) of post 02 receives 51 numbers for each tactile window. For each force channel we compute the log energy in 15 frequency bands, the mean and the standard deviation. That gives $3(15+2)=51$ features from 512 samples per channel. We implemented the MLP on the FPGA and computed the features in NumPy. When we timed the classifier, the spectrum was already available.

Consider what the sensor tells us during a press followed by a slide. The rise in normal force carries information about softness. Later, the rate at which the fingertip crosses successive ridges of a texture determines a vibration frequency. A network that reads the samples in order has to retain information about the press while it observes the slide. How should it decide what to keep?

Hochreiter and Schmidhuber introduced long short-term memory (LSTM) to address the difficulty of learning dependencies across long sequences. In the GRU of Cho et al., an update gate controls how much of the previous state survives each step. A reset gate controls how much the previous state contributes to a candidate replacement. Chung et al. compared GRUs and LSTMs on sequence modelling tasks. [Cho et al.](https://arxiv.org/abs/1406.1078) [Chung et al.](https://arxiv.org/abs/1412.3555)

There are several ways to reduce the work of a recurrent layer. ESE exploits sparsity in an LSTM and balances the remaining work across processing elements. C-LSTM imposes a block-circulant structure on the weight matrices so that the compressed model admits a regular computation. We retain dense matrices and vary how often we reuse each multiplier. Duarte et al. describe the reuse factor in hls4ml, and Khoda et al. study low-latency LSTM and GRU inference for physics applications. Our sensor gives us time to reuse a multiplier many times before the next sample arrives. [Han et al.](https://arxiv.org/abs/1612.00694) [Wang et al.](https://arxiv.org/abs/1803.06305) [Duarte et al.](https://arxiv.org/abs/1804.06913) [Khoda et al.](https://arxiv.org/abs/2207.00559)

In post 04 we chose the activation during training with its circuit in mind. Courbariaux et al. use hard tanh in training binarised networks. Here the hard functions also determine how the state evolves. We can change them in floating point to isolate the effect of the substitution, then apply the integer scaling and rounding described below. [Courbariaux et al.](https://arxiv.org/abs/1602.02830) [Jacob et al.](https://arxiv.org/abs/1712.05877) [Nagel et al.](https://arxiv.org/abs/2106.08295)

## Definitions {#definitions}

**1. Sequence and state.** At step $t$, the input $x_t$ has $I=6$ components. The state $h_t$ contains $H$ values summarising the inputs before step $t$. We start each window with $h_0=0$ and write $x=x_t$, $h=h_t$ and $h'=h_{t+1}$. After $T=128$ steps the readout uses $h_T$.

**2. GRU cell.** We use the PyTorch convention. The reset gate $r$, update gate $z$ and candidate $n$ each have $H$ components. The product $\odot$ acts component by component.

$$
\begin{aligned}
r &= \sigma(W_{xr}x+W_{hr}h+b_r),\\
z &= \sigma(W_{xz}x+W_{hz}h+b_z),\\
n &= \tanh(W_{xn}x+b_{xn}+r\odot(W_{hn}h+b_{hn})),\\
h' &= (1-z)\odot n+z\odot h.
\end{aligned}
$$

When $z$ is close to one, the corresponding state component changes little. When $r$ is zero, the candidate ignores the recurrent sum and its bias. This placement of the reset gate matters even at the first step, when $W_{hn}h=0$ but $b_{hn}$ can be nonzero.

We stack the three input matrices into $W_x$ and the three recurrent matrices into $W_h$. The readout $W_o h_T+b_o$ gives eight class scores, or logits. For $H=16$ the weight count, excluding biases, is

$$
3HI+3H^2+8H=48\cdot6+48\cdot16+8\cdot16
=288+768+128=1{,}184.
$$

**3. Activation functions.** We call the usual sigmoid and tanh *exact* in the floating-point experiments. The hard versions use a straight line between two saturation limits. With $\operatorname{clip}(v,l,u)=\min(u,\max(l,v))$, they are

$$
\sigma_{\mathrm{hard}}(a)=\operatorname{clip}(a/4+1/2,0,1),\qquad
\tanh_{\mathrm{hard}}(a)=\operatorname{clip}(a,-1,1).
$$

The hard sigmoid has the same value and slope as the sigmoid at zero. At $a=2$ it already returns one. A unit can then copy its previous state exactly, even when its candidate has changed.

**4. Fixed-point representation.** We write $x_q$ and $h_q$ for the stored integers. The inputs use signed Q3.4 and the state uses signed Q0.7. The state has a symmetric range so that both signs have the same maximum magnitude.

$$
x_q=\operatorname{clip}(\operatorname{round}(16x),-128,127),\qquad
h=h_q/128,\quad -127\le h_q\le127.
$$

For each weight matrix $W$ we choose the largest integer $k$ with $2^k\max|W|\le127$ and store $W_q=\operatorname{round}(2^k W)$. The input and recurrent dot products then have $4+k_x$ and $7+k_h$ fractional bits. We align them separately to ten fractional bits before adding the biases. The signed shifts are

$$
s_x=10-4-k_x,\qquad s_h=10-7-k_h.
$$

A positive shift moves bits left. A negative shift moves them right arithmetically, so $v\gg d=\lfloor v/2^d\rfloor$. In particular, a negative odd sum shifted right by one rounds down.

**5. Integer gates and update.** Let $a_x$ and $a_h$ denote the aligned sums for one unit and one gate. All gate biases below are integers in Q.10. For $r$ and $z$ we combine the input and recurrent biases before quantisation. The candidate needs both separately. The integer gates satisfy $0\le r,z\le256$ and the candidate satisfies $-127\le n\le127$. The candidate and state update use

$$
\begin{aligned}
a_n &= a_x+b_{xn}+\bigl((r(a_h+b_{hn}))\gg8\bigr),\\
h'_q &= \operatorname{clip}\bigl(((256-z)n+zh_q+128)\gg8,-127,127\bigr).
\end{aligned}
$$

The gate scale is $1/256$, so the value one needs a ninth bit. Adding 128 before the final shift rounds the weighted sum to the nearest state integer, with ties towards positive infinity. The earlier shift in $a_n$ uses the floor.

**6. Folding.** A multiply-accumulate (MAC) lane issues one product per clock. With $M$ lanes, we divide the $H$ units into $G=\lceil H/M\rceil$ groups. Lane $l$ in group $g$ computes unit $u=gM+l$ when $u<H$. Folding means that the same lane serves successive groups while all of them read the same previous state.

## Worked example {#example}

Take the first test sequence of the hard-trained $H=16$ model for seed 0. At $t=0$ the normal force is still far below its mean. The standardised inputs, shown to three decimal places, are ordered as $F_z,F_x,F_y$ followed by their first differences.

$$
\begin{aligned}
x &\approx (-3.344,-1.390,0.018,-0.187,-0.083,0.000),\\
x_q &= (-54,-22,0,-3,-1,0).
\end{aligned}
$$

For example, $16(-3.344)=-53.504$ rounds to $-54$. We need the following rows of $W_{x,q}$ for hidden unit 0. Only four products contribute because the third and sixth input integers vanish.

| Gate | Input weights in channel order | Dot product | Aligned sum |
|---|---|---:|---:|
| $r$ | $(-17,43,-26,10,41,14)$ | $918-946-30-41=-99$ | $-50$ |
| $z$ | $(11,10,-47,25,83,32)$ | $-594-220-75-83=-972$ | $-486$ |
| $n$ | $(-28,43,9,-78,-53,-10)$ | $1{,}512-946+234+53=853$ | $426$ |

This model has $k_x=7$ and $k_h=6$. The input shift is $10-4-7=-1$ and the recurrent shift is $10-7-6=-3$. The input sum for $r$ becomes $\lfloor-99/2\rfloor=-50$. All recurrent sums are zero because $h_0=0$.

The combined biases are $b_r=-119$ and $b_z=279$. For a Q.10 pre-activation $a$, the hard sigmoid returns $\operatorname{clip}((a\gg4)+128,0,256)$. Neither gate saturates here.

$$
\begin{aligned}
a_r&=-50-119=-169,& r&=(-169\gg4)+128=-11+128=117,\\
a_z&=-486+279=-207,& z&=(-207\gg4)+128=-13+128=115.
\end{aligned}
$$

In real units these are $117/256\approx0.457$ and $115/256\approx0.449$. Now the reset gate acts on the recurrent bias $b_{hn}=-307$. With $b_{xn}=-193$ we get

$$
\begin{aligned}
a_n&=426-193+\bigl((117(0-307))\gg8\bigr)\\
   &=233+\lfloor-35{,}919/256\rfloor=233-141=92,\\
n&=92\gg3=11.
\end{aligned}
$$

The shift by three converts Q.10 to Q0.7 for hard tanh. The update keeps a fraction $115/256$ of the old state, which is zero, and takes the rest from the candidate.

$$
\begin{aligned}
h'_{q,0}&=((256-115)11+115\cdot0+128)\gg8\\
&=(1{,}551+128)\gg8=1{,}679\gg8=6.
\end{aligned}
$$

The simulated core writes 6 to unit 0, representing $6/128\approx0.047$. At the end of the window the integer model and RTL both choose class 7. The true class is 1. This is one of the windows on which a correct implementation reproduces the model's error.

## Research questions {#questions}

1. How much accuracy do we lose by replacing the activation after training? How much do we lose by quantising a model trained with the activation we intend to use?
2. How sensitive is the GRU to weight precision and state size? How close can it come to the MLP on the same windows?
3. How much can we learn from a fixed random recurrence if we train only the readout?
4. How many clocks does a folded GRU need per sample, and which resources limit the number of lanes we can place?

## Method and setup {#method}

### From force samples to a sequence

We use the simulated tactile windows and the train/test split of posts 01 and 02. Each seed generates $8\cdot150=1{,}200$ windows and assigns 840 to training and 360 to testing. The MLP and GRU see the same trials within a seed. Across seeds the trials and the split change along with the trained parameters.

Each window contains 512 samples of normal force $F_z$ and shear forces $F_x,F_y$ at 1 kHz. We keep every fourth sample, starting with the first, without an anti-alias filter. This gives $512/4=128$ steps at $1{,}000/4=250$ Hz. For the retained force vector $p_t$, the input before standardisation is

$$
\bigl(p_t,\;4(p_t-p_{t-1})\bigr),\qquad p_{-1}=p_0.
$$

The first differences start at zero. Subtracting the training mean and dividing by the training standard deviation explains why the first two standardised differences in the worked example are nonzero. We compute these statistics separately for each component over all training steps. The testbench supplies the resulting quantised vectors to the core.

### Training and integer inference

We write out the cell in PyTorch so that we can choose the activation independently for training and evaluation. We train on the GPU with Adam, an initial learning rate of $5\times10^{-3}$, a cosine schedule, batches of 64 and 80 epochs. We clip the gradient norm at 1.0 and minimise cross-entropy on the readout of the final state. Each trained model is evaluated with both sets of functions before we quantise it.

For the table implementation we convert the Q.10 pre-activation to Q.5. The signed index $i=\operatorname{clip}(a\gg5,-256,255)$ represents $i/32$ in $[-8,8)$. Address $i+256$ selects one of 512 entries. We store $\operatorname{round}(256\,\sigma(i/32))$ for the sigmoid and $\operatorname{round}(128\tanh(i/32))$ clipped to the range from $-127$ to $127$ for tanh. Each lane has its own pair of tables, with one read port per table. The reset and update gates use the same sigmoid table on successive passes.

For the hard functions the corresponding operations are $\operatorname{clip}((a\gg4)+128,0,256)$ and $\operatorname{clip}(a\gg3,-127,127)$. The readout uses signed 8-bit weights with its own exponent $k_o$. We scale the bias by $2^{k_o+7}$ and round it so that it shares the scale of $W_{o,q}h_{T,q}$. The class is the first index attaining the largest integer logit.

### Scheduling the recurrent layer

For each group the core processes $r$, $z$ and $n$ in that order. A word of the weight ROM supplies $M$ bytes. We broadcast one input or state component to every lane, so the lanes multiply the same operand by weights from different rows. Each lane first accumulates $I$ input products and then $H$ recurrent products in separate registers.

Once a lane has finished a dot product, the pipeline captures both sums, aligns them, forms the pre-activation and applies the activation. For the candidate it also multiplies the biased recurrent sum by $r$. The pipeline can do this work while the MAC lanes accumulate the next gate. After the candidate, the update writes the new state to `h_new`.

Suppose the first group has finished and the second is about to read the state of unit 0. It still needs the value from the previous step. Overwriting that location would make the result depend on the order in which we visited the groups. The core therefore holds `h_old` fixed until the last group has finished, then copies `h_new` into `h_old` in one clock.

The issue count is $3G(I+H)$. We spend one clock accepting the input, six draining the pipeline and one copying the state. With $C_{\mathrm{step}}$ clocks per step and $C_{\mathrm{seq}}$ clocks per sequence, the model gives

$$
\begin{aligned}
C_{\mathrm{step}}&=1+3G(I+H)+6+1=3G(I+H)+8,\\
C_{\mathrm{seq}}&=T C_{\mathrm{step}}+H+8+1.
\end{aligned}
$$

The readout broadcasts one final state component per clock to eight multipliers. The controller compares logits 0 and 1 first, then checks the remaining six. The argmax takes $1+6=7$ clocks. The core presents the result on the next clock and waits one clock while the output is valid. For $H=16$ the extra interval per sequence is $16+(7+1)+1=25$ clocks.

### Measurements

The integer model in `gru_model.py` is the specification for the RTL. In Verilator the testbench offers the next vector as soon as the core is ready. We compare the predicted class and all eight logits for every test sequence. We record the clock of each result and use the median interval between successive results for the simulated sequence count.

We synthesise with Yosys and place and route with nextpnr-ecp5 on the LFE5U-85F out of context. Each configuration gets one run with placement seed 1 and `--timing-allow-fail`. We take LUT4 and carry cell counts from synthesis, and flip-flops (FF), multipliers (DSP), embedded block RAMs (EBR) and $f_{\max}$ from the implementation report. We count logic cells as $\mathrm{LUT4}+2\,\mathrm{CCU2C}$. The frequency is a routed estimate for the core. We did no board tests or power measurements.

## Results and ablations {#results}

### E1. What happens when we change the activation?

For each training run we keep the weights and the test set fixed and change only the functions used in the cell. The table gives mean test accuracy and standard deviation across five seeds for $H=16$.

| Training activation | Inference activation | Arithmetic | Test accuracy |
|---|---|---|---:|
| Exact | Exact | Float | $0.865\pm0.034$ |
| Exact | Hard | Float | $0.587\pm0.060$ |
| Hard | Hard | Float | $0.882\pm0.034$ |
| Hard | Exact | Float | $0.611\pm0.082$ |
| Exact | Tables | Int8 | $0.860\pm0.031$ |
| Exact | Hard | Int8 | $0.581\pm0.063$ |
| Hard | Hard | Int8 | $0.879\pm0.033$ |

The reverse substitution also costs $0.882-0.611=0.271$. A gate that used to close completely can now let some of the recurrent sum through. A gate that used to copy a state exactly can now mix in part of the candidate. The changed state enters the recurrent dot products for all three gates at the next step. The substitutions establish that the trained parameters depend on the activation, although they leave open which gate accounts for most of the errors.

With matched training and inference, the loss from integer arithmetic is $0.865-0.860=0.005$ with tables and $0.882-0.879=0.003$ with shifts and clamps. The difference between the matched floating-point means is $0.882-0.865=0.017$, within one standard deviation of either set of runs. We see no loss from training with the hard functions on this task.

### E2. Weight precision and state size

We quantise the same trained matrices $W_x$ and $W_h$ at each width, choosing the largest exponent that fits the signed range for that width. The readout weights, inputs, candidate and state retain their 8-bit formats, and the gates still represent 256. This ablation measures accuracy after training, with no further optimisation.

| Weight bits | Exact training, tables | Hard training, shifts and clamps |
|---:|---:|---:|
| 8 | $0.860\pm0.031$ | $0.879\pm0.033$ |
| 6 | $0.854\pm0.039$ | $0.870\pm0.045$ |
| 4 | $0.679\pm0.067$ | $0.780\pm0.047$ |

At 6 bits the hard model loses $0.879-0.870=0.009$ in mean accuracy. At 4 bits it loses $0.879-0.780=0.099$. For the table model the corresponding 4-bit loss is $0.860-0.679=0.181$. A small weight that rounds to zero drops out of every step in the sequence. The hardware results below use 8-bit weights throughout.

The MLP of post 02 averaged 0.952 in floating point and 0.953 in int8 across the same five seeds. The hard GRU with $H=16$ trails the integer MLP by $0.953-0.879=0.074$. To see how much state might close that gap, we trained the hard GRU at three sizes on seed 0.

| Hidden units $H$ | Weights | Float | Int8 |
|---:|---:|---:|---:|
| 8 | 400 | 0.736 | 0.728 |
| 16 | 1,184 | 0.917 | 0.914 |
| 32 | 3,904 | 0.964 | 0.961 |

On this split the int8 MLP reached 0.958. The $H=32$ GRU matched it to within $0.961-0.958=0.003$ without the FFT features. The recurrent matrices account for $3\cdot32^2=3{,}072$ of the 3,904 weights. We pay for that larger state every time a sample arrives. The comparison at this size rests on one seed.

### E3. How far does a fixed recurrence get us?

In Jaeger's echo state network (ESN), a fixed recurrent network provides a set of features for a trained readout. Lukoševičius and Jaeger describe this approach to reservoir computing. We draw an $N\times N$ recurrent matrix $W$ from $\{-1,0,+1\}$ with 10% density and scale it to spectral radius 0.9. The dense input matrix $W_{\mathrm{in}}$ has entries $\pm0.5$. With a leak of 0.3 the state evolves as

$$
s_{t+1}=(1-0.3)s_t+0.3\tanh(W_{\mathrm{in}}x_t+Ws_t).
$$

We concatenate the last state and the mean of the 128 updated states, standardise these $2N$ features and fit a ridge readout to one-hot targets with penalty 1.0. Only the readout is trained. Including its bias gives $8(2N+1)$ coefficients. The fixed nonzero count below refers to the recurrent matrix of seed 0.

| Reservoir units $N$ | Fixed recurrent nonzeros | Trained coefficients | Float accuracy, five seeds |
|---:|---:|---:|---:|
| 32 | 97 | 520 | $0.664\pm0.018$ |
| 64 | 415 | 1,032 | $0.719\pm0.021$ |
| 128 | 1,663 | 2,056 | $0.773\pm0.014$ |
| 256 | 6,564 | 4,104 | $0.801\pm0.025$ |

![GRU test accuracy by training and inference activation, and accuracy against trained weights for the GRU and echo state network](05-gru-accuracy.webp){: w="720"}

_The left panel shows six variants from E1. Grey bars mark the floating-point substitutions. On the right, the int8 GRU uses seed 0 and the floating-point ESN uses five seeds. Error bars show one standard deviation. The dashed line marks the five-seed mean for the int8 MLP of post 02._

The largest reservoir averages 0.801 with 4,104 trained coefficients. Its recurrent matrix has 6,564 nonzeros on seed 0. The $H=16$ int8 GRU reaches 0.879 with 1,184 trained weights plus biases. These results favour learning the recurrence for these windows. The two models also differ in their state updates and the features given to the readout, so the comparison alone cannot isolate the effect of training the recurrent weights.

### E4. How many lanes does the sensor need?

All 13 configurations matched the integer model on the class and all eight logits of all 360 test sequences from seed 0. At $H=16$ the table core uses the exact-trained model with accuracy 0.9028 and the hard core uses the hard-trained model with accuracy 0.9139. All three $H=32$ cores use the same hard-trained model with accuracy 0.9611. Changing the folding preserves the result.

For $H=16$ a group needs $3(6+16)=66$ issue clocks. With a single lane we have 16 groups, so a step takes $16\cdot66+8=1{,}064$ clocks. The interval between classifications is $128\cdot1{,}064+25=136{,}217$ clocks. The simulated intervals agree with the model for every configuration, including the one that failed placement.

| $H$ | $M$ | Clocks per step | Model clocks per sequence | Simulated clocks per sequence |
|---:|---:|---:|---:|---:|
| 16 | 1 | 1,064 | 136,217 | 136,217 |
| 16 | 2 | 536 | 68,633 | 68,633 |
| 16 | 4 | 272 | 34,841 | 34,841 |
| 16 | 8 | 140 | 17,945 | 17,945 |
| 16 | 16 | 74 | 9,497 | 9,497 |
| 32 | 8 | 464 | 59,433 | 59,433 |
| 32 | 16 | 236 | 30,249 | 30,249 |
| 32 | 32 | 122 | 15,657 | 15,657 |

Both activation circuits have the same schedule at $H=16$. At $H=32$ each group takes $3(6+32)=114$ issue clocks. Even with a lane for every unit, a dot product still takes $6+32=38$ issue clocks because each lane reads one operand at a time.

For $f_{\max}$ in MHz, $C_{\mathrm{step}}/f_{\max}$ gives the step time in microseconds. The last column below is the number of 250 Hz streams that the step rate alone could support,

$$
S=\left\lfloor\frac{10^6 f_{\max}}{250\,C_{\mathrm{step}}}\right\rfloor.
$$

| $H$ | Activation | $M$ | LUT4 | CCU2C | FF | DSP | EBR | Logic cells | MHz | µs/step | $S$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | Tables | 1 | 1,598 | 315 | 1,011 | 14 | 2 | 2,228 | 51.3 | 20.74 | 192 |
| 16 | Tables | 2 | 2,077 | 450 | 1,204 | 19 | 3 | 2,977 | 49.3 | 10.87 | 367 |
| 16 | Tables | 4 | 3,256 | 706 | 1,569 | 29 | 5 | 4,668 | 50.7 | 5.36 | 745 |
| 16 | Tables | 8 | 4,876 | 1,250 | 2,300 | 49 | 10 | 7,376 | 45.1 | 3.10 | 1,288 |
| 16 | Tables | 16 | 8,661 | 2,228 | 3,787 | 89 | 20 | 13,117 | 46.6 | 1.59 | 2,518 |
| 16 | Hard | 1 | 1,369 | 342 | 1,018 | 14 | 1 | 2,053 | 53.0 | 20.08 | 199 |
| 16 | Hard | 2 | 1,629 | 491 | 1,219 | 19 | 1 | 2,611 | 52.3 | 10.25 | 390 |
| 16 | Hard | 4 | 2,655 | 785 | 1,602 | 29 | 1 | 4,225 | 53.9 | 5.05 | 792 |
| 16 | Hard | 8 | 3,326 | 1,382 | 2,370 | 49 | 2 | 6,090 | 49.8 | 2.81 | 1,422 |
| 16 | Hard | 16 | 5,404 | 2,530 | 3,929 | 89 | 4 | 10,464 | 43.7 | 1.69 | 2,362 |
| 32 | Hard | 8 | 3,838 | 1,382 | 2,627 | 49 | 2 | 6,602 | 51.6 | 8.99 | 444 |
| 32 | Hard | 16 | 8,857 | 2,568 | 4,166 | 89 | 4 | 13,993 | 42.6 | 5.54 | 722 |

![Estimated capacity at 250 Hz and logic cells for each folding of the 16-unit GRU with tables or hard activations](05-gru-folding.webp){: w="720"}

_The left panel uses logarithmic axes and counts only the work of a recurrent step. The right panel shows the logic cell count, with the number of EBRs printed above each bar._

At 250 Hz a sample arrives every $1{,}000/250=4$ ms. The single-lane hard core takes $1{,}064/53.0\approx20.08$ µs per step. Counting the final step and the entire readout interval gives an upper bound of $(1{,}064+25)/53.0\approx20.5$ µs from acceptance of the last input to classification. The work on the preceding samples has already finished.

Increasing $M$ from 1 to 16 gives the hard core a capacity gain of $2{,}362/199\approx11.9$ for 16 times as many lanes. At $M=16$ the eight clocks outside the issue loop occupy $8/74$ of each step. The clock estimate also falls from 53.0 to 43.7 MHz. At that folding the table core actually runs faster, at 46.6 MHz.

### What do the tables cost?

At $M=1$ the tables add $2{,}228-2{,}053=175$ logic cells, or $175/2{,}053\approx8.5\%$, and one EBR. At $M=16$ the difference grows to $13{,}117-10{,}464=2{,}653$ cells, or $2{,}653/10{,}464\approx25\%$, and $20-4=16$ EBRs. Each lane needs $512(9+8)=8{,}704$ table bits. Each lane needs an independent read address. The comparison includes the different trained weights and alignment shifts of the two cores.

The DSP count follows $5M+9$. Each lane uses one multiplier for the MAC, two for the reset product with its 32-bit operand and two for the state update. Eight more serve the readout. The synthesised design also uses a multiplier to form the bias address $3g+q$ for gate index $q$. This explains why the fully parallel $H=32$ design failed placement. It needs $5\cdot32+9=169$ multipliers and the device has 156. With $M=8$ the same model fits in 49 DSPs and completes a step in 8.99 µs.

## Discussion {#discussion}

### Which operation sets the clock?

The routed frequencies span 42.6 to 53.9 MHz. The MAC lane issues a product on every clock in the inner loop, but the longest path can occur in logic that runs just once per gate. In the single-lane hard core the path starts at the group index and ends at `h_new`. Selecting the old state for the current unit is part of the update. At $M=16$ the path starts at a register holding $z$ and ends at the new state. The report gives 8.81 ns of logic and 14.08 ns of routing. Together they account for $8.81+14.08=22.89$ ns.

With tables and $M=1$, the tanh block RAM takes 5.61 ns to produce its output after the clock edge. The path continues through the product $(256-z)n$ and the state update. The total is $12.10+7.39=19.49$ ns of logic and routing combined. The block RAM delay leaves less of the clock period for the multiply-add.

The critical path moves as we change the folding. With $H=32$ and $M=16$ it passes through the reset product in the aligned pre-activation stage. With $H=32$ and $M=8$ it runs from the readout index to a logit register. Registering the products before the state addition could shorten the update path. We would have to count the extra drain clock and check the new critical path after routing.

### What did we give up with the FFT?

The tactile simulator assigns a texture period $\lambda$ to each material. At sliding speed $v$ the vibration frequency is $f=v/\lambda$. A speed of 60 mm/s and a period of 0.25 mm give $60/0.25=240$ Hz. The original 1 kHz samples can represent that frequency. The retained samples have a Nyquist frequency of $250/2=125$ Hz.

At 250 Hz, a 240 Hz sinusoid aliases to $250-240=10$ Hz. Taking differences of the retained samples cannot recover the missing distinction. The MLP gets band energies computed at the original sampling rate. The GRU has to infer the useful frequency information from the retained samples. The accuracy gap at $H=16$ could reflect both the representation and the capacity of the model.

A filtered decimator would suppress components above the new Nyquist frequency. We could also keep the original sampling rate and process $512/128=4$ times as many steps. Even then the single-lane hard core would have $1/1{,}000$ s, or 1 ms, between samples. We measured neither option. The comparison uses simulated windows, and the larger GRU's accuracy is available for only one split.

### What would it take to share a core?

The 199 streams in the table are a compute bound. The RTL holds one stream's state, and the estimate omits the readout, the time to move states and any waiting for simultaneous arrivals. A scheduler would have to save and restore the right state for each sample. For $H=16$ the persistent state alone takes $199\cdot16=3{,}184$ bytes. Two 18 Kbit EBRs provide $2\cdot18\cdot1{,}024/8=4{,}608$ bytes of raw capacity. The port width and access schedule would determine whether that storage can feed the core on time.

A reservoir offers another way to simplify the circuit. The signs of the fixed recurrent connections can select addition or subtraction, with the common scale applied to the sum. Training the readout requires a linear solve. We evaluated the ESN only in floating point, so its resource cost and the effect of quantising the reservoir remain open.

GPU training can produce different parameters on a rerun. We cache the trained models in `build/05/` and use the integer model for those parameters as the specification. The bit-exact checks cover the test windows for seed 0. The frequency estimates also depend on a single placement and routing run per configuration.

## Takeaways and exercises {#takeaways}

- Changing the activation after training cost 0.278 in mean accuracy even in floating point. Training with the hard functions left a difference of 0.003 between float and int8.
- The 16-unit GRU averaged 0.879 against 0.953 for the MLP on FFT features. The 32-unit GRU matched the MLP on seed 0.
- One MAC lane sufficed for a 250 Hz input. With 16 lanes, replacing the tables with shifts and clamps saved 16 EBRs and 2,653 logic cells.

### Exercises

1. For $H=24$ and $M=8$, derive the clocks per step and the minimum clock frequency required at 250 Hz. Include the readout on the last step.
2. Design a state memory for 199 streams of the 16-unit GRU. Choose a word width and count the EBRs. How many clocks would it take to load and save a state at that width?
3. Split the state update into two stages by registering both products. Which control signals must travel with them? Predict the new step count and compare it with simulation.

## Run it {#run-it}

From the companion repository root, activate the environment prepared by `setup.sh`. The first command trains and caches the GRUs. The second evaluates the models, simulates the RTL and runs synthesis and place and route. The last command reads `results/05/gru.json` and `results/02/mlp.json` to regenerate the figures.

```bash
python labs/05-rnn/train_all.py
python labs/05-rnn/run.py
python labs/05-rnn/plots.py
```

## References

- S. Hochreiter and J. Schmidhuber, *Long Short-Term Memory*, Neural Computation, 1997.
- K. Cho, B. van Merrienboer, C. Gulcehre et al., [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078), EMNLP 2014.
- J. Chung, C. Gulcehre, K. Cho and Y. Bengio, [Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://arxiv.org/abs/1412.3555), NIPS 2014 Deep Learning workshop.
- S. Han, J. Kang, H. Mao et al., [ESE: Efficient Speech Recognition Engine with Sparse LSTM on FPGA](https://arxiv.org/abs/1612.00694), FPGA 2017.
- S. Wang, Z. Li, C. Ding et al., [C-LSTM: Enabling Efficient LSTM using Structured Compression Techniques on FPGAs](https://arxiv.org/abs/1803.06305), FPGA 2018.
- J. Duarte et al., [Fast inference of deep neural networks in FPGAs for particle physics](https://arxiv.org/abs/1804.06913), JINST 13 P07027, 2018.
- E. E. Khoda, D. Rankin, R. Teixeira de Lima et al., [Ultra-low latency recurrent neural network inference on FPGAs for physics applications with hls4ml](https://arxiv.org/abs/2207.00559), 2022.
- M. Courbariaux et al., [Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1](https://arxiv.org/abs/1602.02830), 2016.
- B. Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877), CVPR 2018.
- M. Nagel et al., [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295), 2021.
- H. Jaeger, *The "echo state" approach to analysing and training recurrent neural networks*, GMD Report 148, 2001.
- M. Lukoševičius and H. Jaeger, *Reservoir computing approaches to recurrent neural network training*, Computer Science Review, 2009.
